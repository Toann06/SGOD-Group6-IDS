"""Unit, determinism, three-layer security gate, hardening, and artifact tests for SGOD-P3-W08-A2."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from scripts.w08_a2.run_w08_a2_impact_audit import (
    _load_test_split,
    _run_model_scenarios,
    run_impact_audit,
)
from src.w08_a2.weight_impact_probe import (
    CLASS_ORDER_MULTICLASS,
    STANDARD_ATTACK_SCENARIOS,
    apply_weight_attack,
    compare_model_outputs,
    compare_state_dicts,
    compute_canonical_weights_sha256,
    evaluate_three_layer_decision,
    verify_weights_integrity,
)


def _make_ref_sd() -> OrderedDict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(123)
    return OrderedDict(
        [
            ("backbone.0.weight", torch.randn(32, 16, generator=g, dtype=torch.float32)),
            ("backbone.0.bias", torch.randn(32, generator=g, dtype=torch.float32)),
            ("classifier.weight", torch.randn(5, 32, generator=g, dtype=torch.float32)),
            ("classifier.bias", torch.randn(5, generator=g, dtype=torch.float32)),
        ]
    )


def _write_synthetic_split(
    split_dir: Path,
    *,
    n_x: int = 50,
    n_y: int = 50,
    n_meta: int = 50,
    x_shape: tuple[int, ...] | None = None,
    x_non_finite: bool = False,
    y_values: np.ndarray | None = None,
    y_dtype: Any = np.int64,
    omit_meta_col: str | None = None,
    truncate_last_meta: bool = False,
    blank_source_file: bool = False,
    duplicate_id: bool = False,
) -> Path:
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    if x_shape is not None:
        x = rng.normal(0.0, 1.0, size=x_shape).astype(np.float32)
    else:
        x = rng.normal(0.0, 1.0, size=(n_x, 18)).astype(np.float32)
    if x_non_finite and x.size > 0:
        x.reshape(-1)[0] = np.nan
    np.save(split_dir / "X.npy", x)

    if y_values is not None:
        y = y_values
    else:
        y = (np.arange(n_y, dtype=np.int64) % 5).astype(y_dtype)
    np.save(split_dir / "y.npy", y)

    cols = [c for c in ("timestamp", "source_file", "source_line") if c != omit_meta_col]
    meta_path = split_dir / "metadata.csv"
    with meta_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(n_meta):
            sf = "" if (blank_source_file and i == 0) else "dos.csv"
            sl = 0 if (duplicate_id and i == 1) else i
            row_map = {"timestamp": f"{1000.0 + i * 0.01:.6f}", "source_file": sf, "source_line": str(sl)}
            if truncate_last_meta and i == n_meta - 1 and len(cols) >= 2:
                fh.write(row_map[cols[0]] + "\n")
            else:
                fh.write(",".join(row_map[c] for c in cols) + "\n")
    return split_dir


def test_clean_identity_and_hash_verification() -> None:
    ref = _make_ref_sd()
    ref_sha = compute_canonical_weights_sha256(ref)
    ok, actual = verify_weights_integrity(ref, ref_sha)
    assert ok and actual == ref_sha

    cand, sender_valid = apply_weight_attack(ref, "clean_identity", seed=42)
    assert not sender_valid
    wm = compare_state_dicts(ref, cand)
    assert wm.hash_match
    assert wm.changed_params == 0
    assert wm.l2_distance == 0.0
    assert np.isclose(wm.cosine_similarity, 1.0)


def test_single_bit_flip_caught_by_layer1_hash() -> None:
    ref = _make_ref_sd()
    cand_lsb, sender_valid = apply_weight_attack(ref, "single_bit_flip_lsb")
    assert not sender_valid
    wm = compare_state_dicts(ref, cand_lsb)
    assert not wm.hash_match
    assert wm.changed_params == 1
    assert wm.most_affected_layer == "classifier.weight"

    logits = torch.tensor([[3.0, -1.0, -1.0, -1.0, -1.0], [-1.0, 3.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    y = np.array([0, 1], dtype=np.int64)
    om = compare_model_outputs(logits, logits, y)
    dec = evaluate_three_layer_decision(wm, om, sender_recomputed_valid_hash=False)
    assert dec.layer1_hash_rejected
    assert dec.recommended_action == "REJECT_TRANSIT_TAMPERING"


def test_compromised_client_sign_flip_and_fedavg_poison_bypass_layer1_caught_by_l2_l3() -> None:
    ref = _make_ref_sd()
    for scenario in ("sign_flip_full", "fedavg_poisoned_client_1of3"):
        cand, sender_valid = apply_weight_attack(ref, scenario)
        assert sender_valid
        wm = compare_state_dicts(ref, cand)
        assert np.isclose(wm.cosine_similarity, -1.0, atol=1e-6)
        assert wm.relative_l2 > 1.0

        ref_logits = torch.tensor([[4.0, -2.0, -2.0, -2.0, -2.0], [-2.0, 4.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
        cand_logits = -ref_logits
        y = np.array([0, 1], dtype=np.int64)
        om = compare_model_outputs(ref_logits, cand_logits, y)
        dec = evaluate_three_layer_decision(wm, om, sender_recomputed_valid_hash=True)
        # Layer 1 cannot catch a compromised client signing its own poisoned update; L2 + L3 must!
        assert not dec.layer1_hash_rejected
        assert dec.layer2_weight_flagged
        assert dec.layer3_output_flagged
        assert dec.recommended_action == "QUARANTINE_SUSPECTED_POISONING"


def test_targeted_classifier_head_poison_pinpoints_layer() -> None:
    ref = _make_ref_sd()
    cand, sender_valid = apply_weight_attack(ref, "classifier_head_poison")
    assert sender_valid
    wm = compare_state_dicts(ref, cand)
    assert wm.most_affected_layer.startswith("classifier.")
    assert np.isclose(wm.max_layer_rel_l2, 3.0, atol=1e-5)


def test_non_finite_weights_and_logits_fail_closed() -> None:
    ref = _make_ref_sd()
    clean_wm = compare_state_dicts(ref, ref)
    bad_w_cand = OrderedDict((k, v.clone()) for k, v in ref.items())
    bad_w_cand["classifier.weight"][0, 0] = float("nan")
    wm_bad = compare_state_dicts(ref, bad_w_cand)
    assert wm_bad.has_non_finite_weights

    clean_logits = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    y = np.array([0, 1], dtype=np.int64)
    for side in ("ref", "cand"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            corrupted = clean_logits.clone()
            corrupted[0, 0] = bad_val
            ref_l = corrupted if side == "ref" else clean_logits
            cand_l = corrupted if side == "cand" else clean_logits
            om = compare_model_outputs(ref_l, cand_l, y)
            assert om.has_non_finite_logits, f"Failed to flag {side} logits with {bad_val}"
            dec = evaluate_three_layer_decision(clean_wm, om, sender_recomputed_valid_hash=True)
            assert dec.layer3_output_flagged
            assert "L3_NON_FINITE_LOGITS" in dec.triggered_rules
            assert dec.recommended_action == "QUARANTINE_SUSPECTED_POISONING"

    dec_both = evaluate_three_layer_decision(
        wm_bad,
        compare_model_outputs(clean_logits, clean_logits, y),
        sender_recomputed_valid_hash=True,
    )
    assert dec_both.layer2_weight_flagged
    assert "L2_NON_FINITE_WEIGHTS" in dec_both.triggered_rules


def test_all_standard_scenarios_deterministic() -> None:
    ref = _make_ref_sd()
    for sc in STANDARD_ATTACK_SCENARIOS:
        c1, v1 = apply_weight_attack(ref, sc, seed=42)
        c2, v2 = apply_weight_attack(ref, sc, seed=42)
        assert v1 == v2
        assert compute_canonical_weights_sha256(c1) == compute_canonical_weights_sha256(c2)


def test_output_metrics_math_and_key_mismatch_guard() -> None:
    ref = _make_ref_sd()
    with pytest.raises(ValueError, match="STATE_DICT_KEYS_MISMATCH"):
        compare_state_dicts(ref, {"wrong_key": torch.zeros(1, dtype=torch.float32)})

    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.0],
        ],
        dtype=torch.float32,
    )
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    om = compare_model_outputs(logits, logits, y, class_order=CLASS_ORDER_MULTICLASS)
    assert om.prediction_flip_rate == 0.0
    assert om.delta_macro_f1 == 0.0
    assert np.isclose(om.mean_js_divergence, 0.0, atol=1e-12)
    assert om.ref_macro_f1 == 1.0


def test_real_w08_a2_artifacts_when_present() -> None:
    res_dir = _PKG_ROOT / "results" / "w08_a2"
    csv_path = res_dir / "w08_a2_impact_matrix.csv"
    json_path = res_dir / "w08_a2_impact_summary.json"
    sums_path = res_dir / "SHA256SUMS.txt"
    if not csv_path.is_file() or not json_path.is_file():
        pytest.skip("Real W08-A2 impact audit artifacts not generated yet.")

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["task"] == "SGOD-P3-W08-A2"
    assert len(summary["evaluations"]) == 18

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 18
    by_pair = {(r["model_label"], r["scenario"]): r for r in rows}
    for m in ("mlp_23f", "cnn1d_23f"):
        assert by_pair[(m, "clean_identity")]["recommended_action"] == "ACCEPT_UPDATE"
        assert by_pair[(m, "single_bit_flip_lsb")]["recommended_action"] == "REJECT_TRANSIT_TAMPERING"
        assert by_pair[(m, "sign_flip_full")]["recommended_action"] == "QUARANTINE_SUSPECTED_POISONING"
        assert by_pair[(m, "classifier_head_poison")]["recommended_action"] == "QUARANTINE_SUSPECTED_POISONING"
        assert by_pair[(m, "fedavg_poisoned_client_1of3")]["recommended_action"] == "QUARANTINE_SUSPECTED_POISONING"

    if sums_path.is_file():
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 10
        for ln in lines:
            expected_digest, rel_path = ln.split("  ", 1)
            target = _PKG_ROOT / rel_path
            assert target.is_file(), f"Missing manifest file: {rel_path}"
            assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_digest


# ---------------------------------------------------------------------------
# Hardening regression tests (P1-01..P1-06 and P2-01..P2-04)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_dtype",
    [torch.int64, torch.float64, torch.float16, torch.bool, torch.uint8],
)
def test_p1_01_canonical_hash_rejects_non_float32_dtypes(bad_dtype: torch.dtype) -> None:
    sd = {"w": torch.tensor([0, 1, 0, 1], dtype=bad_dtype)}
    with pytest.raises(ValueError, match="INVALID_TENSOR_DTYPE"):
        compute_canonical_weights_sha256(sd)
    with pytest.raises(ValueError, match="INVALID_TENSOR_DTYPE"):
        verify_weights_integrity(sd, "0" * 64)


@pytest.mark.parametrize(
    ("bad_sd", "exc_type", "pattern"),
    [
        ({}, ValueError, "EMPTY_STATE_DICT"),
        ({"": torch.ones(2, dtype=torch.float32)}, ValueError, "INVALID_STATE_DICT_KEY"),
        ({123: torch.ones(2, dtype=torch.float32)}, TypeError, "INVALID_STATE_DICT_KEY"),
        ({"w": [1.0, 2.0]}, TypeError, "INVALID_TENSOR_TYPE"),
        ({"w": torch.empty(0, dtype=torch.float32)}, ValueError, "EMPTY_TENSOR"),
        ({"w": torch.tensor([1.0, float("nan")], dtype=torch.float32)}, ValueError, "NON_FINITE_TENSOR"),
        ({"w": torch.tensor([1.0, float("inf")], dtype=torch.float32)}, ValueError, "NON_FINITE_TENSOR"),
    ],
)
def test_p1_01_canonical_hash_rejects_malformed_state_dicts(
    bad_sd: Any,
    exc_type: type[Exception],
    pattern: str,
) -> None:
    with pytest.raises(exc_type, match=pattern):
        compute_canonical_weights_sha256(bad_sd)


def test_p1_02_compare_state_dicts_catches_shape_mismatch_before_flatten_and_after_nan() -> None:
    ref = OrderedDict(
        [
            ("a", torch.ones(2, 2, dtype=torch.float32)),
            ("b", torch.ones(2, 2, dtype=torch.float32)),
        ]
    )
    cand_flat_same_numel = OrderedDict(
        [
            ("a", torch.tensor([[float("nan"), 1.0], [1.0, 1.0]], dtype=torch.float32)),
            ("b", torch.ones(4, dtype=torch.float32)),
        ]
    )
    with pytest.raises(ValueError, match="SHAPE_MISMATCH"):
        compare_state_dicts(ref, cand_flat_same_numel)


@pytest.mark.parametrize("bad_atol", [-1e-6, float("nan"), float("inf"), True])
def test_p1_02_compare_state_dicts_rejects_empty_bad_atol_and_bad_dtype(bad_atol: Any) -> None:
    ref = {"w": torch.ones(2, dtype=torch.float32)}
    with pytest.raises((TypeError, ValueError), match="INVALID_CHANGE_ATOL"):
        compare_state_dicts(ref, ref, change_atol=bad_atol)
    with pytest.raises(ValueError, match="EMPTY_STATE_DICT"):
        compare_state_dicts({}, {})
    with pytest.raises(ValueError, match="INVALID_TENSOR_DTYPE"):
        compare_state_dicts(ref, {"w": torch.ones(2, dtype=torch.int64)})


def test_p1_03_compare_model_outputs_validates_logits_labels_and_temperature_overflow() -> None:
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    y_ok = np.array([0, 1], dtype=np.int64)

    # Empty logits
    with pytest.raises(ValueError, match="EMPTY_LOGITS"):
        compare_model_outputs(torch.empty((0, 5), dtype=torch.float32), torch.empty((0, 5), dtype=torch.float32), np.array([], dtype=np.int64))
    # Wrong number of class columns
    with pytest.raises(ValueError, match="LOGITS_NUM_CLASSES_MISMATCH"):
        compare_model_outputs(logits[:, :4], logits[:, :4], y_ok)
    # Invalid label dtypes, shapes, and out-of-range labels
    for bad_y, pattern in (
        (np.array([0.0, 1.0], dtype=np.float32), "INVALID_LABELS_DTYPE"),
        (np.array([False, True], dtype=np.bool_), "INVALID_LABELS_DTYPE"),
        (np.array([[0], [1]], dtype=np.int64), "INVALID_LABELS_SHAPE"),
        (np.array([-1, 1], dtype=np.int64), "INVALID_LABELS_RANGE"),
        (np.array([0, 5], dtype=np.int64), "INVALID_LABELS_RANGE"),
    ):
        with pytest.raises(ValueError, match=pattern):
            compare_model_outputs(logits, logits, bad_y)
    # Invalid temperature including bool and underflow overflow on finite logits
    for bad_t in (True, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError), match="INVALID_TEMPERATURE"):
            compare_model_outputs(logits, logits, y_ok, temperature=bad_t)
    with pytest.raises(ValueError, match="TEMPERATURE_SCALING_OVERFLOW"):
        compare_model_outputs(logits, logits, y_ok, temperature=1e-310)


@pytest.mark.parametrize(
    "kwarg",
    [
        {"max_relative_l2": -0.1},
        {"max_relative_l2": float("nan")},
        {"max_relative_l2": float("inf")},
        {"min_cosine_similarity": -0.1},
        {"min_cosine_similarity": 1.1},
        {"min_cosine_similarity": float("nan")},
        {"max_layer_rel_l2": -0.5},
        {"max_layer_rel_l2": float("inf")},
        {"max_flip_rate": -0.01},
        {"max_flip_rate": 1.5},
        {"max_macro_f1_drop": -0.01},
        {"max_macro_f1_drop": float("nan")},
        {"max_js_divergence": -0.01},
        {"max_js_divergence": float("inf")},
        {"max_js_divergence": True},
    ],
)
def test_p1_04_evaluate_three_layer_decision_rejects_invalid_thresholds(kwarg: dict[str, Any]) -> None:
    ref = _make_ref_sd()
    wm = compare_state_dicts(ref, ref)
    logits = torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    om = compare_model_outputs(logits, logits, np.array([0, 1], dtype=np.int64))
    with pytest.raises((TypeError, ValueError), match="INVALID_THRESHOLD"):
        evaluate_three_layer_decision(wm, om, **kwarg)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"n_x": 0, "n_y": 0, "n_meta": 0}, "EMPTY_SPLIT"),
        ({"x_shape": (10, 17), "n_y": 10, "n_meta": 10}, "INVALID_X_SHAPE"),
        ({"x_non_finite": True}, "NON_FINITE_X"),
        ({"n_x": 50, "n_y": 49, "n_meta": 50}, "SPLIT_ROW_MISMATCH"),
        ({"n_x": 50, "n_y": 50, "n_meta": 49}, "SPLIT_ROW_MISMATCH"),
        ({"y_dtype": np.float32}, "INVALID_Y_DTYPE"),
        ({"y_dtype": np.bool_}, "INVALID_Y_DTYPE"),
        ({"y_values": np.array([-1, 1, 2, 3, 4], dtype=np.int64), "n_x": 5, "n_meta": 5}, "INVALID_Y_RANGE"),
        ({"y_values": np.array([0, 1, 2, 3, 5], dtype=np.int64), "n_x": 5, "n_meta": 5}, "INVALID_Y_RANGE"),
        ({"y_values": np.array([0, 1, 2, 3, 0], dtype=np.int64), "n_x": 5, "n_meta": 5}, "MISSING_REQUIRED_CLASSES"),
        ({"omit_meta_col": "source_file"}, "MISSING_METADATA_COLUMNS"),
        ({"truncate_last_meta": True}, "INVALID_METADATA_ROW"),
        ({"blank_source_file": True}, "EMPTY_SOURCE_FILE"),
        ({"duplicate_id": True}, "DUPLICATE_CANONICAL_ID"),
    ],
)
def test_p1_05_load_test_split_rejects_corrupted_fixtures(
    tmp_path: Path,
    kwargs: dict[str, Any],
    pattern: str,
) -> None:
    split_dir = _write_synthetic_split(tmp_path / "test", **kwargs)
    with pytest.raises(ValueError, match=pattern):
        _load_test_split(split_dir, require_all_classes=True)


def test_p1_06_run_model_scenarios_isolates_caller_model_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class TinyNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.classifier = torch.nn.Linear(4, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(x)

    torch.manual_seed(0)
    model = TinyNet()
    orig_sha = compute_canonical_weights_sha256(model.state_dict())
    x = torch.randn(10, 4, dtype=torch.float32)
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
    meta = {"model_id": "tiny", "model_version": "v0", "feature_profile": "4f"}

    # Failure 1: load_state_dict partially mutates before raising
    def failing_load(self: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        next(self.parameters()).detach().zero_()
        raise RuntimeError("simulated load failure")

    monkeypatch.setattr(TinyNet, "load_state_dict", failing_load)
    with pytest.raises(RuntimeError, match="simulated load failure"):
        _run_model_scenarios("tiny", model, meta, x, y)
    assert compute_canonical_weights_sha256(model.state_dict()) == orig_sha

    # Failure 2: forward raises mid-loop on a scenario
    monkeypatch.undo()
    calls = {"count": 0}

    def failing_forward(m: torch.nn.Module, xt: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
        calls["count"] += 1
        if calls["count"] >= 3:
            raise RuntimeError("simulated forward crash")
        return m(xt).detach().cpu()

    monkeypatch.setattr("scripts.w08_a2.run_w08_a2_impact_audit._forward_batched", failing_forward)
    with pytest.raises(RuntimeError, match="simulated forward crash"):
        _run_model_scenarios("tiny", model, meta, x, y)
    assert compute_canonical_weights_sha256(model.state_dict()) == orig_sha


def test_p2_01_missing_class_support_reports_none_instead_of_misleading_rates() -> None:
    logits = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0]], dtype=torch.float32)
    y_no_normal = np.array([1, 2], dtype=np.int64)
    om = compare_model_outputs(logits, logits, y_no_normal)
    assert om.ref_benign_fpr is None
    assert om.cand_benign_fpr is None
    assert om.delta_benign_fpr is None
    assert om.ref_per_class_fnr["normal"] is None
    assert om.ref_per_class_fnr["gear"] is None
    assert om.ref_per_class_fnr["dos"] == 0.0
    assert om.ref_per_class_fnr["fuzzy"] == 0.0


def test_p2_02_identical_zero_state_dicts_have_unit_cosine_and_accept() -> None:
    zero_sd = OrderedDict([("w", torch.zeros(4, 4, dtype=torch.float32))])
    wm = compare_state_dicts(zero_sd, zero_sd)
    assert wm.hash_match
    assert wm.cosine_similarity == 1.0
    assert wm.cosine_distance == 0.0

    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    om = compare_model_outputs(logits, logits, np.array([0, 1], dtype=np.int64))
    dec = evaluate_three_layer_decision(wm, om, sender_recomputed_valid_hash=False)
    assert dec.recommended_action == "ACCEPT_UPDATE"


def test_p2_03_apply_weight_attack_handles_empty_missing_classifier_and_zero_head() -> None:
    with pytest.raises(ValueError, match="EMPTY_STATE_DICT"):
        apply_weight_attack({}, "clean_identity")

    no_cls_sd = OrderedDict(
        [
            ("fc1.weight", torch.ones(4, 4, dtype=torch.float32)),
            ("head.weight", torch.full((5, 4), 2.0, dtype=torch.float32)),
        ]
    )
    cand, sender_valid = apply_weight_attack(no_cls_sd, "classifier_head_poison")
    assert sender_valid
    assert torch.allclose(cand["head.weight"], torch.full((5, 4), -4.0, dtype=torch.float32))
    assert torch.allclose(cand["fc1.weight"], no_cls_sd["fc1.weight"])

    zero_head_sd = OrderedDict([("classifier.weight", torch.zeros(5, 4, dtype=torch.float32))])
    with pytest.raises(ValueError, match="DEGENERATE_TARGET_HEAD"):
        apply_weight_attack(zero_head_sd, "classifier_head_poison")


def test_p2_04_and_p1_05_run_impact_audit_decouples_out_root_and_records_actual_sample_count(
    tmp_path: Path,
) -> None:
    w05_pt = _PKG_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    w06_pt = _PKG_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    if not w05_pt.is_file() or not w06_pt.is_file():
        pytest.skip("Real W05/W06 checkpoints not present in standalone worktree.")

    export_dir = tmp_path / "export"
    _write_synthetic_split(export_dir / "test", n_x=50, n_y=50, n_meta=50)
    custom_out_root = tmp_path / "custom_out"
    summary = run_impact_audit(export_dir, custom_out_root, seed=42)
    assert "(50 samples)" in summary["dataset_slice"]
    assert len(summary["evaluations"]) == 18
    assert (custom_out_root / "results" / "w08_a2" / "w08_a2_impact_matrix.csv").is_file()
    assert (custom_out_root / "results" / "w08_a2" / "w08_a2_impact_summary.json").is_file()
