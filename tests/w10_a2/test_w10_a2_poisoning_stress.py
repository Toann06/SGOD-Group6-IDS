"""Unit, E2E, fault-injection, and artifact verification tests for SGOD-P3-W10-A2."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from models.w04_a2 import MLPBaseline, MLPConfig  # noqa: E402
from src.w09_a2.fl_integrity_runner import _make_package  # noqa: E402
from src.w10_a2.poisoning_stress_runner import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_W10_SCENARIOS,
    aggregate_coordinate_trimmed_mean,
    build_client_partitions,
    build_prefix_val_probe,
    build_stratified_val_probe,
    run_multiround_stress_scenario,
)


def _make_synthetic_dataset(seed: int = 123, n_train: int = 600, n_val: int = 400, n_test: int = 300):
    rng = np.random.default_rng(seed)

    def _gen(n: int, ordered_prefix_missing_gear_rpm: bool = False):
        if ordered_prefix_missing_gear_rpm:
            # First half has ONLY classes 0, 1, 2; second half has classes 3, 4
            y1 = rng.choice([0, 1, 2], size=n // 2, p=[0.6, 0.3, 0.1])
            y2 = rng.choice([3, 4], size=n - n // 2, p=[0.5, 0.5])
            y = np.concatenate([y1, y2]).astype(np.int64)
        else:
            y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.50, 0.15, 0.11, 0.12, 0.12]).astype(np.int64)
        x = rng.normal(0.0, 0.4, size=(n, 23)).astype(np.float32)
        for cls in range(5):
            mask = y == cls
            x[mask, cls * 4 : cls * 4 + 4] += 2.5
        return torch.from_numpy(x), y

    x_tr, y_tr = _gen(n_train, ordered_prefix_missing_gear_rpm=False)
    x_va, y_va = _gen(n_val, ordered_prefix_missing_gear_rpm=True)
    x_te, y_te = _gen(n_test, ordered_prefix_missing_gear_rpm=False)
    return x_tr, y_tr, x_va, y_va, x_te, y_te


def _make_trained_synthetic_mlp(x_tr: torch.Tensor, y_tr: np.ndarray, seed: int = 7) -> MLPBaseline:
    torch.manual_seed(seed)
    cfg = MLPConfig(in_features=23, num_classes=5, hidden_dims=(32, 16), dropout=0.0)
    model = MLPBaseline(cfg)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    y_t = torch.from_numpy(y_tr)
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_tr), y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def test_stratified_val_probe_covers_all_5_classes_and_is_deterministic() -> None:
    _, _, _, y_va, _, _ = _make_synthetic_dataset(n_val=400)
    idx_a, meta_a = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)
    idx_b, meta_b = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)

    assert np.array_equal(idx_a, idx_b)
    assert meta_a == meta_b
    assert meta_a.actual_size == 150
    assert meta_a.all_classes_covered is True
    for cls_idx, cname in enumerate(CLASS_NAMES):
        expected_floor = min(20, int(np.sum(y_va == cls_idx)))
        assert meta_a.class_counts[cname] >= expected_floor

    # Legacy prefix probe over first 150 samples misses gear & rpm by construction
    _, prefix_meta = build_prefix_val_probe(y_va, target_size=150)
    assert prefix_meta.all_classes_covered is False
    assert prefix_meta.class_counts["gear"] == 0
    assert prefix_meta.class_counts["rpm"] == 0


def test_stratified_val_probe_rejects_missing_class_and_invalid_inputs() -> None:
    y_missing = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    with pytest.raises(ValueError, match="STRATIFIED_PROBE_MISSING_CLASS:rpm"):
        build_stratified_val_probe(y_missing, target_size=8, min_per_class=1, require_all_classes=True)

    with pytest.raises(ValueError):
        build_stratified_val_probe(np.array([], dtype=np.int64), target_size=8)
    with pytest.raises(ValueError):
        build_stratified_val_probe(np.array([True, False]), target_size=2)
    with pytest.raises(ValueError):
        build_stratified_val_probe(y_missing, target_size=True)  # type: ignore[arg-type]


def test_client_partitions_iid_and_non_iid_are_strictly_disjoint() -> None:
    _, y_tr, _, _, _, _ = _make_synthetic_dataset(n_train=1000)

    iid_parts, iid_summary = build_client_partitions(
        y_tr, num_clients=5, samples_per_client=100, distribution="iid", seed=42
    )
    non_iid_parts, non_iid_summary = build_client_partitions(
        y_tr, num_clients=5, samples_per_client=100, distribution="non_iid", seed=42
    )

    for parts, summary in ((iid_parts, iid_summary), (non_iid_parts, non_iid_summary)):
        assert len(parts) == 5
        assert summary["disjoint_verified"] is True
        concat = np.concatenate(parts)
        assert len(concat) == 500
        assert len(np.unique(concat)) == 500

    with pytest.raises(ValueError):
        build_client_partitions(y_tr, distribution="unknown")


def test_coordinate_trimmed_mean_exact_math_outlier_immunity_and_guards() -> None:
    model = MLPBaseline(MLPConfig(in_features=23, num_classes=5, hidden_dims=(8,), dropout=0.0))
    ref_state = OrderedDict(
        (k, torch.zeros_like(v, dtype=torch.float32)) for k, v in model.state_dict().items()
    )

    def _pkg(cid: str, fill_val: float, n_samples: int = 50):
        sd = OrderedDict(
            (k, torch.full_like(v, fill_val, dtype=torch.float32).contiguous())
            for k, v in ref_state.items()
        )
        return _make_package(
            task_id="T",
            round_id=1,
            client_id=cid,
            update_id=f"u-{cid}",
            nonce=f"n-{cid}",
            model=model,
            state_dict=sd,
            num_samples=n_samples,
            submitted_at_utc="2027-01-01T00:01:00Z",
        )

    # 4 honest near 1.0 + 1 extreme Byzantine outlier at -1000.0 -> trim_k=1 removes min & max!
    pkgs_5 = [_pkg("c1", -1000.0), _pkg("c2", 1.0), _pkg("c3", 1.0), _pkg("c4", 1.0), _pkg("c5", 2.0)]
    out, tot, method = aggregate_coordinate_trimmed_mean(pkgs_5, ref_state, trim_k=1, min_clients=2)
    assert method == "coord_trimmed_mean_k1"
    assert tot == 250
    for tensor in out.values():
        assert torch.allclose(tensor, torch.full_like(tensor, 1.0), atol=1e-6)

    # When n=2 <= 2*trim_k, falls back cleanly to coordinate median
    pkgs_2 = [_pkg("c1", 1.0), _pkg("c2", 3.0)]
    _, _, method_2 = aggregate_coordinate_trimmed_mean(pkgs_2, ref_state, trim_k=1, min_clients=2)
    assert method_2 == "coord_median_fallback"

    # Rejects NaN tensor fail-closed
    bad_pkg = _pkg("bad", float("nan"))
    with pytest.raises(ValueError, match="NON_FINITE_TENSOR"):
        aggregate_coordinate_trimmed_mean([pkgs_5[1], bad_pkg], ref_state, trim_k=1)

    # Rejects insufficient clients
    with pytest.raises(ValueError, match="INSUFFICIENT_CLIENTS_FOR_TRIMMED_MEAN"):
        aggregate_coordinate_trimmed_mean([pkgs_5[1]], ref_state, trim_k=1, min_clients=2)


def test_multiround_policies_l1_bypass_vs_l123_quarantine_and_trimmed_mean() -> None:
    x_tr, y_tr, x_va, y_va, x_te, y_te = _make_synthetic_dataset(seed=99, n_train=600, n_val=400, n_test=300)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=11)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=5, samples_per_client=100, distribution="iid", seed=42)
    s_idx, _ = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)
    x_probe, y_probe = x_va[s_idx], y_va[s_idx]

    # 1. Clean IID L1+L2+L3: 0 false rejections, blockchain_simulator_v1 active
    spec_clean = {
        "scenario_id": "test_clean_l123",
        "scenario_group": "clean_baseline",
        "distribution": "iid",
        "policy": "l1_l2_l3_quarantine_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 0,
        "perturbation": "none",
    }
    res_clean = run_multiround_stress_scenario(
        scenario_spec=spec_clean,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_clean.ledger_backend == "blockchain_simulator_v1"
    assert res_clean.rounds_completed == 2
    assert res_clean.total_honest_false_rejected == 0

    # 2. Transit tampering blocked 100% by L1
    spec_transit = {
        "scenario_id": "test_transit_l1",
        "scenario_group": "transit_tampering",
        "distribution": "iid",
        "policy": "l1_only_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 1,
        "perturbation": "transit_bit_flip_exp",
    }
    res_transit = run_multiround_stress_scenario(
        scenario_spec=spec_transit,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_transit.total_malicious_blocked_or_quarantined == 2
    assert all("WEIGHTS_HASH_MISMATCH" in pt.reject_codes for pt in res_transit.trajectory)

    # 3. Sign-flip valid-hash poisoning: bypasses L1-only (0/2 blocked), quarantined by L1+L2+L3 (2/2)
    spec_poison_l1 = {
        "scenario_id": "test_poison_l1",
        "scenario_group": "poisoning_valid_hash",
        "distribution": "iid",
        "policy": "l1_only_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 1,
        "perturbation": "sign_flip",
    }
    res_poison_l1 = run_multiround_stress_scenario(
        scenario_spec=spec_poison_l1,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_poison_l1.total_malicious_blocked_or_quarantined == 0

    spec_poison_l123 = {**spec_poison_l1, "scenario_id": "test_poison_l123", "policy": "l1_l2_l3_quarantine_fedavg"}
    res_poison_l123 = run_multiround_stress_scenario(
        scenario_spec=spec_poison_l123,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_poison_l123.total_malicious_blocked_or_quarantined == 2
    assert res_poison_l123.final_macro_f1 > res_poison_l1.final_macro_f1

    # 4. Trimmed Mean mitigates 1/5 sign-flip even under L1-only (without quarantine)
    spec_poison_tm = {**spec_poison_l1, "scenario_id": "test_poison_tm", "policy": "l1_coord_trimmed_mean"}
    res_poison_tm = run_multiround_stress_scenario(
        scenario_spec=spec_poison_tm,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_poison_tm.final_macro_f1 > res_poison_l1.final_macro_f1
    assert all(pt.aggregation_method_used == "coord_trimmed_mean_k1" for pt in res_poison_tm.trajectory)


def test_three_layer_gate_blocks_missing_probe_and_round_failed_preserves_state() -> None:
    x_tr, y_tr, x_va, y_va, x_te, y_te = _make_synthetic_dataset(seed=77, n_train=400, n_val=200, n_test=200)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=13)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=3, samples_per_client=100, distribution="iid", seed=42)
    s_idx, _ = build_stratified_val_probe(y_va, target_size=100, min_per_class=10, seed=42)

    spec = {
        "scenario_id": "test_fail_closed",
        "scenario_group": "poisoning_valid_hash",
        "distribution": "iid",
        "policy": "l1_l2_l3_quarantine_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 2,
        "perturbation": "sign_flip",
    }
    # Missing probe MUST fail closed instead of falling back to Test
    with pytest.raises(ValueError, match="THREE_LAYER_GATE_REQUIRES_PROBE_DATA"):
        run_multiround_stress_scenario(
            scenario_spec=spec,
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=None,
            y_probe=None,
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
        )

    # 2/3 malicious quarantined -> only 1 surviving < min_fit_clients=2 -> round_failed preserves exact global hash & 0 samples!
    res = run_multiround_stress_scenario(
        scenario_spec=spec,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_va[s_idx],
        y_probe=y_va[s_idx],
        x_test=x_te,
        y_test=y_te,
        num_rounds=1,
        min_fit_clients=2,
    )
    assert res.rounds_failed == 1
    assert res.rounds_completed == 0
    assert res.init_global_hash == res.final_global_hash
    assert res.trajectory[0].total_samples_aggregated == 0
    assert res.trajectory[0].global_hash_changed is False


def test_real_exported_w10_a2_artifacts_and_sha256sums() -> None:
    res_dir = _PKG_ROOT / "results" / "w10_a2"
    sha_path = res_dir / "SHA256SUMS.txt"
    if not sha_path.is_file():
        pytest.skip("Real HCRL W10-A2 artifacts not yet generated.")

    matrix_path = res_dir / "w10_a2_multiround_matrix.csv"
    traj_path = res_dir / "w10_a2_per_round_trajectory.csv"
    summary_path = res_dir / "w10_a2_stress_summary.json"
    probe_path = res_dir / "w10_a2_probe_stratification.json"

    with matrix_path.open("r", encoding="utf-8") as fh:
        matrix_rows = list(csv.DictReader(fh))
    assert len(matrix_rows) == 2 * len(DEFAULT_W10_SCENARIOS)

    with traj_path.open("r", encoding="utf-8") as fh:
        traj_rows = list(csv.DictReader(fh))
    assert len(traj_rows) == 2 * len(DEFAULT_W10_SCENARIOS) * 3

    probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe_data["test_split_locked"] is True
    assert probe_data["stratified_5class_probe"]["all_classes_covered"] is True
    assert probe_data["legacy_w09_prefix_probe"]["class_counts"]["gear"] == 0
    assert probe_data["legacy_w09_prefix_probe"]["class_counts"]["rpm"] == 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["ledger_backend"] == "blockchain_simulator_v1"
    assert summary["test_split_locked"] is True
    assert summary["threshold_governance"] == "PENDING_MENTOR"

    # Verify every entry in SHA256SUMS.txt + zero BOM/CRLF/personal paths
    lines = [ln.strip() for ln in sha_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 10
    for line in lines:
        expected_hash, rel_path = line.split("  ", 1)
        fp = _PKG_ROOT / rel_path
        assert fp.is_file(), f"Missing artifact listed in SHA256SUMS.txt: {rel_path}"
        raw = fp.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {rel_path}"
        assert b"\r\n" not in raw, f"CRLF detected in {rel_path}"
        assert hashlib.sha256(raw).hexdigest() == expected_hash
        text = raw.decode("utf-8")
        forbidden_tokens = ("C:" + "\\Users\\", "D:" + "\\SGOD", "C:" + "/Users/", "D:" + "/SGOD")
        for token in forbidden_tokens:
            assert token not in text, f"Personal path token leaked in {rel_path}"
