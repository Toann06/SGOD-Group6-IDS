"""Unit, determinism, three-layer security gate, and artifact tests for SGOD-P3-W08-A2."""

from __future__ import annotations

import csv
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
        compare_state_dicts(ref, {"wrong_key": torch.zeros(1)})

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
