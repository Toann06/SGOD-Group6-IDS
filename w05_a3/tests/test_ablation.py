"""Tests for w05_a3.src.can_id_ablation (23f vs 22f FeatureSpec & Compatibility)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from w05_a3.src.can_id_ablation import (
    EXPECTED_BASELINE_A_23,
    EXPECTED_BASELINE_B_22,
    FeatureCompatibilityError,
    audit_feature_compatibility,
    run_can_id_ablation,
    validate_ablation_feature_pair,
)
from w05_a3.src.phase2_evaluator import Phase2Evaluator


def test_valid_23f_and_22f_ablation_pair() -> None:
    res = validate_ablation_feature_pair(EXPECTED_BASELINE_A_23, EXPECTED_BASELINE_B_22)
    assert res["baseline_a_count"] == 23
    assert res["baseline_b_count"] == 22
    assert res["removed_features"] == ["can_id_int"]
    assert res["added_features"] == []
    assert res["relative_order_preserved"] is True


def test_ablation_rejects_deprecated_feature_wrong_counts_and_wrong_order() -> None:
    # Legacy W03 payload_changed_bytes substitution must fail hard.
    legacy_w03 = json.loads(
        (_REPO_ROOT / "P1-W3-A3" / "configs" / "w03_a3" / "experiment_config.json").read_text(encoding="utf-8")
    )
    w03_23 = legacy_w03["feature_profiles"]["b2_baseline_a_23"]["feature_order"]
    w03_22 = legacy_w03["feature_profiles"]["b2_baseline_b_22"]["feature_order"]
    with pytest.raises(FeatureCompatibilityError, match="payload_changed_bytes"):
        validate_ablation_feature_pair(w03_23, w03_22)

    # Missing feature / wrong count
    with pytest.raises(FeatureCompatibilityError):
        validate_ablation_feature_pair(EXPECTED_BASELINE_A_23[:-1], EXPECTED_BASELINE_B_22)

    # Wrong feature order in 22f
    swapped_22 = list(EXPECTED_BASELINE_B_22)
    swapped_22[0], swapped_22[1] = swapped_22[1], swapped_22[0]
    with pytest.raises(FeatureCompatibilityError):
        validate_ablation_feature_pair(EXPECTED_BASELINE_A_23, swapped_22)


def test_ablation_insufficient_data_returns_partial_status() -> None:
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    report = run_can_id_ablation(evaluator=ev, baseline_a_run=None, baseline_b_run=None, repo_root=_REPO_ROOT)
    assert report.status == "PARTIAL_WAITING_FOR_A2_CHECKPOINTS"
    assert report.deltas is None
    assert report.removed_features == ["can_id_int"]
    assert report.relative_order_preserved is True


def test_ablation_comparable_runs_compute_exact_deltas() -> None:
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    shared_env = {
        "evaluation_protocol_id": ev.evaluation_protocol_id,
        "task_mode": "multiclass",
        "num_classes": 5,
        "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"],
        "origin": "SYNTHETIC",
        "dataset_split": "test",
        "sample_count": 100,
        "y_true_sha256": "c" * 64,
        "split_manifest_sha256": "d" * 64,
        "checkpoint_frozen": True,
    }
    base_per_class = [
        {"class_id": i, "class_name": n, "precision": 0.90, "recall": 0.90, "f1": 0.90, "fnr": 0.10}
        for i, n in enumerate(["normal", "dos", "fuzzy", "gear", "rpm"])
    ]
    cand_per_class = [
        {"class_id": i, "class_name": n, "precision": 0.85, "recall": 0.85, "f1": 0.85, "fnr": 0.15}
        for i, n in enumerate(["normal", "dos", "fuzzy", "gear", "rpm"])
    ]
    zero_cm = [[20 if i == j else 0 for j in range(5)] for i in range(5)]
    drop_cm = [[19 if i == j else (1 if j == 0 else 0) for j in range(5)] for i in range(5)]

    run_23 = {
        "model_profile": "b2_baseline_a_23",
        "accuracy": 0.95,
        "precision": 0.90,
        "recall": 0.90,
        "f1_macro": 0.90,
        "f1_weighted": 0.94,
        "benign_fpr": 0.01,
        "attack_roc_auc": 0.99,
        "attack_average_precision": 0.98,
        "per_class": base_per_class,
        "confusion_matrix": {"counts": zero_cm},
        "comparability_envelope": shared_env,
    }
    run_22 = {
        "model_profile": "b2_baseline_b_22",
        "accuracy": 0.90,
        "precision": 0.85,
        "recall": 0.85,
        "f1_macro": 0.85,
        "f1_weighted": 0.89,
        "benign_fpr": 0.02,
        "attack_roc_auc": 0.97,
        "attack_average_precision": 0.95,
        "per_class": cand_per_class,
        "confusion_matrix": {"counts": drop_cm},
        "comparability_envelope": shared_env,
    }

    report = run_can_id_ablation(evaluator=ev, baseline_a_run=run_23, baseline_b_run=run_22, repo_root=_REPO_ROOT)
    assert report.status == "COMPARED"
    assert report.strictly_comparable is True
    assert report.deltas is not None
    assert report.deltas["delta_accuracy"] == pytest.approx(-0.05)
    assert report.deltas["delta_f1_macro"] == pytest.approx(-0.05)
    assert report.deltas["delta_benign_fpr"] == pytest.approx(0.01)


def test_repo_feature_compatibility_audit_catches_real_issues() -> None:
    issues = audit_feature_compatibility(_REPO_ROOT)
    ids = {i.issue_id for i in issues}
    assert "FC_LEGACY_B2_BASELINE_A_23" in ids
    assert "FC_C1_DATALOADER_18F_ONLY" in ids
    assert "FC_W04_22F_SMOKE_ONLY_NO_23F_OR_MULTICLASS" in ids
    # Ensure 4-way locked 23f/22f specs (A3 W04, A2 config, A2 feature_config, B2 feature_extraction) match 100%.
    for mismatch_id in (
        "FC_A2_A3_MISMATCH_B2_BASELINE_A_23",
        "FC_A2_A3_MISMATCH_B2_BASELINE_B_22",
        "FC_A2_SOURCE_23F_MISMATCH",
        "FC_A2_SOURCE_22F_MISMATCH",
        "FC_B2_SOURCE_23F_MISMATCH",
        "FC_B2_SOURCE_22F_MISMATCH",
    ):
        assert mismatch_id not in ids
