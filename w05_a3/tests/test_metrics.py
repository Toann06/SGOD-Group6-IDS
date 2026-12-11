"""Tests for w05_a3.src.metrics (Metrics v1 and 3-seed aggregation)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as skm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from w05_a3.src.metrics import (
    MetricsValidationError,
    aggregate_three_seed_runs,
    compute_metrics_v1,
)


def test_binary_classification_matches_sklearn() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 1, 1, 1]
    y_prob = [
        [0.9, 0.1],
        [0.85, 0.15],
        [0.8, 0.2],
        [0.4, 0.6],
        [0.55, 0.45],
        [0.2, 0.8],
        [0.1, 0.9],
        [0.05, 0.95],
    ]

    res = compute_metrics_v1(y_true, y_pred, task_mode="binary", y_prob=y_prob)
    assert res["num_classes"] == 2
    assert res["class_order"] == ["normal", "attack"]
    assert res["accuracy"] == pytest.approx(skm.accuracy_score(y_true, y_pred))
    assert res["macro_precision"] == pytest.approx(skm.precision_score(y_true, y_pred, average="macro"))
    assert res["macro_recall"] == pytest.approx(skm.recall_score(y_true, y_pred, average="macro"))
    assert res["macro_f1"] == pytest.approx(skm.f1_score(y_true, y_pred, average="macro"))
    assert res["weighted_f1"] == pytest.approx(skm.f1_score(y_true, y_pred, average="weighted"))
    assert res["micro_f1"] == pytest.approx(skm.f1_score(y_true, y_pred, average="micro"))
    assert res["benign_fpr"] == pytest.approx(0.25)
    assert res["attack_roc_auc"] == pytest.approx(skm.roc_auc_score(y_true, [p[1] for p in y_prob]))
    assert res["has_zero_division"] is False


def test_multiclass_per_class_and_averages_match_sklearn() -> None:
    y_true = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    y_pred = [0, 2, 1, 1, 2, 0, 3, 4, 4, 4]
    res = compute_metrics_v1(y_true, y_pred, task_mode="multiclass")

    assert res["accuracy"] == pytest.approx(skm.accuracy_score(y_true, y_pred))
    assert res["macro_precision"] == pytest.approx(skm.precision_score(y_true, y_pred, average="macro"))
    assert res["macro_recall"] == pytest.approx(skm.recall_score(y_true, y_pred, average="macro"))
    assert res["macro_f1"] == pytest.approx(skm.f1_score(y_true, y_pred, average="macro"))
    assert res["weighted_precision"] == pytest.approx(skm.precision_score(y_true, y_pred, average="weighted"))
    assert res["weighted_recall"] == pytest.approx(skm.recall_score(y_true, y_pred, average="weighted"))
    assert res["weighted_f1"] == pytest.approx(skm.f1_score(y_true, y_pred, average="weighted"))

    p_sk, r_sk, f1_sk, sup_sk = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3, 4]
    )
    for idx, cls_row in enumerate(res["per_class"]):
        assert cls_row["precision"] == pytest.approx(p_sk[idx])
        assert cls_row["recall"] == pytest.approx(r_sk[idx])
        assert cls_row["f1"] == pytest.approx(f1_sk[idx])
        assert cls_row["support"] == int(sup_sk[idx])


def test_unpredicted_class_and_zero_division_policies() -> None:
    # Class 4 ("rpm") has true samples but zero predictions -> zero precision + zero F1.
    y_true = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    y_pred = [0, 0, 1, 1, 2, 2, 3, 3, 0, 0]

    res_zero = compute_metrics_v1(y_true, y_pred, task_mode="multiclass", zero_division=0.0)
    assert res_zero["has_zero_division"] is True
    assert "rpm" in res_zero["missing_in_pred"]
    assert "rpm" in res_zero["zero_precision_classes"]
    assert res_zero["per_class"][4]["precision"] == 0.0
    assert res_zero["per_class"][4]["f1"] == 0.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_warn = compute_metrics_v1(y_true, y_pred, task_mode="multiclass", zero_division="warn")
        assert len(caught) >= 1
        assert res_warn["has_zero_division"] is True

    with pytest.raises(ZeroDivisionError):
        compute_metrics_v1(y_true, y_pred, task_mode="multiclass", zero_division="raise")


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([], [], task_mode="binary")
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([0, 1], [0], task_mode="binary")
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([[0, 1]], [[0, 1]], task_mode="binary")
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([0, 2], [0, 1], task_mode="binary")
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([0, -1], [0, 1], task_mode="binary")
    with pytest.raises(MetricsValidationError):
        compute_metrics_v1([0.0, 1.0], [0, 1], task_mode="binary")


def test_three_seed_aggregation_partial_complete_and_guard() -> None:
    base_run = {
        "model_profile": "b2_baseline_a_23",
        "dataset_split": "test",
        "task_mode": "multiclass",
        "origin": "REAL",
        "evaluation_protocol_id": "SGOD_P2_W05_EVAL_V1",
        "observation_type": "observed",
        "split_manifest_sha256": "a" * 64,
        "precision": 0.90,
        "recall": 0.90,
        "f1_weighted": 0.95,
        "benign_fpr": 0.01,
    }
    r42 = {**base_run, "seed": 42, "accuracy": 0.95, "f1_macro": 0.90}
    partial = aggregate_three_seed_runs([r42], profile="b2_baseline_a_23")
    assert partial["status"] == "PARTIAL (1/3 seeds)"
    assert partial["n_available"] == 1
    acc_row = next(row for row in partial["rows"] if row["metric"] == "accuracy")
    assert acc_row["seed_1"] == pytest.approx(0.95)
    assert acc_row["seed_2"] is None
    assert acc_row["std"] is None

    r43 = {**base_run, "seed": 43, "accuracy": 0.96, "f1_macro": 0.92}
    r44 = {**base_run, "seed": 44, "accuracy": 0.97, "f1_macro": 0.94}
    complete = aggregate_three_seed_runs([r42, r43, r44], profile="b2_baseline_a_23")
    assert complete["status"] == "COMPLETE"
    acc_c = next(row for row in complete["rows"] if row["metric"] == "accuracy")
    assert acc_c["mean"] == pytest.approx(0.96)
    assert acc_c["std"] == pytest.approx(float(np.std([0.95, 0.96, 0.97], ddof=1)))

    # Refuse mixing observed and inferred runs.
    inferred_r43 = {**r43, "observation_type": "inferred"}
    with pytest.raises(MetricsValidationError):
        aggregate_three_seed_runs([r42, inferred_r43], profile="b2_baseline_a_23")
