"""Comprehensive 16-test suite for SGOD-P2-W05-A3 (Metrics v1, Confusion Matrix, Phase2Evaluator, Ablation)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w05_a3.can_id_ablation import compute_can_id_ablation
from src.w05_a3.confusion_matrix import (
    compute_confusion_matrix,
    export_confusion_matrix,
)
from src.w05_a3.metrics import (
    DEFAULT_CLASS_ORDER,
    aggregate_three_seeds,
    compute_classification_metrics,
)
from src.w05_a3.phase2_evaluator import EvaluationSpec, Phase2Evaluator


def _write_fake_run(
    root: Path,
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    sample_ids: list[str] | None = None,
    frozen: object = True,
    profile: str = "b2_baseline_a_23",
    corrupt_sha: bool = False,
) -> EvaluationSpec:
    npz_p = root / f"{name}.npz"
    if sample_ids is not None:
        np.savez_compressed(npz_p, y_true=y_true, y_pred=y_pred, y_prob=y_prob, sample_ids=np.asarray(sample_ids))
    else:
        np.savez_compressed(npz_p, y_true=y_true, y_pred=y_pred, y_prob=y_prob)

    pt_p = root / f"{name}.pt"
    pt_p.write_bytes(b"fake-weights-bytes")
    sha = hashlib.sha256(pt_p.read_bytes()).hexdigest()
    if corrupt_sha:
        sha = "0" * 64
    meta_p = root / f"{name}.meta.json"
    meta_p.write_text(
        json.dumps(
            {
                "checkpoint_frozen": frozen,
                "checkpoint_sha256": sha,
                "feature_profile": profile,
                "training_origin": "SYNTHETIC",
                "split_manifest_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )
    return EvaluationSpec(
        run_id=name,
        model_profile=profile,
        seed=42,
        npz_path=npz_p,
        checkpoint_pt_path=pt_p,
        checkpoint_meta_path=meta_p,
    )


def test_metrics_perfect_multiclass() -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    m = compute_classification_metrics(y, y, p)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["f1_macro"] == pytest.approx(1.0)
    assert m["benign_fpr"] == pytest.approx(0.0)
    assert m["attack_roc_auc"] == pytest.approx(1.0)
    assert m["zero_division_audit"]["has_zero_division"] is False


def test_metrics_binary_mode() -> None:
    yt = np.array([0, 0, 1, 1], dtype=np.int64)
    yp = np.array([0, 1, 1, 1], dtype=np.int64)
    m = compute_classification_metrics(yt, yp, class_order=("normal", "attack"))
    assert m["num_classes"] == 2
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["benign_fpr"] == pytest.approx(0.5)


def test_metrics_zero_division_explicit_audit_no_nan() -> None:
    yt = np.array([0, 0, 1, 1], dtype=np.int64)
    yp = np.array([0, 0, 1, 1], dtype=np.int64)
    m = compute_classification_metrics(yt, yp)
    audit = m["zero_division_audit"]
    assert audit["has_zero_division"] is True
    assert set(audit["missing_in_true"]) == {"fuzzy", "gear", "rpm"}
    assert np.isfinite(m["f1_macro"])


def test_metrics_rejects_invalid_labels() -> None:
    with pytest.raises(ValueError):
        compute_classification_metrics(np.array([0, 5]), np.array([0, 1]))


def test_confusion_matrix_axes_and_export(tmp_path: Path) -> None:
    yt = np.array([0, 0, 2, 4], dtype=np.int64)
    yp = np.array([0, 2, 2, 4], dtype=np.int64)
    cm = compute_confusion_matrix(yt, yp)
    assert cm.shape == (5, 5)
    assert cm[0, 2] == 1  # actual=normal(0), predicted=fuzzy(2)
    out = export_confusion_matrix(
        cm,
        run_id="TEST_RUN",
        class_order=DEFAULT_CLASS_ORDER,
        cm_dir=tmp_path / "cm",
        fig_dir=tmp_path / "fig",
        require_png=False,
    )
    assert (tmp_path / "cm" / out["csv"]).is_file()
    assert (tmp_path / "cm" / out["json"]).is_file()
    if out["counts_png"] is not None:
        assert (tmp_path / "fig" / out["counts_png"]).is_file()
    if out["normalized_png"] is not None:
        assert (tmp_path / "fig" / out["normalized_png"]).is_file()


def test_aggregate_three_seeds_complete_and_partial() -> None:
    runs = [
        {
            "model_profile": "b2_baseline_a_23",
            "seed": s,
            "evaluation_status": "EVALUATED_OBSERVED",
            "observation_type": "observed",
            "accuracy": 0.90 + 0.01 * i,
            "precision_macro": 0.90,
            "recall_macro": 0.90,
            "f1_macro": 0.90 + 0.01 * i,
            "f1_weighted": 0.90,
            "benign_fpr": 0.01,
        }
        for i, s in enumerate((42, 43, 44))
    ]
    agg = aggregate_three_seeds(runs, profile="b2_baseline_a_23", ddof=1)
    assert agg["status"] == "COMPLETE (3/3 seeds)"
    acc_row = next(r for r in agg["metrics"] if r["metric"] == "accuracy")
    assert acc_row["mean"] == pytest.approx(0.91)
    assert acc_row["std"] == pytest.approx(0.01)

    partial = aggregate_three_seeds(runs[:1], profile="b2_baseline_a_23", ddof=1)
    assert partial["status"] == "PARTIAL (1/3 seeds)"
    assert partial["metrics"][0]["std"] is None


def test_aggregate_three_seeds_rejects_mixed_observation_types() -> None:
    runs = [
        {
            "model_profile": "p",
            "seed": 42,
            "evaluation_status": "EVALUATED_OBSERVED",
            "observation_type": "observed",
            "accuracy": 0.9,
            "precision_macro": 0.9,
            "recall_macro": 0.9,
            "f1_macro": 0.9,
            "f1_weighted": 0.9,
            "benign_fpr": 0.01,
        },
        {
            "model_profile": "p",
            "seed": 43,
            "evaluation_status": "EVALUATED_OBSERVED",
            "observation_type": "inferred",
            "accuracy": 0.9,
            "precision_macro": 0.9,
            "recall_macro": 0.9,
            "f1_macro": 0.9,
            "f1_weighted": 0.9,
            "benign_fpr": 0.01,
        },
    ]
    with pytest.raises(ValueError, match="Cannot mix observation types"):
        aggregate_three_seeds(runs, profile="p")


def test_evaluator_accepts_frozen_comparable_runs(tmp_path: Path) -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    sids = [f"f.csv:{i}" for i in range(5)]
    s1 = _write_fake_run(tmp_path, "r1", y, y, p, sample_ids=sids, profile="b2_baseline_a_23")
    s2 = _write_fake_run(tmp_path, "r2", y, y, p, sample_ids=sids, profile="b2_baseline_b_22")
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    r1 = ev.evaluate_run(s1)
    r2 = ev.evaluate_run(s2)
    assert r1["has_sample_ids"] is True
    assert r1["sample_ids_sha256"] == r2["sample_ids_sha256"]


def test_evaluator_rejects_unfrozen_string_frozen_and_bad_sha(tmp_path: Path) -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=False)

    with pytest.raises(ValueError, match="CHECKPOINT_NOT_FROZEN"):
        ev.evaluate_run(_write_fake_run(tmp_path, "u1", y, y, p, frozen=False))
    with pytest.raises(TypeError, match="strict bool"):
        ev.evaluate_run(_write_fake_run(tmp_path, "u2", y, y, p, frozen="true"))
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        ev.evaluate_run(_write_fake_run(tmp_path, "u3", y, y, p, corrupt_sha=True))


def test_evaluator_rejects_non_comparable_sample_ids(tmp_path: Path) -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    s1 = _write_fake_run(tmp_path, "c1", y, y, p, sample_ids=["a:1", "a:2", "a:3", "a:4", "a:5"])
    s2 = _write_fake_run(tmp_path, "c2", y, y, p, sample_ids=["a:1", "a:2", "a:3", "a:4", "a:99"])
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    ev.evaluate_run(s1)
    with pytest.raises(ValueError, match="COMPARABILITY_MISMATCH"):
        ev.evaluate_run(s2)


def test_can_id_ablation_paired_deltas() -> None:
    def _mk(prof: str, seed: int, f1: float, fpr: float, fuzzy_rec: float) -> dict[str, object]:
        return {
            "model_profile": prof,
            "seed": seed,
            "accuracy": f1,
            "precision_macro": f1,
            "recall_macro": f1,
            "f1_macro": f1,
            "f1_weighted": f1,
            "benign_fpr": fpr,
            "per_class": {"fuzzy": {"recall": fuzzy_rec, "f1": fuzzy_rec}},
        }

    runs = [
        _mk("b2_baseline_a_23", 42, 0.95, 0.015, 1.0),
        _mk("b2_baseline_b_22", 42, 0.94, 0.010, 0.99),
        _mk("b2_baseline_a_23", 43, 0.95, 0.015, 1.0),
        _mk("b2_baseline_b_22", 43, 0.94, 0.010, 0.99),
        _mk("b2_baseline_a_23", 44, 0.95, 0.015, 1.0),
        _mk("b2_baseline_b_22", 44, 0.94, 0.010, 0.99),
    ]
    abl = compute_can_id_ablation(runs)
    assert abl["status"] == "COMPLETE (3/3 paired seeds)"
    assert abl["summary_delta_23f_minus_22f"]["f1_macro"]["mean"] == pytest.approx(0.01)
    assert abl["summary_delta_23f_minus_22f"]["benign_fpr"]["mean"] == pytest.approx(0.005)
    assert abl["summary_delta_23f_minus_22f"]["fuzzy_recall"]["mean"] == pytest.approx(0.01)


def test_metrics_rejects_bad_probs_float_pred_and_nan_zero_division() -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    with pytest.raises(TypeError, match="integer dtype"):
        compute_classification_metrics(y, y.astype(np.float32), p)
    p_bad = p.copy()
    p_bad[0, 0] = 1.2
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        compute_classification_metrics(y, y, p_bad)
    y_wrong = np.array([1, 1, 2, 3, 4], dtype=np.int64)
    with pytest.raises(ValueError, match="argmax"):
        compute_classification_metrics(y, y_wrong, p)
    with pytest.raises(ValueError, match="zero_division"):
        compute_classification_metrics(y, y, p, zero_division=float("nan"))


def test_evaluator_enforces_w05_sample_ids_after_legacy_w04_and_honest_ckpt_status(tmp_path: Path) -> None:
    y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    p = np.eye(5, dtype=np.float32)
    # 1. Legacy W04 run without sample_ids
    w04_npz = tmp_path / "w04.npz"
    np.savez_compressed(w04_npz, y_true=y, y_pred=y, y_prob=p)
    w04_spec = EvaluationSpec(
        run_id="W04",
        model_profile="hcrl_frame_18",
        seed=42,
        npz_path=w04_npz,
        require_sample_ids=False,
    )
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    r0 = ev.evaluate_run(w04_spec)
    assert r0["checkpoint_verified"] is False
    assert r0["checkpoint_frozen"] is None
    assert r0["comparability_mode"] == "y_true_only_legacy_w04"

    # 2. First W05 run sets reference sample_ids; second W05 run with mismatched sample_ids MUST fail!
    s1 = _write_fake_run(tmp_path, "w5_1", y, y, p, sample_ids=["a:1", "a:2", "a:3", "a:4", "a:5"])
    s2_bad = _write_fake_run(tmp_path, "w5_2", y, y, p, sample_ids=["a:1", "a:2", "a:3", "a:4", "a:99"])
    r1 = ev.evaluate_run(s1)
    assert r1["checkpoint_verified"] is True
    assert r1["checkpoint_frozen"] is True
    with pytest.raises(ValueError, match="COMPARABILITY_MISMATCH"):
        ev.evaluate_run(s2_bad)


def test_ablation_rejects_inferred_and_duplicate_seed() -> None:
    base = {
        "model_profile": "b2_baseline_a_23",
        "seed": 42,
        "observation_type": "inferred",
        "accuracy": 0.9,
        "precision_macro": 0.9,
        "recall_macro": 0.9,
        "f1_macro": 0.9,
        "f1_weighted": 0.9,
        "benign_fpr": 0.01,
        "per_class": {"fuzzy": {"recall": 0.9, "f1": 0.9}},
    }
    with pytest.raises(ValueError, match="NON_OBSERVED_RUN"):
        compute_can_id_ablation([base])
    obs = dict(base, observation_type="observed")
    with pytest.raises(ValueError, match="DUPLICATE_SEED"):
        compute_can_id_ablation([obs, obs])
