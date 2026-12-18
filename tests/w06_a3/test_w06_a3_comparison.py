"""Unit & synthetic-fixture tests for SGOD-P2-W06-A3 model comparison framework.

All synthetic predictions created inside pytest tmp_path are strictly labeled SYNTHETIC
and are never mixed into official observed experiment reports.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.w05_a3.phase2_evaluator import EvaluationSpec, Phase2Evaluator
from src.w06_a3.model_comparison import (
    ModelComparisonSpec,
    compare_architecture_pair,
    discover_candidate_runs,
    evaluate_model_group,
    plot_model_comparison_charts,
    run_w06_a3_pipeline,
)


def _write_synthetic_npz(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_ids: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(y_true)
    probs = np.full((n, 5), 0.025, dtype=np.float32)
    probs[np.arange(n), y_pred] = 0.90
    np.savez(path, y_true=y_true, y_pred=y_pred, y_prob=probs, sample_ids=sample_ids)


def _write_synthetic_ckpt(
    ckpt_dir: Path,
    stem: str,
    *,
    model_id: str,
    profile: str,
    seed: int,
    frozen: bool = True,
) -> tuple[Path, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path = ckpt_dir / f"{stem}.pt"
    meta_path = ckpt_dir / f"{stem}.meta.json"
    pt_bytes = f"SYNTHETIC_FIXTURE_{stem}".encode("utf-8")
    pt_path.write_bytes(pt_bytes)
    meta = {
        "model_id": model_id,
        "feature_profile": profile,
        "seed": seed,
        "checkpoint_frozen": frozen,
        "checkpoint_sha256": hashlib.sha256(pt_bytes).hexdigest(),
        "training_origin": "SYNTHETIC_FIXTURE_ONLY",
        "split_manifest_sha256": "synthetic_manifest_hash",
    }
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8", newline="\n")
    return pt_path, meta_path


def test_w06_a3_blocks_unfrozen_mismatched_and_non_comparable_runs(tmp_path: Path) -> None:
    y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int64)
    sample_ids = np.array([f"SYNTHETIC:line_{i}" for i in range(len(y_true))])

    npz_ok = tmp_path / "ok.npz"
    _write_synthetic_npz(npz_ok, y_true, y_true.copy(), sample_ids)

    pt_unfrozen, meta_unfrozen = _write_synthetic_ckpt(
        tmp_path,
        "unfrozen",
        model_id="cnn_1d",
        profile="b2_baseline_a_23",
        seed=42,
        frozen=False,
    )
    evaluator = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    bad_frozen_spec = ModelComparisonSpec(
        model_id="cnn_1d",
        display_name="1D-CNN (SYNTHETIC)",
        expected_checkpoint_model_ids=("cnn_1d",),
        eval_specs=(
            EvaluationSpec(
                run_id="SYNTH_UNFROZEN",
                model_profile="b2_baseline_a_23",
                seed=42,
                npz_path=npz_ok,
                checkpoint_pt_path=pt_unfrozen,
                checkpoint_meta_path=meta_unfrozen,
            ),
        ),
    )
    with pytest.raises(ValueError, match="CHECKPOINT_NOT_FROZEN"):
        evaluate_model_group(bad_frozen_spec, evaluator, observation_type="synthetic")

    pt_wrong_id, meta_wrong_id = _write_synthetic_ckpt(
        tmp_path,
        "wrong_id",
        model_id="mlp_baseline",
        profile="b2_baseline_a_23",
        seed=42,
        frozen=True,
    )
    bad_id_spec = ModelComparisonSpec(
        model_id="cnn_1d",
        display_name="1D-CNN (SYNTHETIC)",
        expected_checkpoint_model_ids=("cnn_1d",),
        eval_specs=(
            EvaluationSpec(
                run_id="SYNTH_WRONG_ID",
                model_profile="b2_baseline_a_23",
                seed=42,
                npz_path=npz_ok,
                checkpoint_pt_path=pt_wrong_id,
                checkpoint_meta_path=meta_wrong_id,
            ),
        ),
    )
    with pytest.raises(ValueError, match="MODEL_ID_MISMATCH"):
        evaluate_model_group(bad_id_spec, evaluator, observation_type="synthetic")

    # Enforce scaler_policy / scaler_stats contract on 23f/22f metadata
    bad_scaler_pt = tmp_path / "bad_scaler.pt"
    bad_scaler_meta = tmp_path / "bad_scaler.meta.json"
    bad_scaler_pt.write_bytes(b"SYNTHETIC_BAD_SCALER")
    bad_scaler_meta.write_text(
        json.dumps(
            {
                "model_id": "cnn_1d",
                "feature_profile": "b2_baseline_a_23",
                "seed": 42,
                "checkpoint_frozen": True,
                "checkpoint_sha256": hashlib.sha256(b"SYNTHETIC_BAD_SCALER").hexdigest(),
                "scaler_policy": "train_only_standard_scaler",
                "scaler_stats": None,
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    bad_scaler_spec = ModelComparisonSpec(
        model_id="cnn_1d",
        display_name="1D-CNN (SYNTHETIC)",
        expected_checkpoint_model_ids=("cnn_1d",),
        eval_specs=(
            EvaluationSpec(
                run_id="SYNTH_BAD_SCALER",
                model_profile="b2_baseline_a_23",
                seed=42,
                npz_path=npz_ok,
                checkpoint_pt_path=bad_scaler_pt,
                checkpoint_meta_path=bad_scaler_meta,
            ),
        ),
    )
    with pytest.raises(ValueError, match="SCALER_STATS_MISSING"):
        evaluate_model_group(bad_scaler_spec, evaluator, observation_type="synthetic")

    # Comparability check rejects mismatched sample_ids
    npz_diff_ids = tmp_path / "diff_ids.npz"
    _write_synthetic_npz(
        npz_diff_ids,
        y_true,
        y_true.copy(),
        np.array([f"OTHER_SPLIT:line_{i}" for i in range(len(y_true))]),
    )
    pt_good, meta_good = _write_synthetic_ckpt(
        tmp_path,
        "good_cnn",
        model_id="cnn_1d",
        profile="b2_baseline_a_23",
        seed=42,
        frozen=True,
    )
    ev2 = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    ev2.evaluate_run(
        EvaluationSpec(
            run_id="REF",
            model_profile="b2_baseline_a_23",
            seed=42,
            npz_path=npz_ok,
            checkpoint_pt_path=pt_good,
            checkpoint_meta_path=meta_good,
        )
    )
    with pytest.raises(ValueError, match="COMPARABILITY_MISMATCH"):
        ev2.evaluate_run(
            EvaluationSpec(
                run_id="MISMATCH",
                model_profile="b2_baseline_a_23",
                seed=42,
                npz_path=npz_diff_ids,
            )
        )


def test_w06_a3_missing_w06_npz_reports_blocked_without_fabrication(tmp_path: Path) -> None:
    cand_spec, missing = discover_candidate_runs(tmp_path, model_id="cnn_1d", display_name="1D-CNN")
    assert len(cand_spec.eval_specs) == 0
    assert len(missing) == 6

    mlp_dummy = {
        "model_id": "mlp_baseline",
        "display_name": "MLPBaseline",
        "observation_type": "observed",
        "runs": [],
    }
    comp = compare_architecture_pair(mlp_dummy, None)
    assert comp["status"] == "BLOCKED_WAITING_W06_A2_NPZ"


def test_w06_a3_synthetic_three_seed_comparison_ddof1_and_charts(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_FILE:row_{i}" for i in range(len(y_true))])

    mlp_specs: list[EvaluationSpec] = []
    cnn_specs: list[EvaluationSpec] = []
    for prof, tag in (("b2_baseline_a_23", "23f"), ("b2_baseline_b_22", "22f")):
        for idx, seed in enumerate((42, 43, 44)):
            pred_mlp = y_true.copy()
            pred_mlp[0] = 2  # benign false positive across seeds
            if idx == 1:
                pred_mlp[6] = 0
            p_mlp = tmp_path / f"mlp_{tag}_s{seed}.npz"
            _write_synthetic_npz(p_mlp, y_true, pred_mlp, sample_ids)
            pt_m, meta_m = _write_synthetic_ckpt(
                tmp_path,
                f"mlp_{tag}_s{seed}",
                model_id="mlp_baseline",
                profile=prof,
                seed=seed,
                frozen=True,
            )
            mlp_specs.append(
                EvaluationSpec(
                    run_id=f"SYNTH_MLP_{tag}_{seed}",
                    model_profile=prof,
                    seed=seed,
                    npz_path=p_mlp,
                    checkpoint_pt_path=pt_m,
                    checkpoint_meta_path=meta_m,
                )
            )

            pred_cnn = y_true.copy()
            if idx == 2:
                pred_cnn[1] = 2
            p_cnn = tmp_path / f"cnn_{tag}_s{seed}.npz"
            _write_synthetic_npz(p_cnn, y_true, pred_cnn, sample_ids)
            pt_c, meta_c = _write_synthetic_ckpt(
                tmp_path,
                f"cnn_{tag}_s{seed}",
                model_id="cnn_1d",
                profile=prof,
                seed=seed,
                frozen=True,
            )
            cnn_specs.append(
                EvaluationSpec(
                    run_id=f"SYNTH_CNN_{tag}_{seed}",
                    model_profile=prof,
                    seed=seed,
                    npz_path=p_cnn,
                    checkpoint_pt_path=pt_c,
                    checkpoint_meta_path=meta_c,
                )
            )

    evaluator = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    mlp_grp = evaluate_model_group(
        ModelComparisonSpec(
            model_id="mlp_baseline",
            display_name="MLPBaseline (SYNTHETIC)",
            eval_specs=tuple(mlp_specs),
            expected_checkpoint_model_ids=("mlp_baseline",),
        ),
        evaluator,
        ddof=1,
        observation_type="synthetic",
    )
    cnn_grp = evaluate_model_group(
        ModelComparisonSpec(
            model_id="cnn_1d",
            display_name="1D-CNN (SYNTHETIC)",
            eval_specs=tuple(cnn_specs),
            expected_checkpoint_model_ids=("cnn_1d",),
        ),
        evaluator,
        ddof=1,
        observation_type="synthetic",
    )

    comp = compare_architecture_pair(mlp_grp, cnn_grp, ddof=1)
    assert comp["status"] == "COMPLETE"
    assert comp["profiles"]["b2_baseline_a_23"]["delta_summary_candidate_minus_baseline"]["f1_macro"]["mean"] > 0.0

    # Ensure ddof=1 sample std matches numpy ddof=1 directly
    f1s = [r["f1_macro"] for r in cnn_grp["runs"] if r["model_profile"] == "b2_baseline_a_23"]
    row_f1 = next(m for m in cnn_grp["profile_summaries"]["b2_baseline_a_23"]["metrics"] if m["metric"] == "f1_macro")
    assert row_f1["std"] == pytest.approx(float(np.std(f1s, ddof=1)))

    charts = plot_model_comparison_charts([mlp_grp, cnn_grp], fig_dir=tmp_path / "figs", require_png=True)
    assert len(charts) == 2
    assert (tmp_path / "figs" / "model_comparison_macro_f1.png").is_file()


def test_w06_a3_real_w05_baseline_runs_cleanly_with_blocked_w06(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    summary = run_w06_a3_pipeline(repo_root, tmp_path, tmp_path / "out_w06")
    assert summary["overall_status"] == "BLOCKED_WAITING_W06_A2_NPZ"
    assert summary["w05_baseline_observed_runs"] == 6
    assert summary["w06_candidate_observed_runs"] == 0
    assert (tmp_path / "out_w06" / "model_comparison_summary.csv").is_file()


def test_w06_a3_supports_w06_a2_cnn1d_seq_log1p_scaler_and_best_seed_ckpt(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_SEQ:row_{i}" for i in range(len(y_true))])

    res_dir = tmp_path / "results" / "w06_a2"
    ckpt_dir = tmp_path / "checkpoints" / "w06_a2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for prof, tag, dim in (("b2_baseline_a_23", "23f", 23), ("b2_baseline_b_22", "22f", 22)):
        for seed in (42, 43, 44):
            _write_synthetic_npz(res_dir / f"predictions_cnn1d_{tag}_seed{seed}.npz", y_true, y_true.copy(), sample_ids)
        pt_best = ckpt_dir / f"cnn1d_{prof}_best.pt"
        pt_bytes = f"SYNTH_BEST_CNN1D_{tag}".encode("utf-8")
        pt_best.write_bytes(pt_bytes)
        (ckpt_dir / f"cnn1d_{prof}_best.meta.json").write_text(
            json.dumps(
                {
                    "model_id": "cnn1d_seq",
                    "feature_profile": prof,
                    "seed": 43,
                    "checkpoint_frozen": True,
                    "checkpoint_sha256": hashlib.sha256(pt_bytes).hexdigest(),
                    "scaler_policy": "train_only_log1p_clip_standard_scaler",
                    "scaler_stats": {
                        "feature_profile": prof,
                        "mean": [0.0] * dim,
                        "std": [1.0] * dim,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    spec, missing = discover_candidate_runs(tmp_path, model_id="cnn1d", display_name="1D-CNN (SYNTH)")
    assert missing == []
    assert len(spec.eval_specs) == 6
    s43_specs = [s for s in spec.eval_specs if s.seed == 43]
    s42_specs = [s for s in spec.eval_specs if s.seed == 42]
    assert all(s.checkpoint_meta_path is not None for s in s43_specs)
    assert all(s.checkpoint_meta_path is None for s in s42_specs)

    grp = evaluate_model_group(spec, Phase2Evaluator(checkpoint_frozen=True, require_comparable=True), observation_type="synthetic")
    assert sum(1 for r in grp["runs"] if r["checkpoint_verified"]) == 2
