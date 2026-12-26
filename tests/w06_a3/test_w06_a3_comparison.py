"""Unit & synthetic-fixture tests for SGOD-P2-W06-A3 model comparison framework.

All synthetic predictions created inside pytest tmp_path are strictly labeled SYNTHETIC
and are never mixed into official observed experiment reports.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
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
    *,
    prob_shift: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(y_true)
    main_p = 0.90 - prob_shift
    other_p = (1.0 - main_p) / 4.0
    probs = np.full((n, 5), other_p, dtype=np.float32)
    probs[np.arange(n), y_pred] = main_p
    np.savez(path, y_true=y_true, y_pred=y_pred, y_prob=probs, sample_ids=sample_ids)


def _write_synthetic_ckpt(
    ckpt_dir: Path,
    stem: str,
    *,
    model_id: str,
    profile: str,
    seed: int,
    frozen: bool = True,
    split_manifest_sha256: str = "synthetic_manifest_hash",
    task_mode: str = "multiclass",
) -> tuple[Path, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path = ckpt_dir / f"{stem}.pt"
    meta_path = ckpt_dir / f"{stem}.meta.json"
    pt_bytes = f"SYNTHETIC_FIXTURE_{stem}".encode()
    pt_path.write_bytes(pt_bytes)
    dim = 23 if profile == "b2_baseline_a_23" else 22
    meta = {
        "model_id": model_id,
        "feature_profile": profile,
        "seed": seed,
        "checkpoint_frozen": frozen,
        "checkpoint_sha256": hashlib.sha256(pt_bytes).hexdigest(),
        "training_origin": "SYNTHETIC_FIXTURE_ONLY",
        "split_manifest_sha256": split_manifest_sha256,
        "task_mode": task_mode,
        "scaler_policy": "train_only_standard_scaler",
        "scaler_stats": {
            "feature_profile": profile,
            "mean": [0.0] * dim,
            "std": [1.0] * dim,
        },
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
                "task_mode": "multiclass",
                "split_manifest_sha256": "synthetic_manifest_hash",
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
        pt_bytes = f"SYNTH_BEST_CNN1D_{tag}".encode()
        pt_best.write_bytes(pt_bytes)
        (ckpt_dir / f"cnn1d_{prof}_best.meta.json").write_text(
            json.dumps(
                {
                    "model_id": "cnn1d_seq",
                    "feature_profile": prof,
                    "seed": 43,
                    "checkpoint_frozen": True,
                    "checkpoint_sha256": hashlib.sha256(pt_bytes).hexdigest(),
                    "task_mode": "multiclass",
                    "split_manifest_sha256": "synthetic_manifest_hash",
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


def test_p1_01_no_generic_npz_fallback_and_forbid_duplicate_artifact(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_P101:row_{i}" for i in range(len(y_true))])

    res_dir = tmp_path / "results" / "w06_a2"
    # Generic filename without architecture prefix must never be picked up by cnn1d or lstm.
    _write_synthetic_npz(res_dir / "predictions_23f_seed42.npz", y_true, y_true.copy(), sample_ids)

    cnn_spec, cnn_missing = discover_candidate_runs(tmp_path, model_id="cnn1d", display_name="1D-CNN")
    lstm_spec, lstm_missing = discover_candidate_runs(tmp_path, model_id="lstm", display_name="LSTM")
    assert len(cnn_spec.eval_specs) == 0
    assert len(cnn_missing) == 6
    assert len(lstm_spec.eval_specs) == 0
    assert len(lstm_missing) == 6

    # Reusing the same .npz path within a group must be rejected.
    dup_npz = res_dir / "predictions_cnn1d_23f_seed42.npz"
    _write_synthetic_npz(dup_npz, y_true, y_true.copy(), sample_ids)
    dup_spec = ModelComparisonSpec(
        model_id="cnn1d",
        display_name="1D-CNN (DUP)",
        expected_checkpoint_model_ids=("cnn1d_seq",),
        eval_specs=(
            EvaluationSpec(run_id="R1", model_profile="b2_baseline_a_23", seed=42, npz_path=dup_npz),
            EvaluationSpec(run_id="R2", model_profile="b2_baseline_a_23", seed=43, npz_path=dup_npz),
        ),
    )
    with pytest.raises(ValueError, match="DUPLICATE_ARTIFACT_PATH"):
        evaluate_model_group(dup_spec, Phase2Evaluator(checkpoint_frozen=True, require_comparable=True), observation_type="synthetic")


def test_p1_02_strict_metadata_seed_scaler_split_task_and_6_checkpoints(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_P102:row_{i}" for i in range(len(y_true))])
    npz_ok = tmp_path / "ok.npz"
    _write_synthetic_npz(npz_ok, y_true, y_true.copy(), sample_ids)

    # 1. Missing scaler_policy/scaler_stats on 23f must fail closed.
    pt_no_scaler, meta_no_scaler = _write_synthetic_ckpt(
        tmp_path, "no_scaler", model_id="cnn1d_seq", profile="b2_baseline_a_23", seed=42
    )
    m_obj = json.loads(meta_no_scaler.read_text(encoding="utf-8"))
    m_obj.pop("scaler_policy")
    m_obj.pop("scaler_stats")
    meta_no_scaler.write_text(json.dumps(m_obj) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="SCALER_POLICY_MISMATCH"):
        evaluate_model_group(
            ModelComparisonSpec(
                model_id="cnn1d",
                display_name="CNN",
                expected_checkpoint_model_ids=("cnn1d_seq",),
                eval_specs=(
                    EvaluationSpec(
                        run_id="NO_SCALER",
                        model_profile="b2_baseline_a_23",
                        seed=42,
                        npz_path=npz_ok,
                        checkpoint_pt_path=pt_no_scaler,
                        checkpoint_meta_path=meta_no_scaler,
                    ),
                ),
            ),
            Phase2Evaluator(checkpoint_frozen=True, require_comparable=True),
            observation_type="synthetic",
        )

    # 2. Wrong task_mode and mismatched split_manifest_sha256 must fail closed.
    pt_bad_task, meta_bad_task = _write_synthetic_ckpt(
        tmp_path, "bad_task", model_id="cnn1d_seq", profile="b2_baseline_a_23", seed=42, task_mode="binary"
    )
    with pytest.raises(ValueError, match="TASK_MODE_MISMATCH"):
        evaluate_model_group(
            ModelComparisonSpec(
                model_id="cnn1d",
                display_name="CNN",
                expected_checkpoint_model_ids=("cnn1d_seq",),
                eval_specs=(
                    EvaluationSpec(
                        run_id="BAD_TASK",
                        model_profile="b2_baseline_a_23",
                        seed=42,
                        npz_path=npz_ok,
                        checkpoint_pt_path=pt_bad_task,
                        checkpoint_meta_path=meta_bad_task,
                    ),
                ),
            ),
            Phase2Evaluator(checkpoint_frozen=True, require_comparable=True),
            observation_type="synthetic",
        )

    pt_bad_split, meta_bad_split = _write_synthetic_ckpt(
        tmp_path,
        "bad_split",
        model_id="cnn1d_seq",
        profile="b2_baseline_a_23",
        seed=42,
        split_manifest_sha256="other_split_hash",
    )
    with pytest.raises(ValueError, match="SPLIT_MANIFEST_SHA256_MISMATCH"):
        evaluate_model_group(
            ModelComparisonSpec(
                model_id="cnn1d",
                display_name="CNN",
                expected_checkpoint_model_ids=("cnn1d_seq",),
                eval_specs=(
                    EvaluationSpec(
                        run_id="BAD_SPLIT",
                        model_profile="b2_baseline_a_23",
                        seed=42,
                        npz_path=npz_ok,
                        checkpoint_pt_path=pt_bad_split,
                        checkpoint_meta_path=meta_bad_split,
                    ),
                ),
            ),
            Phase2Evaluator(checkpoint_frozen=True, require_comparable=True),
            observation_type="synthetic",
            expected_split_manifest_sha256="expected_split_hash",
        )

    # 3. Missing seed in best checkpoint metadata must fail in discovery.
    w06_root = tmp_path / "w06_missing_seed"
    _write_synthetic_npz(
        w06_root / "results" / "w06_a2" / "predictions_cnn1d_23f_seed42.npz", y_true, y_true.copy(), sample_ids
    )
    _, meta_no_seed = _write_synthetic_ckpt(
        w06_root / "checkpoints" / "w06_a2",
        "cnn1d_b2_baseline_a_23_best",
        model_id="cnn1d_seq",
        profile="b2_baseline_a_23",
        seed=42,
    )
    ms_obj = json.loads(meta_no_seed.read_text(encoding="utf-8"))
    ms_obj.pop("seed")
    meta_no_seed.write_text(json.dumps(ms_obj) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="SEED_MISSING"):
        discover_candidate_runs(w06_root, model_id="cnn1d", display_name="1D-CNN")

    # 4. Missing one best .pt checkpoint must NOT allow overall_status == COMPLETE.
    full_root = tmp_path / "full_missing_ckpt"
    shift_idx = 0
    for prof, tag in (("b2_baseline_a_23", "23f"), ("b2_baseline_b_22", "22f")):
        for seed in (42, 43, 44):
            shift_idx += 1
            _write_synthetic_npz(
                full_root / "results" / "w05_a2" / f"predictions_{tag}_seed{seed}.npz",
                y_true,
                y_true.copy(),
                sample_ids,
                prob_shift=0.001 * shift_idx,
            )
            shift_idx += 1
            _write_synthetic_npz(
                full_root / "results" / "w06_a2" / f"predictions_cnn1d_{tag}_seed{seed}.npz",
                y_true,
                y_true.copy(),
                sample_ids,
                prob_shift=0.001 * shift_idx,
            )
        _write_synthetic_ckpt(full_root / "checkpoints" / "w05_a2", f"mlp_{prof}_best", model_id="mlp_baseline", profile=prof, seed=42 if tag == "23f" else 44)
    # Only create 23f best checkpoint for cnn1d, omit 22f best checkpoint.
    _write_synthetic_ckpt(full_root / "checkpoints" / "w06_a2", "cnn1d_b2_baseline_a_23_best", model_id="cnn1d_seq", profile="b2_baseline_a_23", seed=43)

    summary = run_w06_a3_pipeline(
        full_root,
        full_root,
        tmp_path / "out_missing_ckpt",
        candidate_models=(("cnn1d", "1D-CNN (SYNTH)"),),
    )
    assert summary["overall_status"] == "BLOCKED_MISSING_FROZEN_CHECKPOINT"


def test_p1_01_forbids_hardlink_and_byte_copy_across_architectures(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_DUP_CONTENT:row_{i}" for i in range(len(y_true))])

    def _build_base_root(root: Path) -> None:
        idx = 0
        for prof, tag in (("b2_baseline_a_23", "23f"), ("b2_baseline_b_22", "22f")):
            for seed in (42, 43, 44):
                idx += 1
                _write_synthetic_npz(
                    root / "results" / "w05_a2" / f"predictions_{tag}_seed{seed}.npz",
                    y_true,
                    y_true.copy(),
                    sample_ids,
                    prob_shift=0.001 * idx,
                )
                idx += 1
                _write_synthetic_npz(
                    root / "results" / "w06_a2" / f"predictions_cnn1d_{tag}_seed{seed}.npz",
                    y_true,
                    y_true.copy(),
                    sample_ids,
                    prob_shift=0.001 * idx,
                )
                idx += 1
                _write_synthetic_npz(
                    root / "results" / "w06_a2" / f"predictions_lstm_{tag}_seed{seed}.npz",
                    y_true,
                    y_true.copy(),
                    sample_ids,
                    prob_shift=0.001 * idx,
                )
            _write_synthetic_ckpt(root / "checkpoints" / "w05_a2", f"mlp_{prof}_best", model_id="mlp_baseline", profile=prof, seed=42 if tag == "23f" else 44)
            _write_synthetic_ckpt(root / "checkpoints" / "w06_a2", f"cnn1d_{prof}_best", model_id="cnn1d_seq", profile=prof, seed=43)
            _write_synthetic_ckpt(root / "checkpoints" / "w06_a2", f"lstm_{prof}_best", model_id="lstm_seq", profile=prof, seed=44)

    # 1. Byte-for-byte copy of CNN .npz under LSTM filename must be rejected.
    copy_root = tmp_path / "byte_copy"
    _build_base_root(copy_root)
    cnn_src = copy_root / "results" / "w06_a2" / "predictions_cnn1d_23f_seed42.npz"
    lstm_dst = copy_root / "results" / "w06_a2" / "predictions_lstm_23f_seed42.npz"
    shutil.copyfile(cnn_src, lstm_dst)
    with pytest.raises(ValueError, match="DUPLICATE_ARTIFACT_CONTENT"):
        run_w06_a3_pipeline(copy_root, copy_root, tmp_path / "out_copy")

    # 2. Hard link from CNN .npz to LSTM filename must also be rejected.
    link_root = tmp_path / "hard_link"
    _build_base_root(link_root)
    cnn_src_hl = link_root / "results" / "w06_a2" / "predictions_cnn1d_23f_seed42.npz"
    lstm_dst_hl = link_root / "results" / "w06_a2" / "predictions_lstm_23f_seed42.npz"
    lstm_dst_hl.unlink()
    os.link(cnn_src_hl, lstm_dst_hl)
    with pytest.raises(ValueError, match="DUPLICATE_ARTIFACT_CONTENT"):
        run_w06_a3_pipeline(link_root, link_root, tmp_path / "out_link")


def test_p1_03_missing_profile_does_not_plot_zero_bar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    sample_ids = np.array([f"SYNTH_P103:row_{i}" for i in range(len(y_true))])

    specs = []
    for seed in (42, 43, 44):
        p = tmp_path / f"cnn_23f_s{seed}.npz"
        _write_synthetic_npz(p, y_true, y_true.copy(), sample_ids)
        specs.append(EvaluationSpec(run_id=f"R{seed}", model_profile="b2_baseline_a_23", seed=seed, npz_path=p))

    # Only 23f runs exist; 22f is completely missing.
    grp = evaluate_model_group(
        ModelComparisonSpec(model_id="cnn1d", display_name="1D-CNN (23f only)", eval_specs=tuple(specs)),
        Phase2Evaluator(checkpoint_frozen=True, require_comparable=True),
        observation_type="synthetic",
    )

    drawn_texts: list[str] = []
    mpl_axes = importlib.import_module("matplotlib.axes")
    orig_text = mpl_axes.Axes.text

    def _spy_text(self: object, x_v: float, y_v: float, s: str, *args: object, **kwargs: object) -> object:
        drawn_texts.append(str(s))
        return orig_text(self, x_v, y_v, s, *args, **kwargs)

    monkeypatch.setattr(mpl_axes.Axes, "text", _spy_text)
    charts = plot_model_comparison_charts([grp], fig_dir=tmp_path / "figs_p103", require_png=True)
    assert len(charts) == 2
    assert "N/A" in drawn_texts
    # Benign FPR for 23f is 0.0 (perfect synthetic prediction), so 1 label is "0.0000",
    # while missing 22f must be "N/A" (never a second fabricated "0.0000").
    assert drawn_texts.count("N/A") == 2


def test_p1_04_blocked_rerun_cleans_stale_artifacts_and_manifest(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    fake_repo = tmp_path / "fake_repo"
    out_dir = fake_repo / "results" / "w06_a3"
    stale_cm = out_dir / "confusion_matrix" / "w06_cnn1d_23f_s43_confusion_matrix.csv"
    stale_fig = out_dir / "figures" / "w06_cnn1d_23f_s43_cm_counts.png"
    stale_cm.parent.mkdir(parents=True, exist_ok=True)
    stale_fig.parent.mkdir(parents=True, exist_ok=True)
    stale_cm.write_text("stale\n", encoding="utf-8")
    stale_fig.write_bytes(b"stale_png")

    summary = run_w06_a3_pipeline(repo_root, tmp_path / "empty_w06", out_dir, repo_root=fake_repo)
    assert summary["overall_status"] == "BLOCKED_WAITING_W06_A2_NPZ"
    assert not stale_cm.exists()
    assert not stale_fig.exists()
    manifest_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "w06_cnn1d_23f_s43" not in manifest_text
