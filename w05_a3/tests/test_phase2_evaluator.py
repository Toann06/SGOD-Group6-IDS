"""Tests for w05_a3.src.phase2_evaluator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from w05_a3.src.metrics import MetricsValidationError
from w05_a3.src.phase2_evaluator import (
    CheckpointIntegrityError,
    ComparabilityError,
    Phase2Evaluator,
    compute_model_signature,
    sha256_file,
)


def _write_synthetic_bundle(
    root: Path,
    *,
    profile: str = "hcrl_frame_18",
    seed: int = 42,
    checkpoint_frozen: bool = True,
    corrupt_sig: bool = False,
    wrong_feature_order: bool = False,
    wrong_feature_dim: bool = False,
    wrong_class_order: bool = False,
) -> tuple[Path, Path, Path]:
    exp_cfg = json.loads((_REPO_ROOT / "configs" / "w04_a3" / "experiment_config.json").read_text(encoding="utf-8"))
    prof_cfg = exp_cfg["feature_profiles"][profile]
    feature_order = list(prof_cfg["feature_order"])
    n_features = int(prof_cfg["n_features"])

    if wrong_feature_order:
        feature_order[0], feature_order[1] = feature_order[1], feature_order[0]
    if wrong_feature_dim:
        n_features += 1

    root.mkdir(parents=True, exist_ok=True)
    ckpt_path = root / f"{profile}_s{seed}.pt"
    ckpt_path.write_bytes(b"SGOD_TEST_CKPT_BYTES_" + f"{profile}_{seed}".encode("utf-8"))

    class_order = ["normal", "dos", "fuzzy", "rpm", "gear"] if wrong_class_order else ["normal", "dos", "fuzzy", "gear", "rpm"]
    meta: dict[str, object] = {
        "contract_version": "1.0.0",
        "weight_serialization_format": "sgod-torch-bin-v1",
        "model_id": "mlp_baseline",
        "model_version": "1.0.0",
        "input_mode": "frame_2d",
        "sequence_length": None,
        "schema_version": prof_cfg["schema_version"],
        "feature_profile": profile,
        "n_features": n_features,
        "feature_order": feature_order,
        "task_mode": "multiclass",
        "num_classes": 5,
        "class_order": class_order,
        "training_origin": "SYNTHETIC",
        "is_mock_or_sample": True,
        "seed": seed,
        "split_manifest_sha256": "b" * 64,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_frozen": checkpoint_frozen,
        "state_dict_shapes": {
            "backbone.0.weight": [128, n_features],
            "classifier.weight": [5, 64],
        },
    }
    meta["model_signature"] = "0" * 64 if corrupt_sig else compute_model_signature(meta)

    meta_path = root / f"{profile}_s{seed}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    y_true = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    y_prob = np.eye(5, dtype=np.float32)[y_pred]
    npz_path = root / f"{profile}_s{seed}.npz"
    np.savez(npz_path, y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    return npz_path, meta_path, ckpt_path


def test_real_w04_a2_checkpoint_evaluates_cleanly() -> None:
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    res = ev.evaluate_artifact(
        run_id="A2_W04_18F_S42_REAL_100K",
        npz_path=_REPO_ROOT / "results" / "w04_a2" / "real_hcrl_100k_test_predictions.npz",
        meta_path=_REPO_ROOT / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.meta.json",
        checkpoint_path=_REPO_ROOT / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt",
        summary_path=_REPO_ROOT / "results" / "w04_a2" / "real_hcrl_100k_train_summary.json",
        expected_profile="hcrl_frame_18",
        expected_seed=42,
    )
    assert res["evaluation_status"] == "EVALUATED_OBSERVED"
    assert res["observation_type"] == "observed"
    assert res["sample_count"] == 15002
    assert res["accuracy"] == pytest.approx(0.994067, abs=1e-6)
    assert res["f1_macro"] == pytest.approx(0.972996, abs=1e-6)
    assert res["precision_weighted"] == pytest.approx(0.994520, abs=1e-6)
    assert res["recall_weighted"] == pytest.approx(0.994067, abs=1e-6)
    assert res["evaluator_runtime"]["reads_precomputed_npz"] is True
    assert res["evaluator_runtime"]["checkpoint_inference_executed"] is False
    assert res["evaluator_runtime"]["checkpoint_verification_mode"] == "sha256_and_metadata_only"


def test_evaluator_guards_and_rejections(tmp_path: Path) -> None:
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)

    # Missing file
    with pytest.raises(FileNotFoundError):
        ev.evaluate_artifact(
            run_id="MISSING",
            npz_path=tmp_path / "missing.npz",
            meta_path=tmp_path / "missing.meta.json",
        )

    # Unfrozen checkpoint rejected
    npz, meta, ckpt = _write_synthetic_bundle(tmp_path / "unfrozen", checkpoint_frozen=False)
    with pytest.raises(CheckpointIntegrityError):
        ev.evaluate_artifact(run_id="UNFROZEN", npz_path=npz, meta_path=meta, checkpoint_path=ckpt)

    # Corrupt model_signature rejected
    (tmp_path / "sig").mkdir()
    npz_s, meta_s, ckpt_s = _write_synthetic_bundle(tmp_path / "sig", corrupt_sig=True)
    with pytest.raises(CheckpointIntegrityError):
        ev.evaluate_artifact(run_id="BAD_SIG", npz_path=npz_s, meta_path=meta_s, checkpoint_path=ckpt_s)

    # Wrong feature dim rejected
    (tmp_path / "dim").mkdir()
    npz_d, meta_d, ckpt_d = _write_synthetic_bundle(tmp_path / "dim", wrong_feature_dim=True)
    with pytest.raises(CheckpointIntegrityError):
        ev.evaluate_artifact(run_id="BAD_DIM", npz_path=npz_d, meta_path=meta_d, checkpoint_path=ckpt_d)

    # Wrong feature order rejected
    (tmp_path / "order").mkdir()
    npz_o, meta_o, ckpt_o = _write_synthetic_bundle(tmp_path / "order", wrong_feature_order=True)
    with pytest.raises(CheckpointIntegrityError):
        ev.evaluate_artifact(run_id="BAD_ORDER", npz_path=npz_o, meta_path=meta_o, checkpoint_path=ckpt_o)

    # Wrong label mapping rejected
    (tmp_path / "cls").mkdir()
    npz_c, meta_c, ckpt_c = _write_synthetic_bundle(tmp_path / "cls", wrong_class_order=True)
    with pytest.raises(CheckpointIntegrityError):
        ev.evaluate_artifact(run_id="BAD_CLS", npz_path=npz_c, meta_path=meta_c, checkpoint_path=ckpt_c)

    # Comparability gate rejects mismatched origins/sample counts
    (tmp_path / "ok23").mkdir()
    npz_23, meta_23, ckpt_23 = _write_synthetic_bundle(tmp_path / "ok23", profile="b2_baseline_a_23")
    run_23 = ev.evaluate_artifact(run_id="OK_23", npz_path=npz_23, meta_path=meta_23, checkpoint_path=ckpt_23)
    run_real = ev.evaluate_artifact(
        run_id="REAL_18",
        npz_path=_REPO_ROOT / "results" / "w04_a2" / "real_hcrl_100k_test_predictions.npz",
        meta_path=_REPO_ROOT / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.meta.json",
    )
    with pytest.raises(ComparabilityError):
        ev.check_comparable(run_real, run_23)


def test_deliverable_manifest_discovery_partial_vs_complete(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / "results" / "w05_a2").mkdir(parents=True)
    (fake_repo / "checkpoints" / "w05_a2").mkdir(parents=True)
    eval_cfg = json.loads((_REPO_ROOT / "w05_a3" / "config" / "evaluation_config.json").read_text(encoding="utf-8"))

    # Start with only 1 of 6 expected deliverables -> PARTIAL_WAITING_FOR_A2_CHECKPOINTS
    first_slot = eval_cfg["expected_a2_deliverables"][0]
    npz0, meta0, ckpt0 = _write_synthetic_bundle(tmp_path / "slot0", profile=first_slot["feature_profile"], seed=first_slot["seed"])
    (fake_repo / first_slot["npz_path"]).write_bytes(npz0.read_bytes())
    (fake_repo / first_slot["meta_path"]).write_bytes(meta0.read_bytes())
    (fake_repo / first_slot["checkpoint_path"]).write_bytes(ckpt0.read_bytes())

    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    partial_rep = ev.evaluate_deliverable_manifest(repo_root=fake_repo)
    assert partial_rep["overall_status"] == "PARTIAL_WAITING_FOR_A2_CHECKPOINTS"
    assert partial_rep["evaluated_w05_npz_count"] == 1
    assert len(partial_rep["missing_deliverables"]) == 5

    # Populate all remaining 5 slots -> COMPLETE with 6/6 evaluated
    for idx, slot in enumerate(eval_cfg["expected_a2_deliverables"][1:], start=1):
        npzi, metai, ckpti = _write_synthetic_bundle(tmp_path / f"slot{idx}", profile=slot["feature_profile"], seed=slot["seed"])
        (fake_repo / slot["npz_path"]).write_bytes(npzi.read_bytes())
        (fake_repo / slot["meta_path"]).write_bytes(metai.read_bytes())
        (fake_repo / slot["checkpoint_path"]).write_bytes(ckpti.read_bytes())

    full_rep = ev.evaluate_deliverable_manifest(repo_root=fake_repo)
    assert full_rep["overall_status"] == "COMPLETE"
    assert full_rep["evaluated_w05_npz_count"] == 6
    assert full_rep["three_seed_summaries"]["b2_baseline_a_23"]["status"] == "COMPLETE"
    assert full_rep["three_seed_summaries"]["b2_baseline_b_22"]["status"] == "COMPLETE"
    exported = ev.export_metrics_v1_bundle(full_rep, results_dir=tmp_path / "out")
    assert Path(exported["metrics_v1_csv"]).is_file()
    assert Path(exported["metrics_v1_json"]).is_file()


def test_unfrozen_missing_dirs_handled_cleanly(tmp_path: Path) -> None:
    # Ensure _write_synthetic_bundle works when folder created first and invalid y_prob rejected.
    sub = tmp_path / "bad_prob"
    sub.mkdir()
    npz, meta, ckpt = _write_synthetic_bundle(sub)
    bad_prob = np.full((6, 5), 0.5, dtype=np.float32)  # sums to 2.5
    np.savez(npz, y_true=np.array([0, 0, 1, 2, 3, 4], dtype=np.int64), y_pred=np.array([0, 0, 1, 2, 3, 4], dtype=np.int64), y_prob=bad_prob)
    ev = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    with pytest.raises(MetricsValidationError):
        ev.evaluate_artifact(run_id="BAD_PROB", npz_path=npz, meta_path=meta, checkpoint_path=ckpt)
