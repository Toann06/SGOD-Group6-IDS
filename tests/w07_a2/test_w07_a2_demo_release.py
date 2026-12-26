"""Unit, fail-closed guard, adapter, calibration, and artifact integrity tests for SGOD-P2-W07-A2."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from models.w06_a2.sequence_features import FEATURE_ORDER_23
from models.w06_a2.sequence_models import compute_state_dict_sha256
from scripts.w07_a2.run_w07_a2_demo_freeze import _load_hcrl_split
from src.w07_a2.demo_release_adapter import (
    DEMO_RELEASE_STATUS,
    DemoSequenceModelAdapter,
    apply_temperature_to_logits,
    canonicalize_sample_id,
    evaluate_temperature_policy_on_val,
    validate_canonical_disjoint_splits,
    validate_demo_sequence_input,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_g1_canonical_sample_id_blocks_zero_padded_alias_and_long_ids() -> None:
    assert canonicalize_sample_id("dos.csv", "01") == "dos.csv:1"
    assert canonicalize_sample_id("dos.csv", 1) == "dos.csv:1"
    # Long IDs (>64 chars) are preserved without <U64 truncation
    long_file = "a" * 80 + ".csv"
    cid = canonicalize_sample_id(long_file, 12345)
    assert len(cid) > 85
    assert cid.endswith(":12345")

    with pytest.raises(ValueError, match="SPLIT_LEAKAGE_OVERLAP"):
        validate_canonical_disjoint_splits(
            {
                "train": [("dos.csv", "01")],
                "val": [("dos.csv", "1")],
            }
        )
    with pytest.raises(ValueError, match="SPLIT_INTRA_DUPLICATE"):
        validate_canonical_disjoint_splits({"train": [("dos.csv", "007"), ("dos.csv", 7)]})
    with pytest.raises(ValueError, match="INVALID_SOURCE_LINE"):
        canonicalize_sample_id("dos.csv", -1)
    with pytest.raises(TypeError, match="INVALID_SOURCE_LINE"):
        canonicalize_sample_id("dos.csv", True)


def test_w05_a4_w05_demo_3d_can_guard_accepts_valid_and_blocks_invalid() -> None:
    x_ok = np.zeros((3, 16, 23), dtype=np.float32)
    x_ok[:, :, 0] = 256.0
    x_ok[:, :, 1] = 8.0
    x_ok[:, :, 10:18] = 1.0
    validate_demo_sequence_input(x_ok, FEATURE_ORDER_23)

    # Wrong ndim / empty / NaN
    with pytest.raises(ValueError, match="EXPECTED_3D_SEQUENCE"):
        validate_demo_sequence_input(x_ok.reshape(-1, 23), FEATURE_ORDER_23)
    with pytest.raises(ValueError, match="EMPTY_SEQUENCE_DIM"):
        validate_demo_sequence_input(np.zeros((2, 16, 0), dtype=np.float32), [])
    x_nan = x_ok.copy()
    x_nan[0, 3, 2] = np.nan
    with pytest.raises(ValueError, match="NON_FINITE_INPUT"):
        validate_demo_sequence_input(x_nan, FEATURE_ORDER_23)

    # Non-integer CAN ID / DLC / payload & DLC-mask mismatch
    x_frac_id = x_ok.copy()
    x_frac_id[0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="NON_INTEGER_CAN_ID"):
        validate_demo_sequence_input(x_frac_id, FEATURE_ORDER_23)

    x_bad_dlc = x_ok.copy()
    x_bad_dlc[0, 0, 1] = 9.0
    with pytest.raises(ValueError, match="OUT_OF_RANGE_DLC"):
        validate_demo_sequence_input(x_bad_dlc, FEATURE_ORDER_23)

    x_bad_mask = x_ok.copy()
    x_bad_mask[0, 0, 1] = 4.0  # masks still 1.0
    with pytest.raises(ValueError, match="DLC_MASK_MISMATCH"):
        validate_demo_sequence_input(x_bad_mask, FEATURE_ORDER_23)

    # Duplicate / missing schema columns
    with pytest.raises(ValueError, match="DUPLICATE_FEATURE_COLUMNS"):
        validate_demo_sequence_input(x_ok, ["dlc", "dlc", *FEATURE_ORDER_23[2:]])
    with pytest.raises(ValueError, match="MISSING_CAN_SCHEMA_COLS"):
        validate_demo_sequence_input(x_ok, ["can_id_int", "renamed_dlc", *FEATURE_ORDER_23[2:]])


def test_validation_temperature_sweep_and_apply_guards() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0, 1, 2, 3, 4] * 20, dtype=np.int64)
    logits = rng.normal(0.0, 0.4, size=(len(y), 5)).astype(np.float32)
    logits[np.arange(len(y)), y] += 2.0
    sweep = evaluate_temperature_policy_on_val(logits, y, t_min=0.15, t_max=2.00, t_step=0.05)
    assert 0.15 <= sweep["val_nll_optimal_temperature"] <= 2.00
    assert "summary_at_t1_00" in sweep
    assert "summary_at_t0_40" in sweep

    probs = apply_temperature_to_logits(logits, 0.5)
    assert probs.shape == (len(y), 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="INVALID_TEMPERATURE"):
        apply_temperature_to_logits(logits, 0.0)
    with pytest.raises(ValueError, match="INVALID_TEMPERATURE"):
        apply_temperature_to_logits(logits, -0.5)

    # P1-02 regression: sweep grid must be strictly fail-closed
    for bad_kwargs in (
        {"t_min": 0.0, "t_max": 1.0, "t_step": 0.1},
        {"t_min": -0.2, "t_max": 1.0, "t_step": 0.1},
        {"t_min": 1.5, "t_max": 0.5, "t_step": 0.1},
        {"t_min": 0.2, "t_max": 1.0, "t_step": -0.1},
        {"t_min": 0.2, "t_max": 1.0, "t_step": 0.0},
        {"t_min": 0.2, "t_max": 1.0, "t_step": float("inf")},
        {"t_min": float("nan"), "t_max": 1.0, "t_step": 0.1},
    ):
        with pytest.raises(ValueError, match="INVALID_TEMPERATURE_GRID"):
            evaluate_temperature_policy_on_val(logits, y, **bad_kwargs)


def test_temperature_scaling_extreme_overflow_rejected() -> None:
    logits = np.array([[1.5, -0.5, 0.2, 0.1, -1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="TEMPERATURE_SCALING_OVERFLOW"):
        apply_temperature_to_logits(logits, 1e-310)
    with pytest.raises(ValueError, match="INVALID_TEMPERATURE"):
        apply_temperature_to_logits(logits, True)  # type: ignore[arg-type]


def _write_split_fixture(split_dir: Path, n_x: int, n_y: int, n_meta: int, y_dtype: Any = np.int64, bad_label: int | None = None) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    x = np.zeros((n_x, 18), dtype=np.float32)
    y = np.zeros((n_y,), dtype=y_dtype)
    if bad_label is not None and n_y > 0:
        y[0] = bad_label
    np.save(split_dir / "X.npy", x)
    np.save(split_dir / "y.npy", y)
    with (split_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["timestamp", "source_file", "source_line"])
        for i in range(n_meta):
            writer.writerow([float(i) * 0.001, "dos.csv", i])


def test_load_hcrl_split_rejects_metadata_row_mismatch(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    _write_split_fixture(split_dir, n_x=50, n_y=50, n_meta=49)
    with pytest.raises(ValueError, match="SPLIT_ROW_MISMATCH"):
        _load_hcrl_split(split_dir)


def test_load_hcrl_split_rejects_xy_row_mismatch(tmp_path: Path) -> None:
    split_dir = tmp_path / "val"
    _write_split_fixture(split_dir, n_x=20, n_y=19, n_meta=20)
    with pytest.raises(ValueError, match="SPLIT_ROW_MISMATCH"):
        _load_hcrl_split(split_dir)


def test_load_hcrl_split_rejects_invalid_label_dtype_and_range(tmp_path: Path) -> None:
    split_float = tmp_path / "float_y"
    _write_split_fixture(split_float, n_x=10, n_y=10, n_meta=10, y_dtype=np.float32)
    with pytest.raises(ValueError, match="INVALID_SPLIT_Y_DTYPE"):
        _load_hcrl_split(split_float)

    split_oob = tmp_path / "oob_y"
    _write_split_fixture(split_oob, n_x=10, n_y=10, n_meta=10, y_dtype=np.int64, bad_label=5)
    with pytest.raises(ValueError, match="INVALID_LABEL_RANGE"):
        _load_hcrl_split(split_oob)


def test_demo_adapter_loads_real_frozen_cnn1d_and_preserves_fl_weights() -> None:
    pt_path = REPO_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    meta_path = REPO_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.meta.json"
    other_meta_path = REPO_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_b_22_best.meta.json"
    if not pt_path.is_file():
        pytest.skip("W06-A2 checkpoint not present in this checkout")

    # P1-03 regression: mismatched metadata companion must be rejected
    if other_meta_path.is_file():
        with pytest.raises(ValueError, match="META_PATH_MISMATCH"):
            DemoSequenceModelAdapter(pt_path, other_meta_path)

    adapter = DemoSequenceModelAdapter(pt_path, meta_path)
    assert adapter.model_id == "cnn1d_seq"
    assert adapter.model_version == "2.0.0"
    assert adapter.param_count == 25797

    x_raw = np.zeros((4, 16, 23), dtype=np.float32)
    x_raw[:, :, 0] = 300.0
    x_raw[:, :, 1] = 8.0
    x_raw[:, :, 10:18] = 1.0
    probs = adapter.predict_proba(x_raw, already_scaled=False, validate_raw_guard=True)
    assert probs.shape == (4, 5)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # FL weight export/load preserves exact canonical SHA-256 and rejects NaN, shape mismatch, or tampered SHA
    sd = adapter.export_fl_weights()
    orig_sha = adapter.state_dict_sha256
    assert all(t.dtype == torch.float32 for t in sd.values())
    assert adapter.load_fl_weights(sd, expected_sha256=orig_sha) == orig_sha

    bad_sd = {k: v.clone() for k, v in sd.items()}
    first_k = next(iter(bad_sd))
    bad_sd[first_k].view(-1)[0] = float("nan")
    with pytest.raises(ValueError, match="NON_FINITE_WEIGHTS"):
        adapter.load_fl_weights(bad_sd)

    # P1-01 regression: modified early tensor + shape-mismatched last tensor must NOT partially mutate weights
    keys = list(sd.keys())
    shape_bad_sd = {k: v.clone() for k, v in sd.items()}
    shape_bad_sd[keys[0]] = shape_bad_sd[keys[0]] + 1.0
    shape_bad_sd[keys[-1]] = torch.zeros((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="TENSOR_SHAPE_MISMATCH"):
        adapter.load_fl_weights(shape_bad_sd)
    assert adapter.state_dict_sha256 == orig_sha
    after_sd = adapter.export_fl_weights()
    for k in keys:
        assert torch.equal(after_sd[k], sd[k]), f"Partial mutation detected in {k}"

    with pytest.raises(ValueError, match="WEIGHTS_SHA256_MISMATCH"):
        adapter.load_fl_weights(sd, expected_sha256="0" * 64)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (torch.int64, "INVALID_TENSOR_DTYPE"),
        (torch.float64, "INVALID_TENSOR_DTYPE"),
        (torch.float16, "INVALID_TENSOR_DTYPE"),
        (torch.bool, "INVALID_TENSOR_DTYPE"),
        (torch.uint8, "INVALID_TENSOR_DTYPE"),
        ("nan", "NON_FINITE_WEIGHTS"),
        ("inf", "NON_FINITE_WEIGHTS"),
        ("shape", "TENSOR_SHAPE_MISMATCH"),
        ("missing", "STATE_DICT_KEYS_MISMATCH"),
        ("extra", "STATE_DICT_KEYS_MISMATCH"),
        ("hash", "WEIGHTS_SHA256_MISMATCH"),
        ("load", "simulated load failure"),
    ],
)
def test_rejected_weights_preserve_every_byte(fault: Any, code: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pt = REPO_ROOT / "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"
    if not pt.is_file():
        pytest.skip("W06-A2 checkpoint not present in this checkout")
    adapter = DemoSequenceModelAdapter(pt, pt.with_suffix(".meta.json"))
    before = adapter.export_fl_weights()
    digest = adapter.state_dict_sha256
    state = adapter.export_fl_weights()
    first, last = next(iter(state)), next(reversed(state))
    state[first].add_(1)
    if isinstance(fault, torch.dtype):
        state[last] = state[last].to(fault)
    elif fault in ("nan", "inf"):
        state[last].fill_(float(fault))
    elif fault == "shape":
        state[last] = state[last].unsqueeze(0)
    elif fault == "missing":
        del state[last]
    elif fault == "extra":
        state["extra"] = state[last]
    elif fault == "load":
        def fail_load(model: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
            next(model.parameters()).detach().zero_()
            raise RuntimeError("simulated load failure")

        monkeypatch.setattr(type(adapter.model), "load_state_dict", fail_load)

    with pytest.raises(RuntimeError if fault == "load" else ValueError, match=code):
        adapter.load_fl_weights(state, expected_sha256=digest if fault == "hash" else None)
    after = adapter.export_fl_weights()
    assert digest == adapter.state_dict_sha256 == compute_state_dict_sha256(after)
    assert after.keys() == before.keys()
    for key in before:
        assert after[key].numpy().tobytes() == before[key].numpy().tobytes()


def test_w07_a2_exported_artifacts_and_sha256sums() -> None:
    res_dir = REPO_ROOT / "results" / "w07_a2"
    manifest_path = res_dir / "w07_a2_demo_release_manifest.json"
    cal_csv = res_dir / "w07_a2_calibration_sweep.csv"
    stress_csv = res_dir / "w07_a2_input_perturbation_stress.csv"
    sums_path = res_dir / "SHA256SUMS.txt"

    assert manifest_path.is_file()
    assert cal_csv.is_file()
    assert stress_csv.is_file()
    assert sums_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["release_status"] == DEMO_RELEASE_STATUS
    assert manifest["canonical_split_verification"]["disjoint_canonical_ids_verified"] is True
    assert manifest["models"]["cnn1d_23f"]["param_count"] == 25797

    with cal_csv.open("r", encoding="utf-8", newline="") as fh:
        cal_rows = list(csv.DictReader(fh))
    assert len(cal_rows) == 8

    with stress_csv.open("r", encoding="utf-8", newline="") as fh:
        stress_rows = list(csv.DictReader(fh))
    assert len(stress_rows) == 12

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 8
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        target = REPO_ROOT / rel
        assert target.is_file(), f"Missing manifest file: {rel}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
