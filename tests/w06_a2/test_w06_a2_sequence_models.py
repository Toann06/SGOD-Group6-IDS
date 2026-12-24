"""Comprehensive unit, anti-leakage, checkpoint, and FL-compatibility tests for SGOD-P2-W06-A2."""

from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from models.w06_a2.sequence_features import (
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    SCALER_POLICY_W06,
    CausalSequenceDataset,
    apply_sequence_scaler,
    apply_temporal_log1p_clip,
    build_causal_23_and_22_with_segments,
    fit_sequence_scaler,
    materialize_causal_sequences,
)
from models.w06_a2.sequence_models import (
    CANConv1DNet,
    CANLSTMNet,
    SequenceModelConfig,
    build_sequence_model,
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    save_checkpoint,
    verify_checkpoint,
)
from training.w06_a2.train_w06_a2_models import (
    compute_metrics_from_logits,
    fit_temperature_on_val,
    train_and_select_val,
    validate_disjoint_splits,
)


def _make_synthetic_18f(n: int = 40, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    rng = np.random.default_rng(seed)
    x_18 = np.zeros((n, 18), dtype=np.float32)
    x_18[:, 0] = rng.integers(0, 100, size=n).astype(np.float32)
    x_18[:, 1] = 8.0
    x_18[:, 2:10] = rng.integers(0, 256, size=(n, 8)).astype(np.float32)
    x_18[:, 10:18] = 1.0
    y = rng.integers(0, 5, size=n).astype(np.int64)
    ts = np.cumsum(rng.uniform(0.001, 0.02, size=n))
    sf = ["DoS_dataset.csv"] * n
    sl = list(range(1, n + 1))
    return x_18, y, ts, sf, sl


def test_source_line_gap_and_time_gap_reset_segments() -> None:
    x_18, _, ts, sf, sl = _make_synthetic_18f(12)
    # Introduce source_line gap at idx=4 (4 -> 10), timestamp gap > 1.0s at idx=8, file change at idx=10
    sl[4:] = [v + 5 for v in sl[4:]]
    ts[8:] = ts[8:] + 2.5
    sf[10:] = ["Fuzzy_dataset.csv"] * 2

    x_23, x_22, seg = build_causal_23_and_22_with_segments(x_18, ts, sf, sl, apply_log1p=False)
    assert x_23.shape == (12, 23)
    assert x_22.shape == (12, 22)
    assert seg.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3]
    # First row of every segment must have 0.0 IATs (strictly causal reset)
    for boundary in (0, 4, 8, 10):
        assert x_23[boundary, 18] == 0.0
        assert x_23[boundary, 19] == 0.0


def test_non_monotonic_timestamp_rejected() -> None:
    x_18, _, ts, sf, sl = _make_synthetic_18f(6)
    ts[3] = ts[2] - 0.1
    with pytest.raises(ValueError, match="Non-monotonic timestamp"):
        build_causal_23_and_22_with_segments(x_18, ts, sf, sl)


def test_log1p_clip_bounds_extreme_iat_burst() -> None:
    raw = np.zeros((4, 23), dtype=np.float32)
    raw[:, -5] = [0.0, 0.01, 1.0, 50.0]  # 50s extreme burst clipped at 1.0
    raw[:, -3] = [1.0, 100.0, 5000.0, 99999.0]  # freq clipped at 5000.0
    out = apply_temporal_log1p_clip(raw, iat_clip_max=1.0, freq_clip_max=5000.0)
    assert np.isfinite(out).all()
    assert np.isclose(out[2, -5], out[3, -5])
    assert np.isclose(out[2, -3], out[3, -3])


def test_causal_sequence_dataset_never_crosses_segments_or_future() -> None:
    x = np.arange(10 * 4, dtype=np.float32).reshape(10, 4) + 1.0
    y = np.arange(10, dtype=np.int64) % 5
    seg = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    ds = CausalSequenceDataset(x, y, seg, sequence_length=4)
    assert len(ds) == 10

    # At segment boundary idx=5, only frame 5 is visible; positions 0..2 must be 0-padded
    win5, y5 = ds[5]
    assert tuple(win5.shape) == (4, 4)
    assert int(y5.item()) == int(y[5])
    assert torch.all(win5[:3] == 0.0)
    assert torch.equal(win5[3], torch.from_numpy(x[5]))

    # At idx=7 (within seg 1: 5, 6, 7), position 0 is 0-padded, 1..3 are frames 5, 6, 7
    win7, _ = ds[7]
    assert torch.all(win7[0] == 0.0)
    assert torch.equal(win7[1:], torch.from_numpy(x[5:8]))

    # Vectorized materialize_causal_sequences must be bit-identical to CausalSequenceDataset
    mat = materialize_causal_sequences(x, seg, sequence_length=4)
    assert mat.shape == (10, 4, 4)
    for i in range(10):
        w_i, _ = ds[i]
        assert np.array_equal(mat[i], w_i.numpy())


@pytest.mark.parametrize("model_id", ["cnn1d_seq", "lstm_seq"])
@pytest.mark.parametrize("profile,f_order", [("b2_baseline_a_23", FEATURE_ORDER_23), ("b2_baseline_b_22", FEATURE_ORDER_22)])
def test_sequence_models_forward_fedavg_safe_and_c3_reorder(
    model_id: str,
    profile: str,
    f_order: tuple[str, ...],
) -> None:
    cfg = SequenceModelConfig(
        in_features=len(f_order),
        num_classes=5,
        sequence_length=16,
        hidden_dim=32,
        num_layers=2 if model_id == "cnn1d_seq" else 1,
        model_id=model_id,
        model_version="2.0.0",
        feature_profile=profile,
        feature_order=f_order,
    )
    model = build_sequence_model(cfg)
    assert isinstance(model, CANConv1DNet if model_id == "cnn1d_seq" else CANLSTMNet)

    # All state_dict tensors must be pure float32 (zero int64 BatchNorm buffers -> 100% FedAvg/C2/C3 safe)
    sd = model.export_canonical_state_dict()
    assert len(sd) > 0
    for k, t in sd.items():
        assert t.dtype == torch.float32, f"Non-float32 tensor {k}: {t.dtype}"
    cpu_state = model.export_cpu_state_dict()
    restored_model = build_sequence_model(cfg)
    restored_model.load_cpu_state_dict(cpu_state)
    assert compute_state_dict_sha256(restored_model.export_cpu_state_dict()) == compute_state_dict_sha256(sd)

    x = torch.randn(4, 16, len(f_order), dtype=torch.float32)
    logits = model(x)
    assert tuple(logits.shape) == (4, 5)
    assert torch.isfinite(logits).all()

    # Reject wrong shape & NaN
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.randn(4, 8, len(f_order)))
    bad = x.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(bad)

    # Round-trip get_ndarrays / set_ndarrays
    arrs = model.get_ndarrays()
    model.set_ndarrays(arrs)
    assert compute_state_dict_sha256(model.export_canonical_state_dict()) == compute_state_dict_sha256(sd)

    # Simulate C3 sorted key deserialization -> reorder_state_dict_for_model preserves exact key order & hash
    sorted_sd = OrderedDict((k, sd[k].clone()) for k in sorted(sd.keys()))
    restored = reorder_state_dict_for_model(sorted_sd, list(sd.keys()))
    assert list(restored.keys()) == list(sd.keys())
    assert compute_state_dict_sha256(restored) == compute_state_dict_sha256(sd)


@pytest.mark.parametrize("model_id", ["cnn1d_seq", "lstm_seq"])
def test_checkpoint_save_and_hardened_verify_guards(tmp_path: Path, model_id: str) -> None:
    cfg = SequenceModelConfig(
        in_features=23,
        num_classes=5,
        sequence_length=16,
        hidden_dim=32,
        num_layers=2 if model_id == "cnn1d_seq" else 1,
        model_id=model_id,
        model_version="2.0.0",
        feature_profile="b2_baseline_a_23",
        feature_order=FEATURE_ORDER_23,
    )
    model = build_sequence_model(cfg)
    scaler_dict = {
        "policy": SCALER_POLICY_W06,
        "feature_profile": "b2_baseline_a_23",
        "temporal_transform": "log1p_clip",
        "iat_clip_max": 1.0,
        "freq_clip_max": 5000.0,
        "mean": [0.0] * 23,
        "std": [1.0] * 23,
    }
    pt_path = tmp_path / f"{model_id}_test.pt"
    _, meta_path, _ = save_checkpoint(
        model,
        pt_path,
        training_origin="SYNTHETIC",
        seed=42,
        checkpoint_frozen=True,
        val_metrics={"macro_f1": 0.9, "loss": 0.1},
        split_manifest_sha256="0" * 64,
        scaler_stats=scaler_dict,
        calibration_temperature=1.25,
    )
    loaded, meta = verify_checkpoint(pt_path, require_frozen=True, verify_sha256=True)
    assert loaded.compute_model_signature() == meta["model_signature"]
    assert meta["model_version"] == "2.0.0"

    # 1. Reject missing scaler_stats
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["scaler_stats"] = None
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="SCALER_STATS_INVALID"):
        verify_checkpoint(pt_path, require_frozen=True)

    # 2. Reject wrong scaler_stats.feature_profile
    bad_meta["scaler_stats"] = dict(scaler_dict, feature_profile="b2_baseline_b_22")
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="SCALER_STATS_INVALID"):
        verify_checkpoint(pt_path, require_frozen=True)

    # 3. Reject wrong scaler_policy
    bad_meta["scaler_stats"] = scaler_dict
    bad_meta["scaler_policy"] = "wrong_policy"
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="METADATA_MISMATCH"):
        verify_checkpoint(pt_path, require_frozen=True)

    # 4. Reject unfrozen when require_frozen=True
    bad_meta["scaler_policy"] = SCALER_POLICY_W06
    bad_meta["checkpoint_frozen"] = False
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKPOINT_NOT_FROZEN"):
        verify_checkpoint(pt_path, require_frozen=True)

    # 5. Reject tampered .pt weights
    bad_meta["checkpoint_frozen"] = True
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    pt_path.write_bytes(pt_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        verify_checkpoint(pt_path, require_frozen=True, verify_sha256=True)


def test_disjoint_split_leakage_guard() -> None:
    validate_disjoint_splits(["a:1", "a:2"], ["a:3"], ["a:4"])
    with pytest.raises(ValueError, match="DATA_LEAKAGE"):
        validate_disjoint_splits(["a:1", "a:2"], ["a:2"], ["a:4"])


@pytest.mark.parametrize("model_id", ["cnn1d_seq", "lstm_seq"])
def test_mini_training_and_temperature_calibration(model_id: str) -> None:
    x_18, y, ts, sf, sl = _make_synthetic_18f(60, seed=11)
    x_23, _, seg = build_causal_23_and_22_with_segments(x_18, ts, sf, sl)
    scaler = fit_sequence_scaler(x_23[:40], "b2_baseline_a_23")
    x_tr = apply_sequence_scaler(x_23[:40], scaler)
    x_va = apply_sequence_scaler(x_23[40:], scaler)
    ds_tr = TensorDataset(
        torch.from_numpy(materialize_causal_sequences(x_tr, seg[:40], sequence_length=8)),
        torch.from_numpy(y[:40]),
    )
    ds_va = TensorDataset(
        torch.from_numpy(materialize_causal_sequences(x_va, seg[40:], sequence_length=8)),
        torch.from_numpy(y[40:]),
    )

    cfg = SequenceModelConfig(
        in_features=23,
        num_classes=5,
        sequence_length=8,
        hidden_dim=16,
        num_layers=1,
        model_id=model_id,
        feature_profile="b2_baseline_a_23",
        feature_order=FEATURE_ORDER_23,
    )
    out, cw = train_and_select_val(cfg, ds_tr, ds_va, y[:40], seed=42, epochs=2, batch_size=16)
    assert out.temperature > 0.0
    assert len(out.val_history) == 2

    logits = torch.randn(20, 5)
    y_t = torch.from_numpy(y[40:])
    t_opt = fit_temperature_on_val(logits, y_t)
    assert t_opt > 0.0
    metrics, y_pred, y_prob = compute_metrics_from_logits(logits, y_t, cw, cfg.class_order, temperature=t_opt)
    assert y_pred.shape == (20,)
    assert y_prob.shape == (20, 5)
    assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-5)
    assert "ece_10" in metrics and "high_conf_errors_ge_090" in metrics


def test_frozen_w06_artifacts_when_present() -> None:
    ckpt_dir = _PKG_ROOT / "checkpoints" / "w06_a2"
    res_dir = _PKG_ROOT / "results" / "w06_a2"
    expected_ckpts = [
        ckpt_dir / "cnn1d_b2_baseline_a_23_best.pt",
        ckpt_dir / "cnn1d_b2_baseline_b_22_best.pt",
        ckpt_dir / "lstm_b2_baseline_a_23_best.pt",
        ckpt_dir / "lstm_b2_baseline_b_22_best.pt",
    ]
    if not all(p.is_file() for p in expected_ckpts):
        pytest.skip("Real W06-A2 checkpoints not generated yet.")

    signatures: set[str] = set()
    for pt_path in expected_ckpts:
        model, meta = verify_checkpoint(pt_path, require_frozen=True, verify_sha256=True)
        assert meta["model_version"] == "2.0.0"
        assert meta["training_origin"] == "REAL"
        assert meta["input_mode"] == "sequence_3d"
        signatures.add(model.compute_model_signature())
    assert len(signatures) == 4

    # All 12 .npz files must share identical sample_ids and y_true (15,002 rows)
    ref_ids: np.ndarray | None = None
    ref_y: np.ndarray | None = None
    for m_tag in ("cnn1d", "lstm"):
        for f_tag in ("23f", "22f"):
            for seed in (42, 43, 44):
                npz_path = res_dir / f"predictions_{m_tag}_{f_tag}_seed{seed}.npz"
                assert npz_path.is_file(), f"Missing {npz_path}"
                data = np.load(npz_path)
                assert data["y_prob"].shape == (15002, 5)
                assert data["y_pred"].shape == (15002,)
                assert np.isfinite(data["y_prob"]).all()
                if ref_ids is None:
                    ref_ids = data["sample_ids"]
                    ref_y = data["y_true"]
                else:
                    assert ref_y is not None
                    assert np.array_equal(data["sample_ids"], ref_ids)
                    assert np.array_equal(data["y_true"], ref_y)
