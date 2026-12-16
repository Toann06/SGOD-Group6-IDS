"""Comprehensive 20-test unit & regression suite for SGOD-P2-W05-A2 (23f vs 22f, 3 seeds)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from models.w05_a2.feature_profiles import (
    CLASS_ORDER_MULTICLASS,
    FEATURE_ORDER_18,
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    apply_scaler,
    build_causal_23_and_22_features,
    fit_train_scaler,
    transform_18f_stream_to_profile,
)
from models.w05_a2.mlp_model import (
    MLPBaseline,
    MLPConfig,
    reorder_state_dict_for_model,
    save_checkpoint,
    verify_checkpoint,
)
from training.w05_a2.train_w05_a2_ablation import (
    compute_class_weights,
    compute_split_manifest_sha256,
    evaluate_model,
    selection_key,
    train_single_run,
    validate_disjoint_splits,
)


def _make_dummy_x18(n: int = 12) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x = np.zeros((n, 18), dtype=np.float32)
    for i in range(n):
        x[i, 0] = float(100 if i % 2 == 0 else 200)
        x[i, 1] = 8.0
        x[i, 2:10] = float(i % 256)
        x[i, 10:18] = 1.0
    ts = np.array([1000.0 + 0.05 * i for i in range(n)], dtype=np.float64)
    files = ["file_a.csv"] * (n // 2) + ["file_b.csv"] * (n - n // 2)
    return x, ts, files


def test_canonical_feature_orders_match_model_interface() -> None:
    assert len(FEATURE_ORDER_18) == 18
    assert len(FEATURE_ORDER_23) == 23
    assert len(FEATURE_ORDER_22) == 22
    assert FEATURE_ORDER_23[0] == "can_id_int"
    assert "can_id_int" not in FEATURE_ORDER_22
    assert FEATURE_ORDER_22 == FEATURE_ORDER_23[1:]


def test_causal_features_have_zero_future_leakage() -> None:
    x18, ts, files = _make_dummy_x18(12)
    x23_full, x22_full = build_causal_23_and_22_features(x18, ts, files)
    x23_prefix, x22_prefix = build_causal_23_and_22_features(x18[:5], ts[:5], files[:5])
    assert x23_full.shape == (12, 23)
    assert x22_full.shape == (12, 22)
    assert np.allclose(x23_full[:5], x23_prefix, atol=1e-7)
    assert np.allclose(x22_full[:5], x22_prefix, atol=1e-7)
    assert np.array_equal(x22_full, x23_full[:, 1:])


def test_causal_features_reset_at_source_file_boundary() -> None:
    x18, ts, files = _make_dummy_x18(12)
    x23, _ = build_causal_23_and_22_features(x18, ts, files)
    assert x23[6, 18] == pytest.approx(0.0)
    assert x23[6, 19] == pytest.approx(0.0)
    assert x23[6, 20] == pytest.approx(1.0)
    assert x23[6, 22] == pytest.approx(0.0)


def test_causal_features_reject_non_monotonic_and_nonfinite_timestamps() -> None:
    x18 = np.zeros((3, 18), dtype=np.float32)
    files = ["a.csv", "a.csv", "a.csv"]
    with pytest.raises(ValueError, match="Non-monotonic"):
        build_causal_23_and_22_features(x18, np.array([0.0, 2.0, 0.5]), files)
    with pytest.raises(ValueError, match="Non-finite"):
        build_causal_23_and_22_features(x18, np.array([0.0, np.nan, 1.0]), files)
    with pytest.raises(ValueError, match="Non-finite"):
        build_causal_23_and_22_features(x18, np.array([0.0, np.inf, 1.0]), files)


def test_causal_features_half_open_1s_boundary_and_gap_reset_match_b2() -> None:
    # Exact 1.0s boundary: timestamps [0.0, 0.5, 1.0] -> at 1.0, window (0.0, 1.0] has count 2 (not 3!)
    x18 = np.zeros((4, 18), dtype=np.float32)
    x18[:, 0] = 100.0
    ts = np.array([0.0, 0.5, 1.0, 2.5], dtype=np.float64)  # gap 1.5s > 1.0s at idx 3 -> segment reset
    files = ["a.csv"] * 4
    x23, _ = build_causal_23_and_22_features(x18, ts, files)
    assert x23[2, 20] == pytest.approx(2.0)  # can_id_freq_1s at exact 1.0s == 2
    assert x23[3, 18] == pytest.approx(0.0)  # id_iat reset after >1s gap
    assert x23[3, 19] == pytest.approx(0.0)  # global_iat reset after >1s gap
    assert x23[3, 20] == pytest.approx(1.0)  # freq reset to 1


def test_transform_18f_stream_to_profile_bridge_for_b2_b3() -> None:
    x18, ts, files = _make_dummy_x18(8)
    x23_raw, x22_raw = build_causal_23_and_22_features(x18, ts, files)
    sc23 = fit_train_scaler(x23_raw, "b2_baseline_a_23")
    sc22 = fit_train_scaler(x22_raw, "b2_baseline_b_22")
    out23 = transform_18f_stream_to_profile(x18, ts, files, "b2_baseline_a_23", sc23.to_dict())
    out22 = transform_18f_stream_to_profile(x18, ts, files, "b2_baseline_b_22", sc22.to_dict())
    assert out23.shape == (8, 23)
    assert out22.shape == (8, 22)
    assert np.allclose(out23, apply_scaler(x23_raw, sc23))
    assert np.allclose(out22, apply_scaler(x22_raw, sc22))


def test_train_only_scaler_handles_constant_column() -> None:
    x_tr = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    stats = fit_train_scaler(x_tr, "test_profile")
    assert stats.std[1] == pytest.approx(1.0)
    scaled = apply_scaler(x_tr, stats)
    assert scaled.dtype == np.float32
    assert np.isfinite(scaled).all()
    assert scaled[:, 0].mean() == pytest.approx(0.0, abs=1e-5)
    assert np.allclose(scaled[:, 1], 0.0)


def test_validate_disjoint_splits_rejects_overlap_and_duplicates() -> None:
    validate_disjoint_splits(["a:1", "a:2"], ["a:3"], ["a:4"])
    with pytest.raises(ValueError, match="DATA_LEAKAGE"):
        validate_disjoint_splits(["a:1", "a:2"], ["a:2"], ["a:4"])
    with pytest.raises(ValueError, match="DATA_LEAKAGE"):
        validate_disjoint_splits(["a:1"], ["a:2"], ["a:1"])
    with pytest.raises(ValueError, match="SPLIT_DUPLICATE_RECORDS"):
        validate_disjoint_splits(["a:1", "a:1"], ["a:2"], ["a:3"])


def test_compute_split_manifest_sha256_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="SPLIT_MANIFEST_INCOMPLETE"):
        compute_split_manifest_sha256(tmp_path, require_all=True)


def test_selection_key_prefers_max_macro_f1_then_min_val_loss() -> None:
    a = {"macro_f1": 0.95, "loss": 0.20}
    b = {"macro_f1": 0.96, "loss": 0.30}
    c = {"macro_f1": 0.96, "loss": 0.15}
    assert selection_key(b) > selection_key(a)
    assert selection_key(c) > selection_key(b)


def test_evaluate_model_weighted_loss_is_batch_size_invariant() -> None:
    cfg = MLPConfig(
        in_features=22,
        num_classes=5,
        feature_profile="b2_baseline_b_22",
        feature_order=FEATURE_ORDER_22,
        class_order=CLASS_ORDER_MULTICLASS,
    )
    torch.manual_seed(0)
    model = MLPBaseline(cfg)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((31, 22)).astype(np.float32)
    y = rng.integers(0, 5, size=31, dtype=np.int64)
    cw = compute_class_weights(y, num_classes=5)
    m_small, _, _ = evaluate_model(model, x, y, cw, batch_size=7)
    m_large, _, _ = evaluate_model(model, x, y, cw, batch_size=31)
    assert m_small["loss"] == pytest.approx(m_large["loss"], abs=1e-6)


def test_mlp_23f_and_22f_forward_and_flower_ndarrays() -> None:
    for profile, order in (("b2_baseline_a_23", FEATURE_ORDER_23), ("b2_baseline_b_22", FEATURE_ORDER_22)):
        cfg = MLPConfig(
            in_features=len(order),
            num_classes=5,
            feature_profile=profile,
            feature_order=order,
            class_order=CLASS_ORDER_MULTICLASS,
        )
        m1 = MLPBaseline(cfg)
        m2 = MLPBaseline(cfg)
        m2.set_ndarrays(m1.get_ndarrays())
        x = torch.randn(4, len(order), dtype=torch.float32)
        m1.eval()
        m2.eval()
        with torch.no_grad():
            assert torch.allclose(m1(x), m2(x), atol=1e-6)


def test_reorder_state_dict_for_model_restores_registration_order() -> None:
    cfg = MLPConfig(
        in_features=23,
        num_classes=5,
        feature_profile="b2_baseline_a_23",
        feature_order=FEATURE_ORDER_23,
        class_order=CLASS_ORDER_MULTICLASS,
    )
    model = MLPBaseline(cfg)
    reg_keys = list(model.state_dict().keys())
    sorted_sd = {k: model.state_dict()[k] for k in sorted(reg_keys)}
    assert list(sorted_sd.keys()) != reg_keys  # backbone.0 vs backbone.1 / classifier
    restored = reorder_state_dict_for_model(sorted_sd, reg_keys)
    assert list(restored.keys()) == reg_keys


def test_checkpoint_save_verify_and_tamper_detection(tmp_path: Path) -> None:
    cfg = MLPConfig(
        in_features=23,
        num_classes=5,
        feature_profile="b2_baseline_a_23",
        feature_order=FEATURE_ORDER_23,
        class_order=CLASS_ORDER_MULTICLASS,
    )
    model = MLPBaseline(cfg)
    pt = tmp_path / "mlp_23f.pt"
    valid_scaler_23 = {
        "policy": "train_only_standard_scaler",
        "feature_profile": "b2_baseline_a_23",
        "mean": [0.0] * 23,
        "std": [1.0] * 23,
    }
    save_checkpoint(
        model,
        pt,
        training_origin="SYNTHETIC",
        seed=42,
        checkpoint_frozen=True,
        val_metrics={"macro_f1": 0.9, "loss": 0.1},
        split_manifest_sha256="abc123",
        scaler_stats=valid_scaler_23,
    )
    loaded, meta = verify_checkpoint(pt, require_frozen=True, verify_sha256=True)
    assert meta["n_features"] == 23
    assert meta["checkpoint_frozen"] is True
    assert list(loaded.state_dict().keys()) == meta["state_dict_keys"]

    raw = bytearray(pt.read_bytes())
    raw[-1] ^= 0xFF
    pt.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CHECKPOINT_SHA256_MISMATCH"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)


def test_verify_checkpoint_rejects_string_frozen_bad_scaler_and_meta_contradiction(tmp_path: Path) -> None:
    cfg = MLPConfig(
        in_features=22,
        num_classes=5,
        feature_profile="b2_baseline_b_22",
        feature_order=FEATURE_ORDER_22,
        class_order=CLASS_ORDER_MULTICLASS,
    )
    pt = tmp_path / "mlp_22f.pt"
    valid_scaler_22 = {
        "policy": "train_only_standard_scaler",
        "feature_profile": "b2_baseline_b_22",
        "mean": [0.0] * 22,
        "std": [1.0] * 22,
    }
    _, meta_p, _ = save_checkpoint(
        MLPBaseline(cfg),
        pt,
        training_origin="SYNTHETIC",
        seed=42,
        checkpoint_frozen=True,
        val_metrics={"macro_f1": 0.8, "loss": 0.2},
        split_manifest_sha256="abc123",
        scaler_stats=valid_scaler_22,
    )
    base_meta = json.loads(meta_p.read_text(encoding="utf-8"))

    # 1. String "false" for checkpoint_frozen -> TypeError
    m1 = dict(base_meta)
    m1["checkpoint_frozen"] = "false"
    meta_p.write_text(json.dumps(m1), encoding="utf-8")
    with pytest.raises(TypeError, match="strict bool"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)

    # 2. 1-element scaler_stats -> ValueError
    m2 = dict(base_meta)
    m2["scaler_stats"] = {"mean": [0.0], "std": [1.0]}
    meta_p.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="SCALER_STATS_INVALID"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)

    # 3. Contradictory top-level feature_order -> ValueError
    m3 = dict(base_meta)
    m3["feature_order"] = list(reversed(FEATURE_ORDER_22))
    meta_p.write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(ValueError, match="METADATA_MISMATCH"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)

    # 4. Missing scaler_stats (None) for train_only_standard_scaler -> ValueError
    m4 = dict(base_meta)
    m4["scaler_stats"] = None
    meta_p.write_text(json.dumps(m4), encoding="utf-8")
    with pytest.raises(ValueError, match="SCALER_STATS_INVALID"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)

    # 5. Mismatched scaler_stats.feature_profile -> ValueError
    m5 = dict(base_meta)
    m5["scaler_stats"] = dict(valid_scaler_22, feature_profile="b2_baseline_a_23")
    meta_p.write_text(json.dumps(m5), encoding="utf-8")
    with pytest.raises(ValueError, match="SCALER_STATS_INVALID"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)

    # 6. Contradictory top-level scaler_policy -> ValueError
    m6 = dict(base_meta)
    m6["scaler_policy"] = "PENDING_MENTOR"
    meta_p.write_text(json.dumps(m6), encoding="utf-8")
    with pytest.raises(ValueError, match="METADATA_MISMATCH"):
        verify_checkpoint(pt, require_frozen=True, verify_sha256=True)


def test_train_single_run_deterministic_across_repeats() -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.standard_normal((64, 22)).astype(np.float32)
    y_tr = rng.integers(0, 5, size=64, dtype=np.int64)
    x_va = rng.standard_normal((20, 22)).astype(np.float32)
    y_va = rng.integers(0, 5, size=20, dtype=np.int64)
    x_te = rng.standard_normal((20, 22)).astype(np.float32)
    y_te = rng.integers(0, 5, size=20, dtype=np.int64)
    cfg = MLPConfig(
        in_features=22,
        num_classes=5,
        feature_profile="b2_baseline_b_22",
        feature_order=FEATURE_ORDER_22,
        class_order=CLASS_ORDER_MULTICLASS,
    )
    r1 = train_single_run(cfg, x_tr, y_tr, x_va, y_va, x_te, y_te, seed=42, epochs=2, batch_size=32)
    r2 = train_single_run(cfg, x_tr, y_tr, x_va, y_va, x_te, y_te, seed=42, epochs=2, batch_size=32)
    assert r1.test_y_prob is not None and r2.test_y_prob is not None
    assert r1.test_y_pred is not None and r2.test_y_pred is not None
    assert np.allclose(r1.test_y_prob, r2.test_y_prob, atol=1e-6)
    assert np.array_equal(r1.test_y_pred, r2.test_y_pred)
    assert len(r1.val_history) == 2
