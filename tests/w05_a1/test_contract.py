"""SGOD-P2-W05-A1: Cross-team model interface & integration contract tests (v1.0).

Verifies:
- Frozen W05-A2 checkpoints (23f & 22f): feature_order, scaler_policy, scaler_stats,
  architecture_config, finite float32 logits (B, 5), and B3 LocalSoftmaxClient mismatch.
- W05-A2 prediction alignment across all 6 .npz runs (15,002 unique sample_ids).
- Legacy W04-A2 18f checkpoint compatibility.
- C2 FLServer global package initialization from both W05-A2 checkpoints.
- Cross-team bridges provided by W05-A2: C3->C2 key-order restoration and B2 18f->23f/22f stream transform.
"""

from __future__ import annotations

import importlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _import_w05_a2() -> tuple[Any, Any]:
    mlp_mod = pytest.importorskip(
        "models.w05_a2.mlp_model",
        reason="Requires PR #35 (P2-W5-A2) merged or checked out in repository.",
    )
    feat_mod = pytest.importorskip(
        "models.w05_a2.feature_profiles",
        reason="Requires PR #35 (P2-W5-A2) merged or checked out in repository.",
    )
    return mlp_mod, feat_mod


@pytest.mark.parametrize(("dim", "tag"), [(23, "a_23"), (22, "b_22")])
def test_w05_checkpoint_and_b3_incompatibility(dim: int, tag: str) -> None:
    mlp_mod, feat_mod = _import_w05_a2()
    b3_mod = pytest.importorskip("src.w04_b3.local_client")

    expected_order = list(feat_mod.FEATURE_ORDER_23 if dim == 23 else feat_mod.FEATURE_ORDER_22)
    ckpt_path = ROOT / "checkpoints" / "w05_a2" / f"mlp_b2_baseline_{tag}_best.pt"
    assert ckpt_path.is_file(), f"Missing W05-A2 checkpoint: {ckpt_path}"

    model, meta = mlp_mod.verify_checkpoint(ckpt_path, require_frozen=True)
    assert meta["checkpoint_frozen"] is True
    assert meta["feature_order"] == expected_order
    assert meta["scaler_policy"] == "train_only_standard_scaler"
    assert meta["architecture_config"]["in_features"] == dim
    assert meta["class_order"] == ["normal", "dos", "fuzzy", "gear", "rpm"]

    stats = meta["scaler_stats"]
    assert stats["policy"] == "train_only_standard_scaler"
    assert stats["feature_profile"] == meta["feature_profile"]
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    assert mean.shape == (dim,) and std.shape == (dim,)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert (std > 0.0).all()

    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros((2, dim), dtype=torch.float32))
    assert logits.shape == (2, 5)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    # Documented W05 blocker: B3 W04 linear prototype only accepts [W, b], not 10-tensor MLP.
    client = b3_mod.LocalSoftmaxClient(
        np.zeros((2, 18), dtype=np.float32),
        np.zeros(2, dtype=np.int64),
        b3_mod.ClientSpec("w05_a1_review"),
    )
    with pytest.raises(ValueError):
        client.set_parameters([v.detach().cpu().numpy() for v in model.state_dict().values()])


def test_w05_prediction_alignment() -> None:
    _import_w05_a2()
    paths = sorted((ROOT / "results" / "w05_a2").glob("predictions_*.npz"))
    assert len(paths) == 6

    with np.load(paths[0], allow_pickle=False) as ref:
        ref_ids = ref["sample_ids"]
        ref_labels = ref["y_true"]

    assert len(ref_ids) == 15002
    assert len(np.unique(ref_ids)) == len(ref_ids)

    for path in paths:
        with np.load(path, allow_pickle=False) as arr:
            y_prob = arr["y_prob"]
            assert y_prob.shape == (15002, 5)
            assert np.array_equal(arr["sample_ids"], ref_ids)
            assert np.array_equal(arr["y_true"], ref_labels)
            assert np.isfinite(y_prob).all()
            assert (y_prob >= 0.0).all() and (y_prob <= 1.0).all()
            assert np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-5)
            assert np.array_equal(y_prob.argmax(axis=1), arr["y_pred"])


def test_legacy_w04_checkpoint() -> None:
    legacy_mod = pytest.importorskip("models.w04_a2.mlp_baseline")
    ckpt_path = ROOT / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt"
    assert ckpt_path.is_file(), f"Missing legacy W04-A2 checkpoint: {ckpt_path}"

    model, meta = legacy_mod.verify_checkpoint(ckpt_path, require_frozen=True)
    assert meta["scaler_policy"] == "PENDING_MENTOR"
    assert meta.get("scaler_stats") is None
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros((2, 18), dtype=torch.float32))
    assert logits.shape == (2, 5)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("tag", ["a_23", "b_22"])
def test_c2_fl_server_loads_w05_checkpoint(tag: str) -> None:
    _import_w05_a2()
    c2_server = pytest.importorskip("src.fl.server")
    ckpt_path = ROOT / "checkpoints" / "w05_a2" / f"mlp_b2_baseline_{tag}_best.pt"
    server = c2_server.FLServer(task_id="w05_a1_review", checkpoint_path=ckpt_path)
    package = server.create_global_package()
    assert package.model_signature == server.model_signature


def test_c3_to_c2_key_order_bridge() -> None:
    mlp_mod, _ = _import_w05_a2()
    ckpt_path = ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    model, meta = mlp_mod.verify_checkpoint(ckpt_path, require_frozen=True)

    original_sd = model.state_dict()
    expected_keys = list(meta["state_dict_keys"])
    assert list(original_sd.keys()) == expected_keys

    # Use real C3 serializer if PR #32 is present; otherwise simulate C3 sorted-key order.
    try:
        c3_ser = importlib.import_module("src.federated.serialization")
        payload = c3_ser.serialize_weights(original_sd)
        decoded_sd = c3_ser.deserialize_weights(payload)
    except ImportError:
        decoded_sd = OrderedDict((k, original_sd[k]) for k in sorted(original_sd.keys()))

    restored_sd = mlp_mod.reorder_state_dict_for_model(decoded_sd, expected_keys)
    assert list(restored_sd.keys()) == expected_keys
    for key in expected_keys:
        assert torch.equal(restored_sd[key], original_sd[key])


def test_b2_18f_to_w05_profile_bridge() -> None:
    mlp_mod, feat_mod = _import_w05_a2()
    x_18 = np.zeros((4, 18), dtype=np.float32)
    x_18[:, 0] = np.array([256.0, 256.0, 512.0, 256.0], dtype=np.float32)
    x_18[:, 1] = 8.0
    x_18[:, 10:18] = 1.0
    timestamps = np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float64)
    source_files = ["dos.csv", "dos.csv", "dos.csv", "dos.csv"]

    for dim, tag, profile in (
        (23, "a_23", "b2_baseline_a_23"),
        (22, "b_22", "b2_baseline_b_22"),
    ):
        ckpt_path = ROOT / "checkpoints" / "w05_a2" / f"mlp_b2_baseline_{tag}_best.pt"
        model, meta = mlp_mod.verify_checkpoint(ckpt_path, require_frozen=True)
        x_profile = feat_mod.transform_18f_stream_to_profile(
            x_18,
            timestamps,
            source_files,
            profile,
            scaler_stats=meta["scaler_stats"],
        )
        assert x_profile.shape == (4, dim)
        assert x_profile.dtype == np.float32
        assert np.isfinite(x_profile).all()

        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(x_profile))
        assert logits.shape == (4, 5)
        assert torch.isfinite(logits).all()
