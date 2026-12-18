"""W5-C1: Automated tests for FL input data contracts and Server dtype/shape validation.

Covers:
1. DataLoader -> FL Client input contract (both W4-C1 CANFrameDataset and W5-B2 LocalClientDataset).
2. DataLoader -> A2 MLPBaseline forward/local-step -> FLServer G4 update contract.
3. Model weights contract (count, key order, shape, dtype, contiguity, finiteness, hash)
   across W04-A2 (18f) and W05-A2 (23f, 22f) checkpoints.
4. Detection of NaN / +Inf / -Inf, wrong shapes, wrong dtypes, missing/extra/reordered parameters,
   non-contiguous tensors, non-tensor values, and B3/A2 structural incompatibility.
5. Mandatory metadata validation (num_samples, round_id, task_id, model_id, model_version,
   model_signature, client_id, update_id, nonce, weights_sha256, duplicate client updates).
6. Server rejection isolation and FedAvg preservation when invalid updates are mixed or all invalid.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from models.w04_a2 import compute_state_dict_sha256
from models.w05_a2.mlp_model import reorder_state_dict_for_model
from src.dataloader import create_dataloader
from src.federated.client_materializer import materialize_b1_scenario
from src.federated.local_dataloader import create_client_dataloader
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.transport import decode_client_update, encode_client_update
from src.w04_b3.local_client import ClientSpec, LocalSoftmaxClient, validate_xy
from src.w3_c1 import SOURCES, run_pipeline
from tests.federated.test_client_materializer_and_alignment import _make_synthetic_workspace

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS: dict[str, tuple[Path, int, int]] = {
    "hcrl_frame_18": (
        ROOT / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt",
        18,
        5,
    ),
    "b2_baseline_a_23": (
        ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt",
        23,
        5,
    ),
    "b2_baseline_b_22": (
        ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_b_22_best.pt",
        22,
        5,
    ),
}

EXPECTED_MLP_KEYS = [
    "backbone.0.weight",
    "backbone.0.bias",
    "backbone.1.weight",
    "backbone.1.bias",
    "backbone.4.weight",
    "backbone.4.bias",
    "backbone.5.weight",
    "backbone.5.bias",
    "classifier.weight",
    "classifier.bias",
]


def _expected_mlp_shapes(n_features: int, num_classes: int = 5) -> dict[str, tuple[int, ...]]:
    return {
        "backbone.0.weight": (128, n_features),
        "backbone.0.bias": (128,),
        "backbone.1.weight": (128,),
        "backbone.1.bias": (128,),
        "backbone.4.weight": (64, 128),
        "backbone.4.bias": (64,),
        "backbone.5.weight": (64,),
        "backbone.5.bias": (64,),
        "classifier.weight": (num_classes, 64),
        "classifier.bias": (num_classes,),
    }


def _make_valid_update(
    server: FLServer,
    client_id: str = "client-01",
    *,
    offset: float = 0.01,
    num_samples: int = 16,
    state_override: Any = None,
    recompute_hash: bool = True,
    **field_overrides: Any,
) -> ClientUpdatePackage:
    if state_override is None:
        state: Any = OrderedDict(
            (key, (tensor.clone() + offset).to(dtype=torch.float32).contiguous())
            for key, tensor in server.global_state.items()
        )
    else:
        state = state_override

    if recompute_hash and isinstance(state, dict | OrderedDict):
        try:
            weights_hash = compute_state_dict_sha256(state)
        except Exception:
            weights_hash = "0" * 64
    else:
        weights_hash = server.global_model_hash

    payload: dict[str, Any] = {
        "task_id": server.task_id,
        "round_id": server.round_id,
        "client_id": client_id,
        "update_id": f"{server.task_id}_r{server.round_id}_{client_id}_n1",
        "model_id": server.model.model_id,
        "model_version": server.model.model_version,
        "model_signature": server.model_signature,
        "updated_state_dict": state,
        "num_samples": num_samples,
        "weights_sha256": weights_hash,
        "nonce": f"nonce-{client_id}-r{server.round_id}",
        "local_metrics": {"train_loss": 0.25, "train_duration_ms": 12.5},
    }
    payload.update(field_overrides)
    return ClientUpdatePackage(**payload)


@pytest.fixture(scope="module")
def w3_c1_multiclass_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a small synthetic W3-C1 multiclass artifact in a temp directory."""
    root = tmp_path_factory.mktemp("w5_c1_dataloader")
    raw = root / "raw"
    raw.mkdir()
    for source_index, name in enumerate(SOURCES):
        lines = []
        for i in range(60):
            can_id, dlc = source_index * 100 + i, i % 9
            payload = [f"{(i + j) % 256:02x}" for j in range(dlc)]
            flag = "T" if i % 3 == 0 else "R"
            if name.endswith(".csv"):
                lines.append(",".join([f"{i / 100:.2f}", f"{can_id:04x}", str(dlc), *payload, flag]))
            else:
                lines.append(
                    f"Timestamp: {i / 100:.2f} ID: {can_id:04x} 000 DLC: {dlc} " + " ".join(payload)
                )
        (raw / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_dir = root / "run"
    run_pipeline(raw, run_dir, batch_size=16, label_mode="multiclass", strict=True)
    return run_dir


@pytest.fixture(scope="module")
def b2_materialized_client_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a small synthetic W5-B2 materialized client shard in a temp directory."""
    root = tmp_path_factory.mktemp("w5_c1_b2_client")
    raw_dir, sdir, index_path = _make_synthetic_workspace(root)
    out_dir = root / "materialized"
    res = materialize_b1_scenario(
        raw_dir,
        sdir,
        index_path,
        out_dir,
        expected_dataset_hash="a" * 64,
    )
    assert res["status"] == "PASS"
    return out_dir / "client-00"


@pytest.fixture
def server_18f() -> FLServer:
    ckpt_path, _, _ = CHECKPOINTS["hcrl_frame_18"]
    return FLServer(
        task_id="sgod-w5-c1-18f",
        checkpoint_path=ckpt_path,
        min_fit_clients=2,
        local_epochs=1,
        batch_size=16,
        learning_rate=1e-3,
    )


# ---------------------------------------------------------------------------
# 1. DataLoader -> FL Client input dtype/shape contract
# ---------------------------------------------------------------------------


def test_c1_dataloader_satisfies_b3_client_and_a2_mlp_input_contract(
    w3_c1_multiclass_run: Path,
    server_18f: FLServer,
) -> None:
    loader = create_dataloader(w3_c1_multiclass_run, "train", batch_size=16, shuffle=False)
    assert loader.dataset.num_classes == 5

    x_batches: list[torch.Tensor] = []
    y_batches: list[torch.Tensor] = []
    for x_batch, y_batch in loader:
        assert x_batch.ndim == 2
        assert x_batch.shape == (len(y_batch), 18)
        assert x_batch.dtype == torch.float32
        assert torch.isfinite(x_batch).all()
        assert y_batch.ndim == 1
        assert y_batch.dtype == torch.int64
        assert torch.all((0 <= y_batch) & (y_batch < 5))
        x_batches.append(x_batch)
        y_batches.append(y_batch)

    x_all = torch.cat(x_batches, dim=0)
    y_all = torch.cat(y_batches, dim=0)

    # Verify compatibility with B3 LocalSoftmaxClient (expects float32 (N, 18) & int64 (N,))
    spec = ClientSpec(client_id="client-c1", n_features=18, num_classes=5)
    b3_client = LocalSoftmaxClient(x_all.numpy(), y_all.numpy(), spec, learning_rate=1e-4)
    weights, num_samples, metrics = b3_client.fit(config={"local_epochs": 1})
    assert num_samples == len(y_all)
    assert len(weights) == 2
    assert weights[0].dtype == np.float32 and weights[0].shape == (18, 5)
    assert weights[1].dtype == np.float32 and weights[1].shape == (5,)
    assert np.isfinite(weights[0]).all() and np.isfinite(weights[1]).all()
    assert metrics["client_id"] == "client-c1"

    # Verify compatibility with A2 MLPBaseline (18f) forward pass
    server_18f.model.eval()
    with torch.no_grad():
        logits = server_18f.model(x_batches[0])
    assert logits.shape == (len(x_batches[0]), 5)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(("task_mode", "expected_classes"), [("multiclass", 5), ("binary", 2)])
def test_b2_local_dataloader_satisfies_client_input_contract(
    b2_materialized_client_dir: Path,
    task_mode: str,
    expected_classes: int,
) -> None:
    loader = create_client_dataloader(
        b2_materialized_client_dir,
        task_mode=task_mode,
        batch_size=4,
        shuffle=False,
    )
    assert loader.dataset.num_classes == expected_classes

    xs, ys = [], []
    for x_batch, y_batch in loader:
        assert x_batch.ndim == 2 and x_batch.shape == (len(y_batch), 18)
        assert x_batch.dtype == torch.float32
        assert torch.isfinite(x_batch).all()
        assert y_batch.ndim == 1 and y_batch.dtype == torch.int64
        assert torch.all((0 <= y_batch) & (y_batch < expected_classes))
        xs.append(x_batch)
        ys.append(y_batch)

    x_np = torch.cat(xs, dim=0).numpy()
    y_np = torch.cat(ys, dim=0).numpy()
    assert len(y_np) == loader.dataset.n_k

    spec = ClientSpec(client_id="client-00", n_features=18, num_classes=expected_classes)
    client = LocalSoftmaxClient(x_np, y_np, spec, learning_rate=1e-4)
    weights, num_samples, _ = client.fit(config={"local_epochs": 1})
    assert num_samples == loader.dataset.n_k
    assert weights[0].shape == (18, expected_classes) and weights[0].dtype == np.float32
    assert weights[1].shape == (expected_classes,) and weights[1].dtype == np.float32


@pytest.mark.parametrize(
    ("x_bad", "y_bad"),
    [
        (np.zeros((4, 18), dtype=np.float64), np.zeros(4, dtype=np.int64)),
        (np.zeros((4, 17), dtype=np.float32), np.zeros(4, dtype=np.int64)),
        (np.zeros((4, 2, 18), dtype=np.float32), np.zeros(4, dtype=np.int64)),
        (np.zeros((4, 18), dtype=np.float32), np.zeros(4, dtype=np.int32)),
        (np.zeros((4, 18), dtype=np.float32), np.zeros(3, dtype=np.int64)),
        (np.array([[np.nan] + [0.0] * 17], dtype=np.float32), np.array([0], dtype=np.int64)),
        (np.array([[np.inf] + [0.0] * 17], dtype=np.float32), np.array([0], dtype=np.int64)),
        (np.zeros((2, 18), dtype=np.float32), np.array([0, 5], dtype=np.int64)),
    ],
)
def test_b3_client_rejects_invalid_input_tensors(x_bad: np.ndarray, y_bad: np.ndarray) -> None:
    spec = ClientSpec(client_id="client-bad", n_features=18, num_classes=5)
    with pytest.raises(ValueError):
        validate_xy(x_bad, y_bad, spec)


def test_mlp_forward_rejects_bad_shape_and_non_finite_input(server_18f: FLServer) -> None:
    model = server_18f.model
    model.eval()

    with pytest.raises(ValueError):
        model(torch.zeros((2, 17), dtype=torch.float32))
    with pytest.raises(ValueError):
        model(torch.zeros((2, 4, 18), dtype=torch.float32))

    x_nan = torch.zeros((2, 18), dtype=torch.float32)
    x_nan[0, 3] = float("nan")
    with pytest.raises(ValueError):
        model(x_nan)

    x_inf = torch.zeros((2, 18), dtype=torch.float32)
    x_inf[1, 0] = float("-inf")
    with pytest.raises(ValueError):
        model(x_inf)


# ---------------------------------------------------------------------------
# 2. End-to-end local training step (DataLoader -> MLP -> FLServer)
# ---------------------------------------------------------------------------


def test_dataloader_to_mlp_local_step_to_fl_server_round(
    w3_c1_multiclass_run: Path,
    server_18f: FLServer,
) -> None:
    """Verify real DataLoader batches produce valid G4 weights accepted by FLServer."""
    loader = create_dataloader(w3_c1_multiclass_run, "train", batch_size=16, shuffle=False)
    x_batch, y_batch = next(iter(loader))

    global_pkg = server_18f.create_global_package()
    assert list(global_pkg.global_state_dict.keys()) == EXPECTED_MLP_KEYS

    for client_idx, lr in enumerate((1e-4, 2e-4), start=1):
        local_model = type(server_18f.model)(server_18f.model.config)
        local_model.load_cpu_state_dict(global_pkg.global_state_dict)
        local_model.train()

        optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        optimizer.zero_grad()
        logits = local_model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        updated_sd = local_model.export_cpu_state_dict()
        update = ClientUpdatePackage(
            task_id=global_pkg.task_id,
            round_id=global_pkg.round_id,
            client_id=f"client-0{client_idx}",
            update_id=f"u-r1-c{client_idx}",
            model_id=global_pkg.model_id,
            model_version=global_pkg.model_version,
            model_signature=global_pkg.model_signature,
            updated_state_dict=updated_sd,
            num_samples=len(y_batch),
            weights_sha256=compute_state_dict_sha256(updated_sd),
            nonce=f"nonce-{client_idx}",
            local_metrics={"train_loss": float(loss.item())},
        )
        assert server_18f.submit_update(update) is True

    summary = server_18f.finalize_round()
    assert summary["status"] == "completed"
    assert summary["accepted_clients"] == 2
    assert summary["total_samples"] == 2 * len(y_batch)
    assert list(server_18f.global_state.keys()) == EXPECTED_MLP_KEYS
    for key, expected_shape in _expected_mlp_shapes(18, 5).items():
        tensor = server_18f.global_state[key]
        assert tensor.dtype == torch.float32
        assert tuple(tensor.shape) == expected_shape
        assert tensor.device.type == "cpu"
        assert tensor.is_contiguous()
        assert torch.isfinite(tensor).all()


# ---------------------------------------------------------------------------
# 3. Multi-profile checkpoint weight contract & C3 transport key-order bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22"])
def test_server_weight_contract_across_all_frozen_checkpoints(profile: str) -> None:
    ckpt_path, n_features, num_classes = CHECKPOINTS[profile]
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    server = FLServer(task_id=f"sgod-w5-c1-{profile}", checkpoint_path=ckpt_path, min_fit_clients=2)
    pkg = server.create_global_package()

    assert list(pkg.global_state_dict.keys()) == EXPECTED_MLP_KEYS
    assert len(pkg.global_state_dict) == 10
    expected_shapes = _expected_mlp_shapes(n_features, num_classes)
    for key, exp_shape in expected_shapes.items():
        t = pkg.global_state_dict[key]
        assert isinstance(t, torch.Tensor)
        assert tuple(t.shape) == exp_shape
        assert t.dtype == torch.float32
        assert t.device.type == "cpu"
        assert t.is_contiguous()
        assert torch.isfinite(t).all()

    u1 = _make_valid_update(server, "client-a", offset=0.1, num_samples=10)
    u2 = _make_valid_update(server, "client-b", offset=0.3, num_samples=30)
    assert server.submit_update(u1) is True
    assert server.submit_update(u2) is True

    result = server.finalize_round()
    assert result["status"] == "completed"
    assert result["total_samples"] == 40
    for key, exp_shape in expected_shapes.items():
        assert tuple(server.global_state[key].shape) == exp_shape
        assert server.global_state[key].dtype == torch.float32


def test_c3_transport_requires_key_reorder_before_server_submit(server_18f: FLServer) -> None:
    """C3 deserializes weights in alphabetical key order; FLServer requires PyTorch order."""
    update = _make_valid_update(server_18f, "client-c3", offset=0.05, num_samples=12)
    envelope = encode_client_update(update)
    decoded = decode_client_update(envelope)

    # Without reordering: alphabetical order disagrees with PyTorch registration order.
    assert list(decoded.updated_state_dict.keys()) == sorted(EXPECTED_MLP_KEYS)
    assert list(decoded.updated_state_dict.keys()) != EXPECTED_MLP_KEYS
    assert server_18f.submit_update(decoded) is False
    assert server_18f.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"

    # With reorder_state_dict_for_model bridge: FLServer accepts the update.
    decoded.updated_state_dict = reorder_state_dict_for_model(
        decoded.updated_state_dict,
        EXPECTED_MLP_KEYS,
    )
    assert server_18f.submit_update(decoded) is True


def test_b3_linear_weights_are_rejected_by_mlp_fl_server(server_18f: FLServer) -> None:
    """Documented W05 gap: B3 LocalSoftmaxClient produces 2 numpy arrays, not 10-tensor MLP."""
    x = np.zeros((4, 18), dtype=np.float32)
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    b3_client = LocalSoftmaxClient(x, y, ClientSpec("b3-proto", n_features=18, num_classes=5))
    raw_weights, n_k, _ = b3_client.fit(config={"local_epochs": 1})

    # Passing raw Flower-style list[ndarray] directly
    bad_list_update = _make_valid_update(
        server_18f,
        "b3-list",
        num_samples=n_k,
        state_override=raw_weights,
        recompute_hash=False,
    )
    assert server_18f.submit_update(bad_list_update) is False
    assert server_18f.rejected_updates[-1]["reason"] == "INVALID_STATE_DICT"

    # Passing wrapped 2-tensor dict {"weight": ..., "bias": ...}
    bad_dict_update = _make_valid_update(
        server_18f,
        "b3-dict",
        num_samples=n_k,
        state_override={
            "weight": torch.from_numpy(raw_weights[0].copy()),
            "bias": torch.from_numpy(raw_weights[1].copy()),
        },
        recompute_hash=True,
    )
    assert server_18f.submit_update(bad_dict_update) is False
    assert server_18f.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"


# ---------------------------------------------------------------------------
# 4. NaN / +Inf / -Inf detection in weights at Server & Transport
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("target_key", ["backbone.0.weight", "classifier.bias"])
def test_server_and_transport_reject_non_finite_weights(
    server_18f: FLServer,
    bad_value: float,
    target_key: str,
) -> None:
    update = _make_valid_update(server_18f, "client-nonfinite", offset=0.01, num_samples=10)
    update.updated_state_dict[target_key].view(-1)[0] = bad_value
    update.weights_sha256 = compute_state_dict_sha256(update.updated_state_dict)

    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == f"NON_FINITE_TENSOR:{target_key}"

    with pytest.raises(ValueError, match="non-finite"):
        encode_client_update(update)


# ---------------------------------------------------------------------------
# 5. Shape, dtype, missing/extra/reordered keys, contiguity & type checks
# ---------------------------------------------------------------------------


def test_server_rejects_missing_extra_and_reordered_parameters(server_18f: FLServer) -> None:
    # Missing parameter
    missing_state = OrderedDict(server_18f.global_state.items())
    missing_state.pop("classifier.bias")
    u_missing = _make_valid_update(server_18f, "c-missing", state_override=missing_state)
    assert server_18f.submit_update(u_missing) is False
    assert server_18f.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"

    # Extra parameter
    extra_state = OrderedDict((k, v.clone()) for k, v in server_18f.global_state.items())
    extra_state["extra.bias"] = torch.zeros(1, dtype=torch.float32)
    u_extra = _make_valid_update(server_18f, "c-extra", state_override=extra_state)
    assert server_18f.submit_update(u_extra) is False
    assert server_18f.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"

    # Reordered keys (swapped first two)
    keys = list(server_18f.global_state.keys())
    reordered_keys = [keys[1], keys[0], *keys[2:]]
    reordered_state = OrderedDict((k, server_18f.global_state[k].clone()) for k in reordered_keys)
    u_reordered = _make_valid_update(server_18f, "c-reordered", state_override=reordered_state)
    assert server_18f.submit_update(u_reordered) is False
    assert server_18f.rejected_updates[-1]["reason"] == "STATE_DICT_KEYS_MISMATCH"


@pytest.mark.parametrize(
    ("target_key", "bad_shape"),
    [
        ("backbone.0.weight", (128, 23)),  # 23f weight sent to 18f server
        ("backbone.0.weight", (18, 128)),  # transposed
        ("classifier.weight", (2, 64)),    # binary head sent to multiclass server
        ("classifier.bias", (2,)),         # wrong class count
        ("backbone.1.weight", (128, 1)),   # extra dim
    ],
)
def test_server_rejects_incompatible_tensor_shapes(
    server_18f: FLServer,
    target_key: str,
    bad_shape: tuple[int, ...],
) -> None:
    update = _make_valid_update(server_18f, "client-shape", offset=0.01, num_samples=10)
    update.updated_state_dict[target_key] = torch.zeros(bad_shape, dtype=torch.float32)
    update.weights_sha256 = compute_state_dict_sha256(update.updated_state_dict)

    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == f"TENSOR_SHAPE_MISMATCH:{target_key}"


@pytest.mark.parametrize("bad_dtype", [torch.float64, torch.float16, torch.int64, torch.int32])
def test_server_rejects_non_float32_weight_dtypes(
    server_18f: FLServer,
    bad_dtype: torch.dtype,
) -> None:
    target_key = "backbone.0.weight"
    update = _make_valid_update(server_18f, "client-dtype", offset=0.01, num_samples=10)
    update.updated_state_dict[target_key] = (
        update.updated_state_dict[target_key].to(dtype=bad_dtype).contiguous()
    )
    update.weights_sha256 = compute_state_dict_sha256(update.updated_state_dict)

    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == f"TENSOR_DTYPE_MISMATCH:{target_key}"


def test_server_rejects_non_contiguous_and_non_tensor_weights(server_18f: FLServer) -> None:
    # Non-contiguous tensor with identical shape
    u_noncontig = _make_valid_update(server_18f, "c-noncontig")
    w = u_noncontig.updated_state_dict["backbone.0.weight"]
    non_contig = w.t().contiguous().t()
    assert non_contig.shape == w.shape
    assert not non_contig.is_contiguous()
    u_noncontig.updated_state_dict["backbone.0.weight"] = non_contig
    assert server_18f.submit_update(u_noncontig) is False
    assert server_18f.rejected_updates[-1]["reason"] == "TENSOR_NOT_CONTIGUOUS:backbone.0.weight"

    # NumPy array instead of torch.Tensor
    u_numpy = _make_valid_update(server_18f, "c-numpy", recompute_hash=False)
    u_numpy.updated_state_dict["classifier.bias"] = np.zeros(5, dtype=np.float32)  # type: ignore[assignment]
    assert server_18f.submit_update(u_numpy) is False
    assert server_18f.rejected_updates[-1]["reason"] == "INVALID_TENSOR:classifier.bias"


# ---------------------------------------------------------------------------
# 6. Metadata & package integrity validation at Server
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_num_samples", [0, -10, True, False, 1.5, None, "10"])
def test_server_rejects_invalid_num_samples(server_18f: FLServer, bad_num_samples: Any) -> None:
    update = _make_valid_update(server_18f, "c-samples", num_samples=bad_num_samples)
    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == "INVALID_NUM_SAMPLES"


@pytest.mark.parametrize("bad_round_id", [0, -1, 2, True, False, 1.0, "1", None])
def test_server_rejects_invalid_or_mismatched_round_id(
    server_18f: FLServer,
    bad_round_id: Any,
) -> None:
    # Note: True == 1 and 1.0 == 1 in Python; validator must still reject them on round 1.
    assert server_18f.round_id == 1
    update = _make_valid_update(server_18f, "c-round", round_id=bad_round_id)
    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == "ROUND_ID_MISMATCH"


@pytest.mark.parametrize(
    ("field_name", "bad_value", "expected_reason"),
    [
        ("task_id", "other-task", "TASK_ID_MISMATCH"),
        ("model_id", "cnn_1d", "MODEL_ID_MISMATCH"),
        ("model_version", "2.0.0", "MODEL_VERSION_MISMATCH"),
        ("model_signature", "f" * 64, "MODEL_SIGNATURE_MISMATCH"),
        ("client_id", "", "INVALID_CLIENT_ID"),
        ("client_id", "   ", "INVALID_CLIENT_ID"),
        ("update_id", "", "INVALID_UPDATE_ID"),
        ("nonce", "   ", "INVALID_NONCE"),
        ("weights_sha256", 12345, "INVALID_WEIGHTS_HASH"),
        ("weights_sha256", "0" * 64, "WEIGHTS_HASH_MISMATCH"),
    ],
)
def test_server_rejects_invalid_metadata_fields(
    server_18f: FLServer,
    field_name: str,
    bad_value: Any,
    expected_reason: str,
) -> None:
    update = _make_valid_update(server_18f, "client-meta")
    setattr(update, field_name, bad_value)
    assert server_18f.submit_update(update) is False
    assert server_18f.rejected_updates[-1]["reason"] == expected_reason


@pytest.mark.parametrize("bad_next_round", [0, 1, True, False, 2.0, "2"])
def test_validator_reset_round_rejects_invalid_round_id(
    server_18f: FLServer,
    bad_next_round: Any,
) -> None:
    with pytest.raises(ValueError, match="NEW_ROUND_MUST_BE_GREATER"):
        server_18f.validator.reset_round(bad_next_round)


def test_server_rejects_non_package_object(server_18f: FLServer) -> None:
    assert server_18f.submit_update({"client_id": "raw-dict"}) is False  # type: ignore[arg-type]
    assert server_18f.rejected_updates[-1]["reason"] == "INVALID_PACKAGE_TYPE"


# ---------------------------------------------------------------------------
# 7. Mixed valid/invalid updates & global state preservation
# ---------------------------------------------------------------------------


def test_invalid_updates_do_not_contaminate_fedavg_round(server_18f: FLServer) -> None:
    initial_state = {k: v.clone() for k, v in server_18f.global_state.items()}

    valid_1 = _make_valid_update(server_18f, "client-valid-1", offset=1.0, num_samples=10)
    valid_2 = _make_valid_update(server_18f, "client-valid-2", offset=3.0, num_samples=30)

    bad_nan = _make_valid_update(server_18f, "client-bad-nan", offset=100.0, num_samples=1000)
    bad_nan.updated_state_dict["backbone.0.weight"].view(-1)[0] = float("nan")
    bad_nan.weights_sha256 = compute_state_dict_sha256(bad_nan.updated_state_dict)

    bad_shape = _make_valid_update(server_18f, "client-bad-shape", offset=50.0, num_samples=500)
    bad_shape.updated_state_dict["classifier.bias"] = torch.zeros(2, dtype=torch.float32)

    assert server_18f.submit_update(bad_nan) is False
    assert server_18f.submit_update(valid_1) is True
    assert server_18f.submit_update(bad_shape) is False
    assert server_18f.submit_update(valid_2) is True

    assert len(server_18f.accepted_updates) == 2
    assert len(server_18f.rejected_updates) == 2

    summary = server_18f.finalize_round()
    assert summary["status"] == "completed"
    assert summary["accepted_clients"] == 2
    assert summary["total_samples"] == 40

    # Weighted average of offset 1.0 (w=10/40) and 3.0 (w=30/40) == 2.5
    for key, initial in initial_state.items():
        expected = initial + 2.5
        assert torch.allclose(server_18f.global_state[key], expected, atol=1e-5, rtol=1e-5)
        assert server_18f.global_state[key].dtype == torch.float32


def test_all_invalid_updates_preserve_global_weights(server_18f: FLServer) -> None:
    old_hash = server_18f.global_model_hash
    old_state = {k: v.clone() for k, v in server_18f.global_state.items()}

    bad_dtype = _make_valid_update(server_18f, "c1")
    bad_dtype.updated_state_dict["classifier.bias"] = (
        bad_dtype.updated_state_dict["classifier.bias"].double().contiguous()
    )
    bad_round = _make_valid_update(server_18f, "c2", round_id=True)

    assert server_18f.submit_update(bad_dtype) is False
    assert server_18f.submit_update(bad_round) is False

    summary = server_18f.finalize_round()
    assert summary["status"] == "round_failed"
    assert summary["accepted_clients"] == 0
    assert server_18f.global_model_hash == old_hash
    for key, tensor in old_state.items():
        assert torch.equal(server_18f.global_state[key], tensor)
