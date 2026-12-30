"""W09 C2 integration tests for server-side hash verification."""

from pathlib import Path
import sys


def _make_synthetic_clients(n_clients: int = 1, samples_per_client: int = 16):
    rng = np.random.default_rng(2026)
    clients = []

    for cid in range(n_clients):
        n = samples_per_client + cid * 4
        x_18 = np.zeros((n, 18), dtype=np.float32)
        x_18[:, 0] = rng.choice([0.0, 256.0, 512.0, 768.0], size=n)
        x_18[:, 1] = 8.0
        x_18[:, 2:10] = rng.integers(
            0, 256, size=(n, 8)
        ).astype(np.float32)
        x_18[:, 10:18] = 1.0
        y = rng.integers(0, 5, size=n, dtype=np.int64)
        timestamps = np.cumsum(
            rng.uniform(0.01, 0.2, size=n)
        ).astype(np.float64)

        clients.append(
            ClientStreamInput(
                client_id=f"client_{cid}",
                x_18=x_18,
                y=y,
                timestamps=timestamps,
                source_files=[f"client_{cid}_segment.csv"] * n,
            )
        )

    return clients

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.w04_a2 import compute_state_dict_sha256
from src.fl.server import FLServer
from src.fl.transport import encode_client_update, decode_client_update
from src.integration.fl_e2e_bridge import (
    ClientStreamInput,
    build_g4_update_package,
    prepare_client_profile_tensors,
    run_local_mlp_fit,
)

CHECKPOINT = (
    ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
)


def _make_update(server: FLServer, client_id: str):
    model = server.model
    g3 = server.create_global_package()
    client = _make_synthetic_clients(n_clients=1, samples_per_client=16)[0]
    client = ClientStreamInput(
        client_id=client_id,
        x_18=client.x_18,
        y=client.y,
        timestamps=client.timestamps,
        source_files=client.source_files,
    )

    x, y = prepare_client_profile_tensors(
        client,
        str(server.checkpoint_meta["feature_profile"]),
        server.checkpoint_meta["scaler_stats"],
    )
    state, n_samples, metrics = run_local_mlp_fit(
        model, g3, x, y, seed=17
    )
    return build_g4_update_package(
        g3, client_id, state, n_samples, metrics,
        nonce=f"nonce-{client_id}",
    )


def _transport_roundtrip(update):
    envelope = encode_client_update(update)
    decoded = decode_client_update(envelope)
    return decoded


def test_w09_c2_accepts_valid_hash_after_c3_roundtrip():
    server = FLServer(
        task_id="w09-c2-valid",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=1,
    )
    update = _make_update(server, "client-valid")

    decoded = _transport_roundtrip(update)
    expected_keys = list(server.global_state)
    decoded.updated_state_dict = {
        key: decoded.updated_state_dict[key] for key in expected_keys
    }

    assert decoded.weights_sha256 == compute_state_dict_sha256(
        decoded.updated_state_dict
    )
    assert server.submit_update(decoded) is True
    assert len(server.accepted_updates) == 1
    assert server.rejected_updates == []

    result = server.finalize_round()
    assert result["status"] == "completed"
    assert result["accepted_clients"] == 1


def test_w09_c2_rejects_hash_mismatch_after_c3_roundtrip():
    server = FLServer(
        task_id="w09-c2-tampered",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=1,
    )
    update = _make_update(server, "client-tampered")

    decoded = _transport_roundtrip(update)
    expected_keys = list(server.global_state)
    decoded.updated_state_dict = {
        key: decoded.updated_state_dict[key] for key in expected_keys
    }

    first_key = next(iter(decoded.updated_state_dict))
    decoded.updated_state_dict[first_key] = (
        decoded.updated_state_dict[first_key]
        + torch.ones_like(decoded.updated_state_dict[first_key])
    )

    assert decoded.weights_sha256 != compute_state_dict_sha256(
        decoded.updated_state_dict
    )
    hash_before = server.global_model_hash

    assert server.submit_update(decoded) is False
    assert server.accepted_updates == []
    assert server.rejected_updates[-1]["reason"] == "WEIGHTS_HASH_MISMATCH"

    result = server.finalize_round()
    assert result["status"] == "round_failed"
    assert result["accepted_clients"] == 0
    assert result["global_model_hash"] == hash_before
    assert server.global_model_hash == hash_before
    assert server.round_history[-1]["rejected_updates"][0]["reason"] == (
        "WEIGHTS_HASH_MISMATCH"
    )



