from __future__ import annotations

from pathlib import Path

import numpy as np

from models.w05_a2.mlp_model import compute_state_dict_sha256
from scripts.w05_c3.run_real_multiround_audit import run_real_multiround
from src.federated.serialization import serialize_weights
from src.integration.fl_e2e_bridge import ClientStreamInput

ROOT = Path(__file__).resolve().parents[2]


def _synthetic_clients() -> list[ClientStreamInput]:
    clients = []
    for client_index in range(2):
        rows = 8
        x = np.zeros((rows, 18), dtype=np.float32)
        x[:, 0] = np.arange(rows, dtype=np.float32) * 256
        x[:, 1] = 8
        x[:, 2:10] = np.arange(rows * 8, dtype=np.float32).reshape(rows, 8)
        x[:, 10:18] = 1
        y = np.asarray([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int64)
        timestamps = np.arange(rows, dtype=np.float64) * 0.05
        clients.append(
            ClientStreamInput(
                client_id=f"test-client-{client_index}",
                x_18=x,
                y=y,
                timestamps=timestamps,
                source_files=[f"test-{client_index}.csv"] * rows,
            )
        )
    return clients


def test_real_multiround_audit_trains_and_validates_two_transport_rounds() -> None:
    checkpoint = ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"
    report = run_real_multiround(
        checkpoint,
        _synthetic_clients(),
        rounds=2,
        local_epochs=1,
        batch_size=4,
        min_fit_clients=2,
        seed=7,
        task_id="test-c3-real-multiround",
    )

    assert report["rounds"] == 2
    assert report["all_global_checksums_verified"] is True
    assert report["all_client_update_checksums_verified"] is True
    assert all(row["round_status"] == "completed" for row in report["round_log"])
    assert all(row["accepted_clients"] == 2 for row in report["round_log"])
    assert all(row["total_samples"] == 16 for row in report["round_log"])
    assert report["round_log"][0]["aggregated_state_sha256"] == report["round_log"][1]["input_state_sha256"]
    assert report["round_log"][0]["aggregated_state_sha256"] != report["round_log"][0]["input_state_sha256"]


def test_payload_checksum_is_logged_separately_from_state_dict_hash() -> None:
    import hashlib

    import torch

    state = {"weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32)}
    payload = serialize_weights(state)
    from scripts.w05_c3.run_real_multiround_audit import _serializer_checksum

    assert len(_serializer_checksum(payload)) == 64
    assert len(compute_state_dict_sha256(state)) == 64
    assert hashlib.sha256(payload).hexdigest() != compute_state_dict_sha256(state)
