"""End-to-end FL integration tests across W05-A2, C3 transport, and C2 FLServer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.w05_a2.mlp_model import verify_checkpoint
from src.fl.server import FLServer
from src.fl.transport import decode_client_update, encode_client_update
from src.integration.fl_e2e_bridge import (
    ClientStreamInput,
    build_g4_update_package,
    prepare_client_profile_tensors,
    run_fl_e2e_round,
    run_local_mlp_fit,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_clients(n_clients: int = 3, samples_per_client: int = 24) -> list[ClientStreamInput]:
    rng = np.random.default_rng(2026)
    clients: list[ClientStreamInput] = []
    for cid in range(n_clients):
        n = samples_per_client + cid * 4
        x_18 = np.zeros((n, 18), dtype=np.float32)
        x_18[:, 0] = rng.choice([0.0, 256.0, 512.0, 768.0], size=n)
        x_18[:, 1] = 8.0
        x_18[:, 2:10] = rng.integers(0, 256, size=(n, 8)).astype(np.float32)
        x_18[:, 10:18] = 1.0
        y = rng.integers(0, 5, size=n, dtype=np.int64)
        timestamps = np.cumsum(rng.uniform(0.01, 0.2, size=n)).astype(np.float64)
        source_files = [f"client_{cid}_segment.csv"] * n
        clients.append(
            ClientStreamInput(
                client_id=f"client_{cid}",
                x_18=x_18,
                y=y,
                timestamps=timestamps,
                source_files=source_files,
            )
        )
    return clients


@pytest.mark.parametrize("tag", ["a_23", "b_22"])
def test_fl_e2e_round_completes_for_23f_and_22f_via_c3_and_c2(tag: str) -> None:
    ckpt = ROOT / "checkpoints" / "w05_a2" / f"mlp_b2_baseline_{tag}_best.pt"
    clients = _make_synthetic_clients(n_clients=3, samples_per_client=20)
    expected_total_nk = sum(len(c.y) for c in clients)

    summary = run_fl_e2e_round(
        ckpt,
        clients,
        task_id=f"e2e-{tag}",
        local_epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        min_fit_clients=2,
        seed=42,
    )
    res = summary["round_result"]
    assert res["status"] == "completed"
    assert res["accepted_clients"] == 3
    assert len(summary["rejected_updates"]) == 0
    assert res["total_samples"] == expected_total_nk
    assert summary["global_model_hash_after"] != summary["global_model_hash_before"]
    assert all(c["accepted"] for c in summary["clients"])
    assert sum(c["num_samples"] for c in summary["clients"]) == expected_total_nk


def test_fl_e2e_exact_nk_accounting_when_batch_capped() -> None:
    ckpt = ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    clients = _make_synthetic_clients(n_clients=2, samples_per_client=30)

    summary = run_fl_e2e_round(
        ckpt,
        clients,
        task_id="e2e-capped-nk",
        local_epochs=1,
        batch_size=8,
        min_fit_clients=2,
        max_train_batches=1,
    )
    assert summary["round_result"]["status"] == "completed"
    for c_log in summary["clients"]:
        assert c_log["partition_size"] >= 30
        assert c_log["num_samples"] == 8
    assert summary["round_result"]["total_samples"] == 16


def test_fl_e2e_rejects_direct_c3_decode_without_reorder_and_tampered_weights() -> None:
    ckpt = ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    model, meta = verify_checkpoint(ckpt, require_frozen=True, verify_sha256=True)
    server = FLServer(task_id="e2e-negative", checkpoint_path=ckpt, local_epochs=1, batch_size=16)
    g3 = server.create_global_package()

    client_in = _make_synthetic_clients(n_clients=1, samples_per_client=16)[0]
    x_profile, y_arr = prepare_client_profile_tensors(client_in, str(meta["feature_profile"]), meta["scaler_stats"])
    updated_sd, n_k, metrics = run_local_mlp_fit(model, g3, x_profile, y_arr, seed=7)
    g4 = build_g4_update_package(g3, client_in.client_id, updated_sd, n_k, metrics)

    # 1. Submitting raw C3-decoded update (alphabetical key order) without reorder -> REJECTED
    raw_decoded = decode_client_update(encode_client_update(g4))
    assert server.submit_update(raw_decoded) is False
    assert any("STATE_DICT_KEYS_MISMATCH" in r["reason"] for r in server.rejected_updates)

    # 2. Tampering 1 tensor while keeping original weights_sha256 -> REJECTED
    tampered = build_g4_update_package(g3, "client_tampered", updated_sd, n_k, metrics, nonce="nonce-tampered")
    first_key = next(iter(tampered.updated_state_dict))
    tampered.updated_state_dict[first_key] = tampered.updated_state_dict[first_key] + torch.ones_like(
        tampered.updated_state_dict[first_key]
    )
    assert server.submit_update(tampered) is False
    assert any("WEIGHTS_HASH_MISMATCH" in r["reason"] for r in server.rejected_updates)


def test_cnn_sequence_checkpoint_completes_c3_transport_and_fedavg_round() -> None:
    from dataclasses import replace

    ckpt = ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    clients = [
        replace(client, source_lines=np.arange(1, len(client.y) + 1, dtype=np.int64))
        for client in _make_synthetic_clients(n_clients=2, samples_per_client=20)
    ]

    summary = run_fl_e2e_round(
        ckpt,
        clients,
        task_id="e2e-cnn-sequence",
        local_epochs=1,
        batch_size=8,
        min_fit_clients=2,
        max_train_batches=1,
    )

    assert summary["model_id"] == "cnn1d_seq"
    assert summary["input_mode"] == "sequence_3d"
    assert summary["round_result"]["status"] == "completed"
    assert summary["round_result"]["accepted_clients"] == 2
    assert summary["round_result"]["total_samples"] == 16
    assert summary["global_model_hash_after"] != summary["global_model_hash_before"]
    assert all(client["accepted"] and client["num_samples"] == 8 for client in summary["clients"])
    assert summary["rejected_updates"] == []
