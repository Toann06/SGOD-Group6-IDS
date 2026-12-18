"""Run and audit multiple full-data FL rounds through real B1 client streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.w05_a2.mlp_model import (  # noqa: E402
    MLPBaseline,
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    verify_checkpoint,
)
from src.fl.server import FLServer  # noqa: E402
from src.fl.transport import (  # noqa: E402
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)
from src.integration.fl_e2e_bridge import (  # noqa: E402
    ClientStreamInput,
    build_g4_update_package,
    prepare_client_profile_tensors,
    run_local_mlp_fit,
)


def _serializer_checksum(payload: bytes) -> str:
    if len(payload) < 44:
        raise ValueError("Serialized weights payload is shorter than its header")
    metadata_len = struct.unpack(">I", payload[40:44])[0]
    metadata_end = 44 + metadata_len
    if len(payload) < metadata_end:
        raise ValueError("Serialized weights payload contains truncated metadata")
    digest = hashlib.sha256()
    digest.update(struct.pack(">I", metadata_len))
    digest.update(payload[44:metadata_end])
    digest.update(payload[metadata_end:])
    return digest.hexdigest()


def run_real_multiround(
    checkpoint: Path,
    clients: Sequence[ClientStreamInput],
    *,
    rounds: int,
    local_epochs: int = 1,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    min_fit_clients: int = 2,
    seed: int = 42,
    task_id: str = "sgod-p2-w05-c3-real-multiround",
) -> dict[str, Any]:
    if rounds < 2:
        raise ValueError("Real multi-round audit requires rounds >= 2")
    if len(clients) < min_fit_clients:
        raise ValueError("Client count is below min_fit_clients")

    base_model, checkpoint_meta = verify_checkpoint(
        checkpoint, require_frozen=True, verify_sha256=True
    )
    scaler_stats = checkpoint_meta.get("scaler_stats")
    if not isinstance(scaler_stats, dict):
        raise ValueError("Verified checkpoint is missing scaler_stats")
    expected_keys = list(base_model.state_dict())
    server = FLServer(
        task_id=task_id,
        checkpoint_path=checkpoint,
        min_fit_clients=min_fit_clients,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    round_logs: list[dict[str, Any]] = []
    for round_id in range(1, rounds + 1):
        print(f"[round {round_id}/{rounds}] serializing global weights", flush=True)
        source_state = server.global_state
        global_package = server.create_global_package()
        global_envelope = encode_global_package(global_package)
        repeated_global_envelope = encode_global_package(global_package)
        global_payload = global_envelope["weights"]
        decoded_global = decode_global_package(global_envelope)
        recovered_global = reorder_state_dict_for_model(
            decoded_global.global_state_dict, expected_keys
        )
        global_checksum = global_payload[8:40].hex()
        recomputed_global_checksum = _serializer_checksum(global_payload)
        source_state_hash = compute_state_dict_sha256(source_state)
        assert repeated_global_envelope["weights"] == global_payload
        assert recomputed_global_checksum == global_checksum
        assert decoded_global.global_model_hash == source_state_hash
        assert all(
            torch.equal(recovered_global[key], source_state[key])
            for key in expected_keys
        )

        client_logs: list[dict[str, Any]] = []
        for client_index, client_input in enumerate(clients):
            print(
                f"[round {round_id}/{rounds}] fitting {client_input.client_id} "
                f"({client_index + 1}/{len(clients)})",
                flush=True,
            )
            x_profile, y_values = prepare_client_profile_tensors(
                client_input,
                str(checkpoint_meta["feature_profile"]),
                scaler_stats,
            )
            # B1 arrays are read-only mmap files. Copy labels before creating
            # torch tensors so the bridge never wraps a non-writable ndarray.
            y_values = np.array(y_values, dtype=np.int64, copy=True, order="C")
            local_model = MLPBaseline(base_model.config)
            updated_state, n_k, local_metrics = run_local_mlp_fit(
                local_model,
                decoded_global,
                x_profile,
                y_values,
                seed=seed + (round_id - 1) * len(clients) + client_index,
            )
            update_package = build_g4_update_package(
                decoded_global,
                client_input.client_id,
                updated_state,
                n_k,
                local_metrics,
                nonce=f"nonce-r{round_id}-{client_input.client_id}",
            )
            update_envelope = encode_client_update(update_package)
            update_payload = update_envelope["weights"]
            decoded_update = decode_client_update(update_envelope)
            update_checksum = update_payload[8:40].hex()
            recomputed_update_checksum = _serializer_checksum(update_payload)
            assert recomputed_update_checksum == update_checksum
            decoded_update.updated_state_dict = dict(
                reorder_state_dict_for_model(
                    decoded_update.updated_state_dict, expected_keys
                )
            )
            accepted = server.submit_update(decoded_update)
            assert accepted, server.rejected_updates
            client_logs.append(
                {
                    "client_id": client_input.client_id,
                    "partition_size": len(y_values),
                    "num_samples": n_k,
                    "train_loss": local_metrics["train_loss"],
                    "weights_sha256": update_package.weights_sha256,
                    "payload_sha256": hashlib.sha256(update_payload).hexdigest(),
                    "serializer_checksum_sha256": update_checksum,
                    "recomputed_checksum_sha256": recomputed_update_checksum,
                    "payload_bytes": len(update_payload),
                    "accepted": accepted,
                }
            )
            del local_model, x_profile, y_values, updated_state, update_package

        round_result = server.finalize_round()
        assert round_result["status"] == "completed", round_result
        round_logs.append(
            {
                "round_id": round_id,
                "input_state_sha256": source_state_hash,
                "global_payload_sha256": hashlib.sha256(global_payload).hexdigest(),
                "global_serializer_checksum_sha256": global_checksum,
                "recomputed_global_checksum_sha256": recomputed_global_checksum,
                "repeated_global_checksum_sha256": repeated_global_envelope[
                    "weights"
                ][8:40].hex(),
                "global_roundtrip_exact": True,
                "client_updates": client_logs,
                "accepted_clients": round_result["accepted_clients"],
                "total_samples": round_result["total_samples"],
                "aggregated_state_sha256": server.global_model_hash,
                "round_status": round_result["status"],
            }
        )
        if round_id < rounds:
            server.start_next_round()

    return {
        "task_id": task_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(
            checkpoint.relative_to(ROOT) if checkpoint.is_relative_to(ROOT) else checkpoint
        ),
        "checkpoint_training_origin": checkpoint_meta.get("training_origin"),
        "feature_profile": checkpoint_meta.get("feature_profile"),
        "data_source": "real B1-exported train partitions",
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "all_global_checksums_verified": all(
            row["global_serializer_checksum_sha256"]
            == row["recomputed_global_checksum_sha256"]
            == row["repeated_global_checksum_sha256"]
            for row in round_logs
        ),
        "all_client_update_checksums_verified": all(
            client["serializer_checksum_sha256"]
            == client["recomputed_checksum_sha256"]
            for row in round_logs
            for client in row["client_updates"]
        ),
        "round_log": round_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/w05_c3_real_multiround.json",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checkpoint = Path(config["checkpoint"])
    train_root = Path(config["train_root"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if not train_root.is_absolute():
        train_root = ROOT / train_root

    from src.w05_b3.b1_stream import load_b1_client_stream

    clients = []
    for client_index in config["client_ids"]:
        client_id = f"label-{int(client_index) + 1:02d}"
        stream = load_b1_client_stream(
            train_root / f"client_{client_index}" / "train", client_id
        )
        clients.append(
            ClientStreamInput(
                client_id=stream.client_id,
                x_18=stream.partition.x,
                y=stream.partition.y,
                timestamps=stream.timestamps,
                source_files=stream.source_files,
            )
        )

    report = run_real_multiround(
        checkpoint,
        clients,
        rounds=int(config["rounds"]),
        local_epochs=int(config["local_epochs"]),
        batch_size=int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]),
        min_fit_clients=int(config["min_fit_clients"]),
        seed=int(config["seed"]),
        task_id=str(config["task_id"]),
    )
    output = Path(config["output"])
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"PASS: {report['rounds']} real rounds; "
        f"global_checksums={report['all_global_checksums_verified']}; "
        f"client_checksums={report['all_client_update_checksums_verified']}; "
        f"report={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
