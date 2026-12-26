"""Audit deterministic C3 weight transport across multiple FL server rounds.

Uses a verified W05 A2 checkpoint and deterministic mock client updates.
B2's materializer is merged, but its generated shards live outside this Git
checkout and the documented external path is unavailable in this environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from datetime import datetime, timezone
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.w04_a2 import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.transport import (
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)


def _payload_checksum(payload: bytes) -> str:
    """Recompute the sgod-torch-bin-v1 checksum independently of the decoder."""
    if len(payload) < 44:
        raise ValueError("Serialized weights payload is shorter than its header")
    metadata_len = struct.unpack(">I", payload[40:44])[0]
    metadata_end = 44 + metadata_len
    if len(payload) < metadata_end:
        raise ValueError("Serialized weights payload has truncated metadata")
    digest = hashlib.sha256()
    digest.update(struct.pack(">I", metadata_len))
    digest.update(payload[44:metadata_end])
    digest.update(payload[metadata_end:])
    return digest.hexdigest()


def _restore_model_key_order(state: dict, expected_keys: list[str]) -> dict:
    if set(state) != set(expected_keys):
        raise AssertionError("Decoded tensor keys differ from the registered model keys")
    return {key: state[key] for key in expected_keys}


def run(checkpoint: Path, output: Path, rounds: int) -> dict:
    server = FLServer(
        task_id="sgod-p2-w05-c3-serialization-audit",
        checkpoint_path=checkpoint,
        min_fit_clients=2,
    )
    rows = []
    for round_id in range(1, rounds + 1):
        source_state = server.global_state
        global_package = server.create_global_package()
        envelope = encode_global_package(global_package)
        repeated_envelope = encode_global_package(global_package)
        payload = envelope["weights"]
        repeated_payload = repeated_envelope["weights"]
        decoded_package = decode_global_package(envelope)
        expected_keys = list(source_state)
        recovered = _restore_model_key_order(decoded_package.global_state_dict, expected_keys)
        payload_checksum = payload[8:40].hex()
        recomputed_payload_checksum = _payload_checksum(payload)
        source_hash = compute_state_dict_sha256(source_state)
        assert list(recovered) == list(source_state)
        assert all(torch.equal(recovered[k], source_state[k]) for k in source_state)
        assert decoded_package.global_model_hash == source_hash
        assert recomputed_payload_checksum == payload_checksum
        assert repeated_payload == payload

        # Generate deterministic mock updates from the decoded G3 weights and
        # send them through the same C3 encode/decode path before C2 validation.
        client_rows = []
        for client, delta in (("mock-client-1", 0.001), ("mock-client-2", 0.002)):
            state = {
                name: (tensor + delta).contiguous()
                for name, tensor in recovered.items()
            }
            update = ClientUpdatePackage(
                task_id=server.task_id,
                round_id=round_id,
                client_id=client,
                update_id=f"{client}-round-{round_id}",
                model_id=server.model.model_id,
                model_version=server.model.model_version,
                model_signature=server.model_signature,
                updated_state_dict=state,
                num_samples=10,
                weights_sha256=compute_state_dict_sha256(state),
                nonce=f"nonce-{client}-{round_id}",
            )
            update_envelope = encode_client_update(update)
            update_payload = update_envelope["weights"]
            decoded_update = decode_client_update(update_envelope)
            update_checksum = update_payload[8:40].hex()
            recomputed_update_checksum = _payload_checksum(update_payload)
            assert recomputed_update_checksum == update_checksum
            decoded_update.updated_state_dict = _restore_model_key_order(
                decoded_update.updated_state_dict, expected_keys
            )
            accepted = server.submit_update(decoded_update)
            assert accepted, server.rejected_updates
            client_rows.append({
                "client_id": client,
                "payload_sha256": hashlib.sha256(update_payload).hexdigest(),
                "serializer_checksum_sha256": update_checksum,
                "recomputed_checksum_sha256": recomputed_update_checksum,
                "roundtrip_exact": recomputed_update_checksum == update_checksum,
                "accepted": accepted,
            })
        result = server.finalize_round()
        assert result["status"] == "completed", result
        assert all(row["roundtrip_exact"] and row["accepted"] for row in client_rows)

        rows.append({
            "round_id": round_id,
            "input_state_sha256": source_hash,
            "serialized_payload_sha256": hashlib.sha256(payload).hexdigest(),
            "serializer_checksum_sha256": payload_checksum,
            "recomputed_serializer_checksum_sha256": recomputed_payload_checksum,
            "repeated_serialization_checksum_sha256": repeated_payload[8:40].hex(),
            "checksum_consistent_within_round": (
                repeated_payload[8:40].hex() == payload_checksum
                and recomputed_payload_checksum == payload_checksum
            ),
            "roundtrip_exact": True,
            "recovered_tensor_count": len(recovered),
            "accepted_mock_clients": result["accepted_clients"],
            "aggregated_state_sha256": result["global_model_hash"],
            "round_status": result["status"],
            "client_update_transport": client_rows,
        })
        if round_id < rounds:
            server.start_next_round()

    report = {
        "task_id": "SGOD-P2-W05-C3",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint.relative_to(ROOT) if checkpoint.is_relative_to(ROOT) else checkpoint),
        "checkpoint_training_origin": server.checkpoint_meta.get("training_origin"),
        "model_id": server.model.model_id,
        "model_version": server.model.model_version,
        "feature_profile": server.checkpoint_meta.get("feature_profile"),
        "serialization_format": "sgod-torch-bin-v1",
        "mode": "verified W05 A2 checkpoint + deterministic mock client updates",
        "client_update_source": (
            "mock; B2 materializer is merged, but external shards at "
            "D:/SGOD/SGOD-B2/outputs/week05/full are unavailable in this environment"
        ),
        "rounds": rounds,
        "checksums_consistent_within_each_round": all(r["checksum_consistent_within_round"] for r in rows),
        "all_client_update_checksums_verified": all(
            client["roundtrip_exact"]
            for row in rows
            for client in row["client_update_transport"]
        ),
        "note": "Round input weights change after FedAvg; checksums should differ across rounds. Identical input weights serialize deterministically, and every logged per-round checksum validates the payload.",
        "round_log": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "results/weights_serialization/w05_c3_round_audit.json")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    report = run(args.checkpoint, args.output, args.rounds)
    print(f"PASS: {report['rounds']} rounds; {report['round_log'][0]['recovered_tensor_count']} tensors; exact round-trips; report={args.output}")


if __name__ == "__main__":
    main()
