from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import platform
import socket
import statistics
import struct
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.fl.server import FLServer
from src.fl.transport import (
    encode_global_package,
    decode_global_package,
    encode_client_update,
    decode_client_update,
)
from src.fl.socket_transport import send_envelope, receive_envelope
from src.fl.aggregation import fedavg
from src.integration.fl_e2e_bridge import build_g4_update_package


CHECKPOINT = ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"
OUTPUT_DIR = ROOT / "outputs/w07_c2_benchmark"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def summarize(values: list[float]) -> dict:
    return {
        "mean_ms": statistics.mean(values) * 1000,
        "median_ms": statistics.median(values) * 1000,
        "p95_ms": percentile(values, 0.95) * 1000,
        "min_ms": min(values) * 1000,
        "max_ms": max(values) * 1000,
    }


def wire_frame_bytes(envelope: dict) -> int:
    body = dict(envelope)
    body["weights"] = base64.b64encode(body["weights"]).decode("ascii")
    encoded = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return 4 + len(encoded)


def tcp_round_trip(g3_envelope: dict, g4_envelope: dict) -> float:
    """Measure G3 client-send + G4 server-response over a real TCP socket."""
    errors: list[BaseException] = []

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(10)
    address = listener.getsockname()

    def server_worker() -> None:
        try:
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(10)
                received = receive_envelope(connection)
                if received.get("type") != "global_weights":
                    raise RuntimeError("TCP server received unexpected G3 envelope")
                send_envelope(connection, g4_envelope)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=server_worker, daemon=True)
    worker.start()

    try:
        with socket.create_connection(address, timeout=10) as client:
            client.settimeout(10)
            started = time.perf_counter()
            send_envelope(client, g3_envelope)
            received = receive_envelope(client)
            elapsed = time.perf_counter() - started

        if received.get("type") != "client_update":
            raise RuntimeError("TCP client received unexpected G4 envelope")
    finally:
        worker.join(timeout=10)
        listener.close()

    if worker.is_alive():
        raise RuntimeError("TCP server worker did not finish")
    if errors:
        raise RuntimeError("TCP server worker failed") from errors[0]

    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="W07 C2 FL transport and FedAvg benchmark")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    if args.warmup < 0 or args.iterations < 2:
        parser.error("--warmup must be >= 0 and --iterations must be >= 2")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_sha256 = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()

    server = FLServer(
        task_id="sgod-w07-c2-benchmark",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=2,
        local_epochs=1,
        batch_size=64,
        learning_rate=0.001,
    )

    g3 = server.create_global_package()
    g3_envelope = encode_global_package(g3)

    base_state = {
        key: tensor.detach().cpu().clone().contiguous()
        for key, tensor in server.global_state.items()
    }

    g4 = build_g4_update_package(
        g3,
        "benchmark-client-0",
        base_state,
        1000,
        {"benchmark": True},
        nonce="w07-benchmark-nonce",
    )
    g4_envelope = encode_client_update(g4)

    g3_payload_bytes = len(g3_envelope["weights"])
    g4_payload_bytes = len(g4_envelope["weights"])
    g3_wire_bytes = wire_frame_bytes(g3_envelope)
    g4_wire_bytes = wire_frame_bytes(g4_envelope)
    total_wire_bytes = g3_wire_bytes + g4_wire_bytes

    rows: list[dict] = []
    measurements: dict[str, list[float]] = {
        "g3_encode": [],
        "g3_decode": [],
        "g4_encode": [],
        "g4_decode": [],
        "tcp_round_trip": [],
    }

    def measure_transport() -> None:
        start = time.perf_counter()
        encoded_g3 = encode_global_package(g3)
        measurements["g3_encode"].append(time.perf_counter() - start)

        start = time.perf_counter()
        decode_global_package(encoded_g3)
        measurements["g3_decode"].append(time.perf_counter() - start)

        start = time.perf_counter()
        encoded_g4 = encode_client_update(g4)
        measurements["g4_encode"].append(time.perf_counter() - start)

        start = time.perf_counter()
        decode_client_update(encoded_g4)
        measurements["g4_decode"].append(time.perf_counter() - start)

        elapsed = tcp_round_trip(g3_envelope, g4_envelope)
        measurements["tcp_round_trip"].append(elapsed)

    for _ in range(args.warmup):
        measure_transport()

    # Discard warm-up measurements.
    for values in measurements.values():
        values.clear()

    for index in range(args.iterations):
        measure_transport()
        rows.append({
            "category": "transport",
            "metric": "tcp_round_trip",
            "clients": 1,
            "iteration": index + 1,
            "seconds": measurements["tcp_round_trip"][-1],
            "bytes": total_wire_bytes,
        })

    transport_summary = {
        name: summarize(values)
        for name, values in measurements.items()
    }

    rtt_values = measurements["tcp_round_trip"]
    transport_summary["tcp_round_trip"]["wire_bytes_per_second_mean"] = (
        total_wire_bytes / statistics.mean(rtt_values)
    )
    transport_summary["tcp_round_trip"]["throughput_mbps_mean"] = (
        total_wire_bytes * 8 / statistics.mean(rtt_values) / 1_000_000
    )

    # FedAvg benchmark using valid G4 packages derived from the real checkpoint.
    fedavg_summary: dict[str, dict] = {}

    for client_count in (2, 5, 10):
        updates = []

        for index in range(client_count):
            updated_state = {
                key: (tensor + (index + 1) * 0.0001).contiguous()
                for key, tensor in base_state.items()
            }
            update = build_g4_update_package(
                g3,
                f"benchmark-client-{index}",
                updated_state,
                1000 + index * 100,
                {"benchmark": True},
                nonce=f"w07-benchmark-{client_count}-{index}",
            )
            updates.append(update)

        for _ in range(args.warmup):
            fedavg(updates, reference_state=base_state)

        timings = []
        for index in range(args.iterations):
            started = time.perf_counter()
            result = fedavg(updates, reference_state=base_state)
            elapsed = time.perf_counter() - started
            timings.append(elapsed)

            rows.append({
                "category": "aggregation",
                "metric": "fedavg",
                "clients": client_count,
                "iteration": index + 1,
                "seconds": elapsed,
                "bytes": sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in base_state.values()
                ) * client_count,
            })

        # Sanity check that the output matches the model state contract.
        assert list(result.keys()) == list(base_state.keys())
        assert all(
            tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item()
            for tensor in result.values()
        )

        fedavg_summary[str(client_count)] = summarize(timings)

    summary = {
        "benchmark": "SGOD W07 C2 FL transport and aggregation",
        "scope": "TCP loopback and local CPU FedAvg microbenchmark",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_profile": server.checkpoint_meta.get("feature_profile"),
        "checkpoint_training_origin": server.checkpoint_meta.get("training_origin"),
        "model_id": server.model.model_id,
        "model_version": server.model.model_version,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
            "device": "CPU",
            "transport": "TCP 127.0.0.1",
        },
        "payload": {
            "g3_weights_payload_bytes": g3_payload_bytes,
            "g4_weights_payload_bytes": g4_payload_bytes,
            "g3_wire_frame_bytes": g3_wire_bytes,
            "g4_wire_frame_bytes": g4_wire_bytes,
            "total_round_trip_wire_bytes": total_wire_bytes,
            "base_model_parameters_bytes": sum(
                tensor.numel() * tensor.element_size()
                for tensor in base_state.values()
            ),
        },
        "transport_metrics": transport_summary,
        "fedavg_metrics": fedavg_summary,
        "limitations": [
            "TCP measurements use loopback on one host, not LAN or Internet.",
            "Round-trip time includes G3 send and G4 response, not client training.",
            "FedAvg timings exclude network transfer, validation and local training.",
            "Synthetic client updates are derived from the real frozen checkpoint; no dataset training is performed.",
        ],
    }

    json_path = OUTPUT_DIR / "benchmark_summary.json"
    csv_path = OUTPUT_DIR / "benchmark_samples.csv"

    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["category", "metric", "clients", "iteration", "seconds", "bytes"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== W07 C2 BENCHMARK COMPLETE =====")
    print(f"Checkpoint SHA256 : {checkpoint_sha256}")
    print(f"G3 payload        : {g3_payload_bytes:,} bytes")
    print(f"G4 payload        : {g4_payload_bytes:,} bytes")
    print(f"G3 wire frame     : {g3_wire_bytes:,} bytes")
    print(f"G4 wire frame     : {g4_wire_bytes:,} bytes")
    print(f"TCP RTT median    : {transport_summary['tcp_round_trip']['median_ms']:.3f} ms")
    print(f"TCP RTT p95       : {transport_summary['tcp_round_trip']['p95_ms']:.3f} ms")
    print(f"TCP throughput    : {transport_summary['tcp_round_trip']['throughput_mbps_mean']:.3f} Mbps")

    for count, metrics in fedavg_summary.items():
        print(
            f"FedAvg {count:>2} clients : "
            f"median={metrics['median_ms']:.3f} ms, "
            f"p95={metrics['p95_ms']:.3f} ms"
        )

    print(f"\nJSON: {json_path.relative_to(ROOT)}")
    print(f"CSV : {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
