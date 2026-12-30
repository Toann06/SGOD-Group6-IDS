"""Audit W07-B3 G4 weight-contract evidence against its config and C2 benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_w07_b3_weights(
    *,
    config_path: Path,
    summary_dir: Path,
    benchmark_path: Path,
) -> dict[str, Any]:
    config = _read_json(config_path)
    stability = _read_json(summary_dir / "stability_report.json")
    checkpoint_manifest = _read_json(summary_dir / "checkpoint_manifest.json")
    run_summaries_path = summary_dir / "fl_runs_scaled.csv"
    client_updates_path = summary_dir / "client_round_all_scaled.csv"
    benchmark = _read_json(benchmark_path)

    scenarios = config["demo_scenarios"]
    rounds_expected = int(config["fl"]["rounds"])
    accepted_expected = int(config["stability_gates"]["min_accepted_clients_per_round"])
    checkpoint_path = REPO_ROOT / config["checkpoint"]
    checkpoint_meta_path = checkpoint_path.with_suffix(".meta.json")
    checkpoint_meta = _read_json(checkpoint_meta_path)

    _require(config.get("task_id") == "SGOD-P2-W07-B3", "Unexpected W07-B3 task_id.")
    _require(len(scenarios) == 2, "Expected exactly two configured W07-B3 scenarios.")
    _require(checkpoint_meta.get("model_id") == "mlp_baseline", "W07-B3 checkpoint model must be MLP baseline.")
    _require(config["checkpoint"].replace("\\", "/").endswith("mlp_b2_baseline_a_23_best.pt"),
             "Unexpected W07-B3 checkpoint path.")
    _require(
        benchmark.get("model_id") == checkpoint_meta.get("model_id")
        and benchmark.get("model_version") == checkpoint_meta.get("model_version"),
        "C2 benchmark model identity does not match the W07-B3 checkpoint.",
    )
    expected_payload_bytes = int(benchmark["payload"]["g4_weights_payload_bytes"])
    _require(expected_payload_bytes > 0, "C2 benchmark G4 payload size must be positive.")
    _require(stability.get("all_stable") is True, "W07-B3 stability report is not all_stable.")

    with run_summaries_path.open("r", encoding="utf-8", newline="") as stream:
        run_rows = list(csv.DictReader(stream))
    _require(len(run_rows) == len(scenarios), "W07-B3 summary does not contain one row per scenario.")
    run_by_scenario = {row["scenario"]: row for row in run_rows}
    _require(set(run_by_scenario) == set(scenarios), "W07-B3 summary scenarios differ from config.")

    stability_runs = {row["run_dir"]: row for row in stability["runs"]}
    manifest_runs = {row["run"]: row for row in checkpoint_manifest}
    _require(set(stability_runs) == set(manifest_runs), "Checkpoint and stability manifests list different runs.")
    _require(set(stability_runs) == {f"{scenario}_s{config['fl']['seed']}" for scenario in scenarios},
             "Stability report runs differ from configured scenarios.")

    for scenario in scenarios:
        run_name = f"{scenario}_s{config['fl']['seed']}"
        stab = stability_runs[run_name]
        summary = run_by_scenario[scenario]
        manifest_entry = manifest_runs[run_name]
        _require(stab["stable"] is True, f"{run_name} failed its stability gates.")
        _require(stab["rounds_completed"] == rounds_expected, f"{run_name} round count mismatch.")
        _require(stab["failed_rounds"] == 0, f"{run_name} contains failed rounds.")
        _require(stab["min_accepted_clients"] >= accepted_expected, f"{run_name} accepted-client minimum mismatch.")
        _require(
            manifest_entry["checkpoint_sha256"] == stab["checkpoint_sha256"],
            f"{run_name} checkpoint hash differs between manifests.",
        )
        _require(int(summary["rounds_done"]) == rounds_expected, f"{scenario} summary round count mismatch.")
        _require(int(summary["failed_rounds"]) == 0, f"{scenario} summary records failed rounds.")

    with client_updates_path.open("r", encoding="utf-8", newline="") as stream:
        updates = list(csv.DictReader(stream))
    expected_rows = len(scenarios) * rounds_expected * accepted_expected
    _require(len(updates) == expected_rows, f"Expected {expected_rows} client updates, found {len(updates)}.")

    seen_updates: set[tuple[str, int, str]] = set()
    round_counts: dict[tuple[str, int], int] = {}
    for row in updates:
        scenario = row["scenario"]
        round_id = int(row["round"])
        client_id = row["client_id"]
        identity = (scenario, round_id, client_id)
        _require(scenario in scenarios, f"Unexpected scenario in client update: {scenario}.")
        _require(1 <= round_id <= rounds_expected, f"Invalid round_id in client update: {round_id}.")
        _require(identity not in seen_updates, f"Duplicate client update identity: {identity}.")
        seen_updates.add(identity)
        round_counts[(scenario, round_id)] = round_counts.get((scenario, round_id), 0) + 1
        _require(row["accepted"] == "1", f"Rejected client update present in {identity}.")
        _require(row["mock"] == "0", f"Mock update present in {identity}; evidence must be labeled separately.")
        _require(int(row["num_samples"]) > 0, f"Non-positive num_samples in {identity}.")
        _require(int(row["num_samples"]) <= int(row["partition_size"]), f"num_samples exceeds partition in {identity}.")
        _require(int(row["c3_payload_bytes"]) == expected_payload_bytes,
                 f"C3 payload size differs from C2 reference in {identity}.")
        _require(SHA256_RE.fullmatch(row["weights_sha256"]) is not None,
                 f"Invalid weights_sha256 format in {identity}.")

    _require(
        all(round_counts.get((scenario, round_id)) == accepted_expected
            for scenario in scenarios for round_id in range(1, rounds_expected + 1)),
        "Each configured scenario/round must contain the expected number of accepted clients.",
    )

    checkpoint_files: list[dict[str, Any]] = []
    for run_name, manifest_entry in manifest_runs.items():
        checkpoint_file = summary_dir.parent / "runs" / run_name / "best_global_state.pt"
        actual_hash = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest() if checkpoint_file.is_file() else None
        if actual_hash is not None:
            _require(actual_hash == manifest_entry["checkpoint_sha256"],
                     f"Checkpoint file hash mismatch for {run_name}.")
        checkpoint_files.append({
            "run": run_name,
            "manifest_sha256": manifest_entry["checkpoint_sha256"],
            "file_present": checkpoint_file.is_file(),
            "file_hash_verified": actual_hash is not None,
        })

    return {
        "task_id": "SGOD-P2-W07-C3",
        "evidence_source": "SGOD-P2-W07-B3 exported scaled MLP runs",
        "status": "PASS_LOG_CONTRACT" if all(item["file_hash_verified"] for item in checkpoint_files)
        else "PASS_LOG_CONTRACT_CHECKPOINT_BYTES_UNAVAILABLE",
        "model": {
            "model_id": checkpoint_meta["model_id"],
            "model_version": checkpoint_meta["model_version"],
            "feature_profile": checkpoint_meta["feature_profile"],
            "checkpoint": config["checkpoint"],
        },
        "scope": {
            "scenarios": scenarios,
            "rounds_per_scenario": rounds_expected,
            "accepted_client_updates": len(updates),
            "c3_g4_payload_bytes": expected_payload_bytes,
            "scaled_subsample": True,
            "full_scale_cnn_fl": False,
        },
        "checks": {
            "stability_and_manifest_match": True,
            "unique_g4_client_round_identities": True,
            "all_updates_accepted_and_non_mock": True,
            "positive_num_samples_bounded_by_partition": True,
            "weights_sha256_is_64_hex": True,
            "payload_size_matches_c2_reference": True,
            "checkpoint_files": checkpoint_files,
            "update_digest_recomputed_from_weights": False,
        },
        "limitations": [
            "The B3 CSV records contain weights_sha256 but not each serialized weight payload; this audit validates its format and provenance, not the digest against tensor bytes.",
            "These are scaled MLP runs, not full-scale or CNN FL evidence.",
            "No blockchain transaction or G5/G6 verification is exercised.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/w07_b3/w07_b3_demo_config.json")
    parser.add_argument("--summary-dir", type=Path, default=REPO_ROOT / "outputs/w07_b3/summary")
    parser.add_argument("--benchmark", type=Path, default=REPO_ROOT / "outputs/w07_c2_benchmark/benchmark_summary.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/c3/week07/w07_b3_weights_contract_audit.json")
    args = parser.parse_args(argv)

    try:
        report = audit_w07_b3_weights(
            config_path=args.config,
            summary_dir=args.summary_dir,
            benchmark_path=args.benchmark,
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"W07-C3 contract audit failed: {error}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: audited {report['scope']['accepted_client_updates']} G4 updates -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
