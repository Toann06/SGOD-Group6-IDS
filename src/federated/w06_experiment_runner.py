"""W06-B2: Parameterized IID vs Non-IID FL experiment runner & bridge validator (REQ-05)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from models.w05_a2.mlp_model import verify_checkpoint
from src.federated.local_dataloader import LocalClientDataset

DEFAULT_CORE_SCENARIOS = (
    "iid_K5_seed42",
    "label_K5_a0.5_nsiid_seed42",
    "time_K5_seed42",
)
DEFAULT_PROFILES = ("b2_baseline_a_23", "b2_baseline_b_22")
DEFAULT_SEEDS = (42, 43, 44)


def build_experiment_matrix(
    *,
    scenarios: Sequence[str] = DEFAULT_CORE_SCENARIOS,
    profiles: Sequence[str] = DEFAULT_PROFILES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    experiment_config_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build parameterized W06 experiment matrix without finalizing pending mentor decisions."""
    locked_cfg: Optional[Mapping[str, Any]] = None
    if experiment_config_path is not None and Path(experiment_config_path).is_file():
        locked_cfg = json.loads(Path(experiment_config_path).read_text(encoding="utf-8"))

    runs: List[Dict[str, Any]] = []
    for sc in scenarios:
        for prof in profiles:
            for seed in seeds:
                runs.append({
                    "run_id": f"{sc}__{prof}__seed{seed}",
                    "scenario": sc,
                    "feature_profile": prof,
                    "seed": int(seed),
                    "task_mode": "multiclass",
                    "num_classes": 5,
                    "status": "CONFIGURED_PENDING_OFFICIAL_LOCK",
                })

    return {
        "matrix_version": "w06-b2-draft-v1",
        "experiment_config_ref": str(experiment_config_path) if experiment_config_path else None,
        "experiment_config_version": locked_cfg.get("version") if locked_cfg else None,
        "pending_decisions": ["D-02", "DEC-002", "DEC-003", "DEC-004", "DEC-007", "DEC-008", "DEC-009"],
        "total_planned_runs": len(runs),
        "runs": runs,
    }


def _extract_timestamps_from_b1_metadata(
    metadata_csv: Path,
    max_rows: int,
) -> tuple[np.ndarray, list[str]]:
    import csv

    timestamps: list[float] = []
    sources: list[str] = []
    with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            sources.append(str(row["source_file"]))
            if len(timestamps) >= max_rows:
                break
    return np.asarray(timestamps, dtype=np.float64), sources


def run_bounded_fl_smoke_on_scenario(
    *,
    scenario: str,
    b2_full_scenario_dir: Path | str,
    b1_materialized_scenario_dir: Path | str,
    checkpoint_pt: Path | str,
    checkpoint_meta: Optional[Path | str] = None,
    max_rows_per_client: int = 1024,
    local_epochs: int = 1,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a bounded 1-round FL smoke via src/integration/fl_e2e_bridge.py.

    Explicitly marked is_smoke_only=True; never represented as an official full-scale FL run.
    """
    try:
        from src.integration.fl_e2e_bridge import ClientStreamInput, run_fl_e2e_round
    except ImportError as exc:
        if "UTC" in str(exc):
            return {
                "is_smoke_only": True,
                "official_experiment": False,
                "scenario": scenario,
                "seed": seed,
                "status": "BLOCKED_UPSTREAM_PYTHON_VERSION",
                "error": str(exc),
                "blocker_source": "models/w04_a2/mlp_baseline.py:23 (datetime.UTC requires Python 3.11+)",
            }
        raise

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    b2_dir = Path(b2_full_scenario_dir)
    b1_dir = Path(b1_materialized_scenario_dir)
    _ = checkpoint_meta
    _, meta = verify_checkpoint(Path(checkpoint_pt), require_frozen=True)

    client_dirs = sorted([d for d in b2_dir.iterdir() if d.is_dir()])
    if len(client_dirs) != 5:
        raise ValueError(f"Expected 5 client dirs in {b2_dir}, found {len(client_dirs)}")

    client_inputs: List[ClientStreamInput] = []
    for idx, cdir in enumerate(client_dirs):
        ds = LocalClientDataset(cdir, task_mode="multiclass", verify_checksums=False)
        n = min(max_rows_per_client, len(ds))
        # Read first n rows sequentially without reshuffling to preserve causal order
        x_18 = np.asarray(ds._x[:n], dtype=np.float32).copy()  # type: ignore[index]
        y_arr = np.asarray(ds._y[:n], dtype=np.int64).copy()  # type: ignore[index]
        b1_meta_csv = b1_dir / f"client_{idx}" / "train" / "metadata.csv"
        ts, srcs = _extract_timestamps_from_b1_metadata(b1_meta_csv, n)
        if len(ts) != n:
            raise ValueError(f"{b1_meta_csv}: expected {n} metadata rows, got {len(ts)}")
        client_inputs.append(
            ClientStreamInput(
                client_id=ds.client_id,
                x_18=x_18,
                y=y_arr,
                timestamps=ts,
                source_files=srcs,
            )
        )

    bridge_res = run_fl_e2e_round(
        checkpoint_path=Path(checkpoint_pt),
        clients=client_inputs,
        task_id=f"w06_smoke_{scenario}_seed{seed}",
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=0.001,
        min_fit_clients=2,
        seed=seed,
    )
    rr = bridge_res["round_result"]
    return {
        "is_smoke_only": True,
        "official_experiment": False,
        "status": "PASS" if rr["status"] == "completed" else "FAIL",
        "scenario": scenario,
        "feature_profile": meta["feature_profile"],
        "seed": seed,
        "max_rows_per_client": max_rows_per_client,
        "accepted_clients": rr["accepted_clients"],
        "total_samples_trained": rr["total_samples"],
        "round_failed_count": rr["round_failed_count"],
        "rejected_updates": len(bridge_res["rejected_updates"]),
        "global_model_hash_before": bridge_res["global_model_hash_before"],
        "global_model_hash_after": bridge_res["global_model_hash_after"],
        "clients": bridge_res["clients"],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
