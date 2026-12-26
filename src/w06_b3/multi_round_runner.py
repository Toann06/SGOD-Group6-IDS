"""Helpers for orchestrating and validating SGOD-P2-W06-B3 multi-round FL runs."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SCENARIOS = (
    "iid_K5_seed42",
    "label_K5_a0.5_nsiid_seed42",
)

ALL_SCALED_SCENARIOS = (
    "iid_K5_seed42",
    "label_K5_a0.5_nsiid_seed42",
    "label_K5_a0.5_seed42",
    "label_K5_a0.1_nsiid_seed42",
)


@dataclass(frozen=True)
class RunSpec:
    """Single FL multi-round experiment specification."""

    scenario: str
    seed: int
    out_dir: Path
    rounds: int | None = None
    scaled_subsample: bool = False
    eval_clients: bool = False
    final_test: bool = False
    max_train_batches: int | None = None
    eval_max_rows: int | None = None


def build_fl_command(
    python_exe: str | Path,
    repo_root: Path,
    export_root: Path,
    spec: RunSpec,
    checkpoint: Path | None = None,
) -> list[str]:
    """Construct the subprocess command for scripts/w06_run_fl_rounds.py."""
    script_path = repo_root / "scripts" / "w06_run_fl_rounds.py"
    cmd = [
        str(python_exe),
        str(script_path),
        "--scenario",
        spec.scenario,
        "--export-root",
        str(export_root),
        "--seed",
        str(spec.seed),
        "--out-dir",
        str(spec.out_dir),
    ]
    if checkpoint is not None:
        cmd.extend(["--checkpoint", str(checkpoint)])
    if spec.rounds is not None:
        cmd.extend(["--rounds", str(spec.rounds)])
    if spec.scaled_subsample:
        cmd.append("--scaled-subsample")
    if spec.eval_clients:
        cmd.append("--eval-clients")
    if spec.final_test:
        cmd.append("--final-test")
    if spec.max_train_batches is not None:
        cmd.extend(["--max-train-batches", str(spec.max_train_batches)])
    if spec.eval_max_rows is not None:
        cmd.extend(["--eval-max-rows", str(spec.eval_max_rows)])
    return cmd


def select_best_round(round_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick best completed round by highest val_macro_f1, breaking ties by lowest val_loss."""
    completed = [r for r in round_rows if str(r.get("status", "")) == "completed"]
    if not completed:
        return None
    return max(
        completed,
        key=lambda r: (
            round(float(r["val_macro_f1"]), 12),
            -float(r["val_loss"]),
        ),
    )


def verify_run_outputs(out_dir: Path) -> dict[str, Any]:
    """Verify that expected W06-B3 artifacts were produced and contain valid rows."""
    required_files = ("run_config.json", "round_metrics.csv", "client_round_metrics.csv", "best_round.json")
    missing = [name for name in required_files if not (out_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing W06-B3 outputs in {out_dir}: {missing}")

    with (out_dir / "round_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        round_rows = list(csv.DictReader(f))
    with (out_dir / "client_round_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        client_rows = list(csv.DictReader(f))

    best_info = json.loads((out_dir / "best_round.json").read_text(encoding="utf-8"))
    return {
        "out_dir": str(out_dir),
        "num_round_rows": len(round_rows),
        "num_client_rows": len(client_rows),
        "best_round": best_info.get("best_round"),
        "best_val_macro_f1": best_info.get("val_macro_f1"),
    }


def execute_run(
    repo_root: Path,
    export_root: Path,
    spec: RunSpec,
    python_exe: str | Path = sys.executable,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Execute one W06-B3 FL run inside repo_root and validate outputs."""
    cmd = build_fl_command(
        python_exe=python_exe,
        repo_root=repo_root,
        export_root=export_root,
        spec=spec,
        checkpoint=checkpoint,
    )
    subprocess.run(cmd, cwd=str(repo_root), check=True)
    return verify_run_outputs(spec.out_dir)
