"""W07-B3: Multi-round FL stability validation and config/checkpoint/plot exporter."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_run_stability(
    run_dir: Path,
    *,
    max_failed_rounds: int = 0,
    min_accepted_clients: int = 5,
    min_best_macro_f1: float = 0.95,
    max_best_fpr: float = 0.02,
    require_checkpoint: bool = True,
) -> dict[str, Any]:
    """Validate stability gates for a completed multi-round FL run directory."""
    round_csv = run_dir / "round_metrics.csv"
    best_json = run_dir / "best_round.json"
    ckpt_pt = run_dir / "best_global_state.pt"

    if not round_csv.is_file() or not best_json.is_file():
        raise FileNotFoundError(f"Missing round_metrics.csv or best_round.json in {run_dir}")

    with round_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    fl_rows = [r for r in rows if int(r["round"]) > 0]
    failed_rounds = sum(1 for r in fl_rows if str(r.get("status", "")) != "completed")
    min_accepted = min((int(r["accepted_clients"]) for r in fl_rows if r.get("accepted_clients")), default=0)

    best_info = json.loads(best_json.read_text(encoding="utf-8"))
    best_f1 = float(best_info["val_macro_f1"])
    best_round = int(best_info["best_round"])

    best_row = next((r for r in fl_rows if int(r["round"]) == best_round), None)
    best_fpr = float(best_row["val_false_positive_rate"]) if best_row else 1.0

    ckpt_exists = ckpt_pt.is_file()
    ckpt_sha256 = sha256_file(ckpt_pt) if ckpt_exists else None

    checks = {
        "failed_rounds_ok": failed_rounds <= max_failed_rounds,
        "accepted_clients_ok": min_accepted >= min_accepted_clients,
        "macro_f1_ok": best_f1 >= min_best_macro_f1,
        "fpr_ok": best_fpr <= max_best_fpr,
        "checkpoint_ok": ckpt_exists if require_checkpoint else True,
    }

    return {
        "run_dir": str(run_dir.name),
        "stable": all(checks.values()),
        "checks": checks,
        "rounds_completed": len(fl_rows),
        "failed_rounds": failed_rounds,
        "min_accepted_clients": min_accepted,
        "best_round": best_round,
        "best_val_macro_f1": round(best_f1, 6),
        "best_val_loss": round(float(best_info.get("val_loss", 0.0)), 6),
        "best_val_fpr": round(best_fpr, 6),
        "checkpoint_exists": ckpt_exists,
        "checkpoint_sha256": ckpt_sha256,
    }


def export_checkpoint_manifest(
    stability_results: list[dict[str, Any]],
    config_payload: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Export config snapshot, stability report, and checkpoint SHA-256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_out = out_dir / "exported_config_snapshot.json"
    cfg_out.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    stab_out = out_dir / "stability_report.json"
    stab_payload = {
        "all_stable": all(r["stable"] for r in stability_results),
        "num_runs": len(stability_results),
        "runs": stability_results,
    }
    stab_out.write_text(json.dumps(stab_payload, indent=2) + "\n", encoding="utf-8")

    ckpt_out = out_dir / "checkpoint_manifest.json"
    manifest = [
        {
            "run": r["run_dir"],
            "best_round": r["best_round"],
            "val_macro_f1": r["best_val_macro_f1"],
            "val_loss": r["best_val_loss"],
            "checkpoint_sha256": r["checkpoint_sha256"],
        }
        for r in stability_results
    ]
    ckpt_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "config_snapshot": cfg_out,
        "stability_report": stab_out,
        "checkpoint_manifest": ckpt_out,
    }
