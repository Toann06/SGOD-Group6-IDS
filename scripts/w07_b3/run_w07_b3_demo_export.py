"""CLI script for SGOD-P2-W07-B3: run/validate multi-round FL stability and export config, checkpoints, plots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w07_b3.stability_exporter import (  # noqa: E402
    evaluate_run_stability,
    export_checkpoint_manifest,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SGOD-P2-W07-B3 FL stability runner & artifact exporter.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "w07_b3" / "w07_b3_demo_config.json")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p.add_argument("--export-root", type=Path, required=True, help="Path to B1 export root (full or scaled)")
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "outputs" / "w07_b3" / "runs")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "w07_b3" / "summary")
    p.add_argument("--scaled-subsample", action="store_true", default=True)
    p.add_argument("--skip-train", action="store_true", help="Only validate & summarize existing runs")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    fl = cfg["fl"]
    gates = cfg["stability_gates"]
    scenarios = cfg["demo_scenarios"]
    seed = int(fl["seed"])

    run_dirs: list[Path] = []
    for scenario in scenarios:
        out_run = args.runs_dir / f"{scenario}_s{seed}"
        run_dirs.append(out_run)
        if not args.skip_train:
            cmd = [
                sys.executable,
                str(args.repo_root / "scripts" / "w06_run_fl_rounds.py"),
                "--scenario",
                scenario,
                "--export-root",
                str(args.export_root),
                "--checkpoint",
                str(args.repo_root / cfg["checkpoint"]),
                "--rounds",
                str(fl["rounds"]),
                "--local-epochs",
                str(fl["local_epochs"]),
                "--batch-size",
                str(fl["batch_size"]),
                "--learning-rate",
                str(fl["learning_rate"]),
                "--min-fit-clients",
                str(fl["min_fit_clients"]),
                "--early-stopping-patience",
                str(fl["early_stopping_patience"]),
                "--seed",
                str(seed),
                "--init",
                str(fl["init"]),
                "--eval-clients",
                "--out-dir",
                str(out_run),
            ]
            if args.scaled_subsample:
                cmd.append("--scaled-subsample")
            subprocess.run(cmd, cwd=str(args.repo_root), check=True)

    sum_cmd = [
        sys.executable,
        str(args.repo_root / "scripts" / "w06_summarize_fl.py"),
        *[str(d) for d in run_dirs],
        "--out",
        str(args.out_dir),
    ]
    subprocess.run(sum_cmd, cwd=str(args.repo_root), check=True)

    stability_results = [
        evaluate_run_stability(
            d,
            max_failed_rounds=int(gates["max_failed_rounds"]),
            min_accepted_clients=int(gates["min_accepted_clients_per_round"]),
            min_best_macro_f1=float(gates["min_best_macro_f1"]),
            max_best_fpr=float(gates["max_best_fpr"]),
            require_checkpoint=not args.skip_train,
        )
        for d in run_dirs
    ]
    exported = export_checkpoint_manifest(stability_results, cfg, args.out_dir)

    for res in stability_results:
        print(
            f"[{res['run_dir']}] stable={res['stable']} "
            f"best_round={res['best_round']} macro_f1={res['best_val_macro_f1']} fpr={res['best_val_fpr']}"
        )
    print("Exported W07-B3 artifacts ->", {k: str(v.name) for k, v in exported.items()})


if __name__ == "__main__":
    main()
