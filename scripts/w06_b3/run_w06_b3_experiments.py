"""CLI wrapper for running SGOD-P2-W06-B3 multi-round FL experiments & summaries."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.w06_b3.multi_round_runner import (  # noqa: E402
    ALL_SCALED_SCENARIOS,
    DEFAULT_SCENARIOS,
    RunSpec,
    execute_run,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SGOD-P2-W06-B3 multi-round FL experiments.")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Path to SGOD-Group6-IDS repository")
    p.add_argument("--export-root", type=Path, required=True, help="Path to B1 export root (full or scaled)")
    p.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    p.add_argument("--all-scaled", action="store_true", help="Run all 4 scaled scenarios")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--scaled-subsample", action="store_true")
    p.add_argument("--eval-clients", action="store_true")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--eval-max-rows", type=int, default=None)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs" / "w06_b3" / "runs")
    p.add_argument("--summary-dir", type=Path, default=REPO_ROOT / "outputs" / "w06_b3" / "summary")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    scenarios = list(ALL_SCALED_SCENARIOS) if args.all_scaled else list(args.scenarios)

    run_dirs: list[Path] = []
    results: list[dict[str, object]] = []
    for scenario in scenarios:
        for seed in args.seeds:
            out_dir = args.output_root / f"{scenario}_s{seed}"
            spec = RunSpec(
                scenario=scenario,
                seed=seed,
                out_dir=out_dir,
                rounds=args.rounds,
                scaled_subsample=args.scaled_subsample,
                eval_clients=args.eval_clients,
                final_test=args.final_test,
                max_train_batches=args.max_train_batches,
                eval_max_rows=args.eval_max_rows,
            )
            res = execute_run(
                repo_root=args.repo_root,
                export_root=args.export_root,
                spec=spec,
                python_exe=sys.executable,
            )
            results.append(res)
            run_dirs.append(out_dir)

    summarize_script = args.repo_root / "scripts" / "w06_summarize_fl.py"
    if summarize_script.is_file() and run_dirs:
        cmd = [sys.executable, str(summarize_script), *[str(d) for d in run_dirs], "--out", str(args.summary_dir)]
        subprocess.run(cmd, cwd=str(args.repo_root), check=True)

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "batch_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"W06-B3 completed {len(results)} run(s). Summary -> {args.summary_dir}")


if __name__ == "__main__":
    main()
