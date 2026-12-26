"""CLI runner for SGOD-P2-W07-A3 Phase 2 final metrics and FL convergence parser."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w07_a3.fl_convergence import run_w07_a3_pipeline  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W07-A3 Phase 2 summary & FL log parser.")
    parser.add_argument("--w05-results-dir", type=Path, default=_PKG_ROOT / "results" / "w05_a3")
    parser.add_argument("--w06-results-dir", type=Path, default=_PKG_ROOT / "results" / "w06_a3")
    parser.add_argument("--fl-logs-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=_PKG_ROOT / "results" / "w07_a3")
    args = parser.parse_args(argv)

    summary = run_w07_a3_pipeline(
        args.w05_results_dir.resolve(),
        args.w06_results_dir.resolve() if args.w06_results_dir else None,
        args.fl_logs_dir.resolve() if args.fl_logs_dir else None,
        args.out_dir.resolve(),
        repo_root=_PKG_ROOT,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
