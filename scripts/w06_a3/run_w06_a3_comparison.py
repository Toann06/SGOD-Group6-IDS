"""CLI runner for SGOD-P2-W06-A3 fair model comparison (MLPBaseline W5 vs 1D-CNN/LSTM W6)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w06_a3.model_comparison import run_w06_a3_pipeline  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W06-A3 fair model comparison.")
    parser.add_argument("--w05-a2-root", type=Path, default=_PKG_ROOT)
    parser.add_argument("--w06-a2-root", type=Path, default=_PKG_ROOT)
    parser.add_argument("--out-dir", type=Path, default=_PKG_ROOT / "results" / "w06_a3")
    args = parser.parse_args(argv)

    summary = run_w06_a3_pipeline(
        args.w05_a2_root.resolve(),
        args.w06_a2_root.resolve(),
        args.out_dir.resolve(),
        repo_root=_PKG_ROOT,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
