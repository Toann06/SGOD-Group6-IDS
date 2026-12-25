"""CLI runner for SGOD-P2-W07-A3 Phase 2 Final Metrics, Charts, and Report (v1.2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from src.w07_a3.phase2_metrics_summary import aggregate_phase2_metrics, write_sha256sums  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate Phase 2 metrics, generate charts, and render W07-A3 report."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Path to SGOD-Group6-IDS repository root containing upstream W06-A3/W07-A2/W06-B3 results.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("."),
        help="Output root directory where results/w07_a3 and reports/a3/week07 will be written.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_root = args.out_root.resolve()

    summary = aggregate_phase2_metrics(repo_root=repo_root, out_root=out_root)

    tracked = [
        "src/w07_a3/__init__.py",
        "src/w07_a3/phase2_metrics_summary.py",
        "scripts/w07_a3/run_w07_a3_phase2_metrics.py",
        "tests/w07_a3/__init__.py",
        "tests/w07_a3/test_w07_a3_phase2_metrics.py",
        "results/w07_a3/w07_a3_centralized_metrics_summary.csv",
        "results/w07_a3/w07_a3_demo_calibration_summary.csv",
        "results/w07_a3/w07_a3_demo_stress_summary.csv",
        "results/w07_a3/w07_a3_fl_scaled_convergence_summary.csv",
        "results/w07_a3/w07_a3_phase2_final_summary.json",
        "reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md",
        *summary["figures"],
    ]
    existing_tracked = [rel for rel in tracked if (out_root / rel).is_file()]
    sha_path = out_root / "results/w07_a3/SHA256SUMS.txt"
    hashes = write_sha256sums(out_root=out_root, tracked_rel_paths=existing_tracked, sha_path=sha_path)

    print(
        f"SGOD-P2-W07-A3 complete: {len(summary['centralized_comparison'])} centralized configs, "
        f"{len(summary['fl_scaled_prelim'])} scaled FL scenarios, "
        f"{len(summary['figures'])} figures, {len(hashes)} SHA256SUMS entries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
