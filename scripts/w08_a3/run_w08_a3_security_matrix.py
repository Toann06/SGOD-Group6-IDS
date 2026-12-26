"""CLI runner for SGOD-P3-W08-A3 Security Deviation Metrics and Test Matrix."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from src.w08_a3.security_test_matrix import run_w08_a3_pipeline, write_sha256sums  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute W08-A3 security deviation metrics, 18-case test matrix, charts, and report."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Path to SGOD-Group6-IDS repository root containing results/w08_a2 artifacts.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("."),
        help="Output root directory where results/w08_a3 and reports/a3/week08 will be written.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    out_root = args.out_root.resolve()

    summary = run_w08_a3_pipeline(repo_root=repo_root, out_root=out_root)

    tracked = [
        "src/w08_a3/__init__.py",
        "src/w08_a3/security_test_matrix.py",
        "scripts/w08_a3/run_w08_a3_security_matrix.py",
        "tests/w08_a3/__init__.py",
        "tests/w08_a3/test_w08_a3_security_matrix.py",
        "results/w08_a3/w08_a3_security_metrics_summary.csv",
        "results/w08_a3/w08_a3_security_test_matrix.csv",
        "results/w08_a3/w08_a3_security_matrix_report.json",
        "reports/a3/week08/A3_W08_Security_Metrics_and_Test_Matrix.md",
        *summary["figures"],
    ]
    existing_tracked = [rel for rel in tracked if (out_root / rel).is_file()]
    sha_path = out_root / "results/w08_a3/SHA256SUMS.txt"
    hashes = write_sha256sums(out_root=out_root, tracked_rel_paths=existing_tracked, sha_path=sha_path)

    print(
        f"SGOD-P3-W08-A3 complete: {len(summary['security_test_matrix'])} cases, "
        f"{len(summary['figures'])} figures, {len(hashes)} SHA256SUMS entries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
