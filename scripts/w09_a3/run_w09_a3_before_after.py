"""CLI runner for SGOD-P3-W09-A3 Before-After Metrics Pipeline.

Purpose:
    Validate W09-A2 FL integrity artifacts, compute Axis 1 (within-round Before/After)
    and Axis 2 (counterfactual Before/After defense intervention) metrics plus audit-log
    HMDR/FRR/RRR KPIs, export CSV/JSON/PNG figures/Markdown analysis, and refresh
    `results/w09_a3/SHA256SUMS.txt`.

Usage:
    # From repo root when W09-A2 artifacts exist on branch/root:
    python scripts/w09_a3/run_w09_a3_before_after.py --w09-a2-root <path_to_w09_a2_root> --out-root .

Exit codes:
    0: Pipeline completed and SHA256SUMS.txt verified/generated.
    2: Missing upstream W09-A2 artifacts or incomplete W09-A3 outputs.
    3: Schema, comparability, or metric integrity validation error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _ensure_package_root_on_path() -> None:
    root_str = str(_PACKAGE_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


FIGURE_PATHS = (
    "results/w09_a3/figures/fig1_w09_a3_before_after_macro_f1_by_scenario.png",
    "results/w09_a3/figures/fig2_w09_a3_defense_counterfactual_rescue.png",
    "results/w09_a3/figures/fig3_w09_a3_security_gate_rates_and_per_class_fnr.png",
)
GENERATED_PATHS = (
    "results/w09_a3/w09_a3_within_round_before_after.csv",
    "results/w09_a3/w09_a3_defense_counterfactual_pairs.csv",
    "results/w09_a3/w09_a3_before_after_summary.json",
    *FIGURE_PATHS,
    "reports/a3/week09/W09_A3_BEFORE_AFTER_ANALYSIS.md",
)
DELIVERY_PATHS = (
    "src/w09_a3/__init__.py",
    "src/w09_a3/before_after_metrics.py",
    "src/w09_a3/visualization.py",
    "src/w09_a3/reporting.py",
    "scripts/w09_a3/__init__.py",
    "scripts/w09_a3/run_w09_a3_before_after.py",
    "tests/w09_a3/__init__.py",
    "tests/w09_a3/test_w09_a3_before_after_metrics.py",
    "docs/w09_a3/README.md",
    "docs/w09_a3/W09_A3_METRICS_SPEC.md",
    "docs/w09_a3/W09_A3_CHANGELOG.md",
    "docs/w09_a3/W09_A3_COMPATIBILITY_REPORT.md",
    *GENERATED_PATHS,
    "reports/a3/week09/W09_A3_IMPLEMENTATION_REPORT.md",
    "reports/a3/week09/W09_A3_TEST_REPORT.md",
    "reports/a3/week09/W09_A3_EVIDENCE_INDEX.md",
    "reports/a3/week09/W09_A3_REVIEWER_HANDOVER_CHECKLIST.md",
)


def build_tracked_paths(out_root: Path) -> list[str]:
    """Allow an output-only directory, but require all 23 files in a checkout."""
    extras = set(DELIVERY_PATHS) - set(GENERATED_PATHS)
    full = any((out_root / rel).is_file() for rel in extras)
    required = DELIVERY_PATHS if full else GENERATED_PATHS
    missing = [rel for rel in required if not (out_root / rel).is_file()]
    if missing:
        raise MissingOutputsError(f"MISSING_W09_A3_OUTPUTS: {missing}")
    return list(required)


class MissingOutputsError(FileNotFoundError):
    """A required file was missing when generating the manifest."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute SGOD-P3-W09-A3 before-after metrics, defense counterfactuals, charts, and SHA256SUMS."
    )
    parser.add_argument(
        "--w09-a2-root",
        type=Path,
        default=Path("."),
        help="Root directory containing results/w09_a2/{w09_a2_fl_integrity_matrix.csv,w09_a2_fl_integrity_summary.json,w09_a2_verify_audit_log.jsonl}.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("."),
        help="Output repository root where results/w09_a3 and reports/a3/week09 are written.",
    )
    parser.add_argument(
        "--refresh-checksums-only",
        action="store_true",
        help="Require all seven generated outputs, or all 23 files for a full submission.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _ensure_package_root_on_path()
    from src.w09_a3.before_after_metrics import (
        ComparabilityError,
        MissingUpstreamDependencyError,
        NonFiniteMetricError,
        SchemaValidationError,
    )
    from src.w09_a3.reporting import run_w09_a3_pipeline, write_sha256sums

    args = parse_args(argv)
    w09_a2_root = args.w09_a2_root.resolve()
    out_root = args.out_root.resolve()

    try:
        if not args.refresh_checksums_only:
            payload = run_w09_a3_pipeline(w09_a2_root=w09_a2_root, out_root=out_root)
        tracked = build_tracked_paths(out_root)
        hashes = write_sha256sums(out_root, tracked, out_root / "results" / "w09_a3" / "SHA256SUMS.txt")
        if args.refresh_checksums_only:
            print(f"SGOD-P3-W09-A3 checksums refreshed: {len(hashes)} files.")
            return 0
    except MissingOutputsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except MissingUpstreamDependencyError as exc:
        print(f"PENDING_UPSTREAM_DEPENDENCY: {exc}", file=sys.stderr)
        return 2
    except (SchemaValidationError, NonFiniteMetricError, ComparabilityError, ValueError, TypeError) as exc:
        print(f"VALIDATION_ERROR: {exc}", file=sys.stderr)
        return 3

    hf = payload["headline_findings"]
    print(
        f"SGOD-P3-W09-A3 OK: {hf['total_runs_evaluated']} runs, "
        f"{hf['total_counterfactual_pairs']} counterfactual pairs, "
        f"{hf['total_audit_events_verified']} audit events, "
        f"{len(hashes)} SHA256SUMS entries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
