"""CLI for SGOD-P2-W04-B2 FL partition validation and client distribution analysis.

Exit codes:
  0: Validation overall_status is PASS or WARNING
  1: Validation overall_status is FAIL
  2: Validation overall_status is NOT_VERIFIABLE (e.g., missing membership evidence)
  3: Input / configuration error (invalid arguments, missing files, malformed JSON)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from src.federated.contracts import (
    DataAdapter,
    MembershipEvidence,
    PartitionContract,
    ValidationStatus,
)
from src.federated.mock_fixtures import build_clean_mock_scenario
from src.federated.packed_validator import validate_b1_packed_scenario
from src.federated.partition_leakage_audit import run_partition_leakage_audit

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_NOT_VERIFIABLE = 2
EXIT_INPUT_ERROR = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.federated.cli",
        description=(
            "SGOD-P2-W04-B2: Validate FL client partitions for split leakage "
            "(train/val/test/purged/excluded) and compute client distributions.\n\n"
            "Exit codes:\n"
            "  0 = PASS or WARNING\n"
            "  1 = FAIL\n"
            "  2 = NOT_VERIFIABLE (missing or incomplete membership evidence)\n"
            "  3 = Input or configuration error"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "real"),
        default="mock",
        help="Execution mode: 'mock' runs deterministic synthetic fixtures; 'real' validates external files.",
    )
    parser.add_argument(
        "--partition-file",
        type=Path,
        default=None,
        help="Path to partition JSON file (required in --mode real unless --b1-scenario-dir is set).",
    )
    parser.add_argument(
        "--b1-scenario-dir",
        type=Path,
        default=None,
        help="Path to W04-B1 scenario directory containing partition_map.json and client_*.npy.",
    )
    parser.add_argument(
        "--membership-file",
        type=Path,
        default=None,
        help="Path to split membership evidence JSON, CSV, or B1 index.npz (if omitted in real mode, returns NOT_VERIFIABLE).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where JSON, CSV, Markdown, and SVG artifacts are written (default: results/federated/week04/mock for mock, results/federated/week04/real for real).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for --mode mock (default: 42).",
    )
    parser.add_argument(
        "--allow-overlap",
        action="store_true",
        help="Allow cross-client observation overlap per PartitionContract.",
    )
    parser.add_argument(
        "--allow-partial-coverage",
        action="store_true",
        help="Allow partial train set coverage per PartitionContract.",
    )
    parser.add_argument(
        "--allow-empty-client",
        action="store_true",
        help="Allow empty client partitions (emits WARNING instead of FAIL).",
    )
    parser.add_argument(
        "--dataset-version",
        default="v1",
        help="Expected dataset_version (default: v1).",
    )
    parser.add_argument(
        "--schema-version",
        default="v1",
        help="Expected schema_version (default: v1).",
    )
    parser.add_argument(
        "--expected-dataset-hash",
        default=None,
        help="Optional expected dataset_identity_hash to verify against metadata.",
    )
    parser.add_argument(
        "--no-require-checksums",
        action="store_true",
        help="Do not fail if checksums.sha256 is absent (for legacy B1 v1.0.0 compatibility).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = (
            Path("results/federated/week04/mock")
            if args.mode == "mock"
            else Path("results/federated/week04/real")
        )

    try:
        if args.mode == "mock":
            bundle, evidence, base_contract = build_clean_mock_scenario(seed=args.seed)
            contract = PartitionContract(
                expected_dataset_version=args.dataset_version,
                expected_schema_version=args.schema_version,
                expected_dataset_identity_hash=base_contract.expected_dataset_identity_hash,
                allow_cross_client_overlap=args.allow_overlap,
                require_full_train_coverage=not args.allow_partial_coverage,
                allow_empty_client=args.allow_empty_client,
                data_source_type="MOCK",
                partition_strategy=bundle.partition_strategy,
            )
            result = run_partition_leakage_audit(
                bundle=bundle,
                evidence=evidence,
                contract=contract,
                output_dir=args.output_dir,
            )
        else:
            if args.b1_scenario_dir is not None:
                if not args.b1_scenario_dir.is_dir():
                    print(
                        f"ERROR: B1 scenario directory not found: {args.b1_scenario_dir}",
                        file=sys.stderr,
                    )
                    return EXIT_INPUT_ERROR
                if args.membership_file is not None and not args.membership_file.exists():
                    print(
                        f"ERROR: Membership file not found: {args.membership_file}",
                        file=sys.stderr,
                    )
                    return EXIT_INPUT_ERROR
                idx_npz = (
                    args.membership_file
                    if args.membership_file is not None
                    and args.membership_file.suffix.lower() == ".npz"
                    else None
                )
                contract = PartitionContract(
                    expected_dataset_version=args.dataset_version,
                    expected_schema_version=args.schema_version,
                    expected_dataset_identity_hash=args.expected_dataset_hash,
                    allow_cross_client_overlap=args.allow_overlap,
                    require_full_train_coverage=not args.allow_partial_coverage,
                    allow_empty_client=args.allow_empty_client,
                    data_source_type="REAL",
                )
                result = validate_b1_packed_scenario(
                    scenario_dir=args.b1_scenario_dir,
                    index_npz_path=idx_npz,
                    contract=contract,
                    output_dir=args.output_dir,
                    require_checksums=not args.no_require_checksums,
                )
            else:
                if args.partition_file is None:
                    print(
                        "ERROR: --partition-file or --b1-scenario-dir is required when --mode real is selected.",
                        file=sys.stderr,
                    )
                    return EXIT_INPUT_ERROR
                if not args.partition_file.exists():
                    print(
                        f"ERROR: Partition file not found: {args.partition_file}",
                        file=sys.stderr,
                    )
                    return EXIT_INPUT_ERROR
                bundle = DataAdapter.load_partition_bundle(args.partition_file)

                evidence: Optional[MembershipEvidence] = None
                if args.membership_file is not None:
                    if not args.membership_file.exists():
                        print(
                            f"ERROR: Membership file not found: {args.membership_file}",
                            file=sys.stderr,
                        )
                        return EXIT_INPUT_ERROR
                    if args.membership_file.suffix.lower() == ".npz":
                        evidence = DataAdapter.load_b1_index_npz(args.membership_file)
                    else:
                        evidence = DataAdapter.load_membership_evidence(args.membership_file)

                contract = PartitionContract(
                    expected_dataset_version=args.dataset_version,
                    expected_schema_version=args.schema_version,
                    expected_dataset_identity_hash=args.expected_dataset_hash,
                    allow_cross_client_overlap=args.allow_overlap,
                    require_full_train_coverage=not args.allow_partial_coverage,
                    allow_empty_client=args.allow_empty_client,
                    data_source_type="REAL",
                    partition_strategy=bundle.partition_strategy,
                )
                result = run_partition_leakage_audit(
                    bundle=bundle,
                    evidence=evidence,
                    contract=contract,
                    output_dir=args.output_dir,
                )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    overall = result["validation_report"].overall_status
    print(
        f"[{contract.data_source_type}] overall_status={overall} | "
        f"clients={result['validation_report'].client_count} | "
        f"rows={result['validation_report'].total_partition_rows} | "
        f"output_dir={args.output_dir}"
    )

    if overall == ValidationStatus.FAIL.value:
        return EXIT_FAIL
    if overall == ValidationStatus.NOT_VERIFIABLE.value:
        return EXIT_NOT_VERIFIABLE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
