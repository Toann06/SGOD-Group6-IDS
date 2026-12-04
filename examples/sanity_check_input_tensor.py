"""CLI entrypoint for SGOD A2 Input Tensor Sanity Check (REQ-01).

Usage examples:
    python examples/sanity_check_input_tensor.py
    python examples/sanity_check_input_tensor.py --real-data-dir data/
    python examples/sanity_check_input_tensor.py --verify-npz artifacts/sanity_check_v1.1/mock_0_1_0_multiclass_tensors.npz --profile mock_10
    python examples/sanity_check_input_tensor.py --check-reproducibility
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.a2_input_spec.sanity_check import (
    format_sanity_report_text,
    run_full_sanity_check_suite,
    run_reproducibility_check,
    verify_saved_npz_artifact,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SGOD A2 Input Tensor Sanity Check against pipelines and artifacts."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "sanity_check",
        help="Directory to write JSON summary and log evidence.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ROOT / "artifacts" / "sanity_check_v1.1",
        help="Directory to save new versioned sanity tensor artifacts (.npz + .meta.json).",
    )
    parser.add_argument(
        "--real-data-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory to check for real raw HCRL dataset files (emits SKIP if absent).",
    )
    parser.add_argument(
        "--b1-fixture-dir",
        type=Path,
        default=None,
        help="Optional directory with B1 normalized fixture CSVs (defaults to sibling B1 repo or bundled tests/fixtures/b1_preprocess_fixture).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed used for mock data generation and splits.",
    )
    parser.add_argument(
        "--verify-npz",
        type=Path,
        default=None,
        help="Optional path to an existing .npz tensor bundle to verify directly.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["mock_10", "hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22"],
        help="Feature profile used with --verify-npz (default: mock_10) or --c1-c2-output (auto-detects G1 vs G2 if omitted).",
    )
    parser.add_argument(
        "--task-mode",
        type=str,
        default=None,
        choices=["binary", "multiclass"],
        help="Explicit label task mode for --verify-npz / --c1-c2-output when metadata omits it.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Explicit class count (>= 2) for --verify-npz / --c1-c2-output label bounds.",
    )
    parser.add_argument(
        "--payload-encoding",
        type=str,
        default="auto",
        choices=["auto", "hex", "decimal"],
        help="Payload byte encoding when verifying G1 normalized CSV via --c1-c2-output.",
    )
    parser.add_argument(
        "--allow-no-meta",
        action="store_true",
        help="Allow verifying an external .npz (e.g., from C2) without a sidecar .meta.json file.",
    )
    parser.add_argument(
        "--c1-c2-output",
        type=Path,
        default=None,
        help=(
            "Optional Group C (C1->C2) pipeline output file (.npz/.csv/.parquet) or directory "
            "containing X.npy + y.npy to sanity check (INP-08 / IR-07)."
        ),
    )
    parser.add_argument(
        "--check-reproducibility",
        action="store_true",
        help="Run two full Sanity Check executions with identical seed/config and compare results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seed < 0:
        print(f"[FAIL] CLI_INVALID_SEED - --seed must be >= 0, got {args.seed}.", file=sys.stderr)
        return 1
    if args.num_classes is not None and args.num_classes < 2:
        print(f"[FAIL] CLI_INVALID_NUM_CLASSES - --num-classes must be >= 2, got {args.num_classes}.", file=sys.stderr)
        return 1
    if args.verify_npz is not None:
        prof = args.profile or "mock_10"
        explicit_n_cls = args.num_classes
        if explicit_n_cls is None and args.task_mode is not None:
            explicit_n_cls = (6 if prof == "mock_10" else 5) if args.task_mode == "multiclass" else 2
        try:
            report = verify_saved_npz_artifact(
                args.verify_npz,
                expected_profile=prof,
                require_metadata=not args.allow_no_meta,
                default_num_classes=explicit_n_cls,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[FAIL] NPZ_VERIFY_INPUT_ERROR - {exc}", file=sys.stderr)
            return 1
        print(format_sanity_report_text(report), end="")
        return report.exit_code

    if args.check_reproducibility:
        repro = run_reproducibility_check(
            repo_root=ROOT,
            real_data_dir=args.real_data_dir,
            seed=args.seed,
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        repro_path = out_dir / "reproducibility_comparison.json"
        repro_path.write_text(json.dumps(repro, indent=2), encoding="utf-8")
        print(json.dumps(repro, indent=2))
        return 0 if repro["reproducible"] else 1

    if args.c1_c2_output is not None and not (
        Path(args.c1_c2_output).is_file() or Path(args.c1_c2_output).is_dir()
    ):
        print(f"[FAIL] GROUP_C_INPUT_NOT_FOUND - {args.c1_c2_output}", file=sys.stderr)
        return 1

    report = run_full_sanity_check_suite(
        repo_root=ROOT,
        real_data_dir=args.real_data_dir,
        b1_fixture_dir=args.b1_fixture_dir,
        c1_c2_output_path=args.c1_c2_output,
        c1_c2_profile=args.profile,  # type: ignore[arg-type]
        c1_c2_task_mode=args.task_mode,  # type: ignore[arg-type]
        c1_c2_num_classes=args.num_classes,
        c1_c2_payload_encoding=args.payload_encoding,  # type: ignore[arg-type]
        save_artifacts_dir=args.artifacts_dir,
        save_logs_dir=args.output_dir,
        seed=args.seed,
    )
    print(format_sanity_report_text(report), end="")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
