"""Generate SGOD-P3-W08-A3 metric specification, Security Test Matrix CSV/JSON, and SHA256SUMS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w08_a3.security_metrics import (  # noqa: E402
    DEFAULT_THRESHOLD_POLICY,
    REQUIRED_MATRIX_COLUMNS,
    SECURITY_METRIC_DEFINITIONS,
    audit_matrix_contract_coverage,
    build_default_security_test_matrix,
    validate_security_test_matrix,
)


def _write_json_lf(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _write_csv_lf(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_w08_a3_outputs(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Export W08-A3 metric catalog, Security Test Matrix, template result JSON, and SHA256SUMS.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix_rows = build_default_security_test_matrix()
    validation_summary = validate_security_test_matrix(matrix_rows)
    coverage_audit = audit_matrix_contract_coverage(matrix_rows)

    metric_spec_payload = {
        "task_id": "SGOD-P3-W08-A3",
        "owner": "A3",
        "status": "DEFINITION_AND_MATRIX_READY_PENDING_W08_A1_A4",
        "threshold_policy": DEFAULT_THRESHOLD_POLICY,
        "notes": "Acceptance thresholds and empirical GD3 attack logs remain PENDING until W08-A1, W08-A4, C2/C3 CFG-B runs, and Mentor confirmation.",
        "metrics": list(SECURITY_METRIC_DEFINITIONS),
    }

    matrix_payload = {
        "task_id": "SGOD-P3-W08-A3",
        "schema_columns": list(REQUIRED_MATRIX_COLUMNS),
        "validation": validation_summary,
        "contract_coverage_audit": coverage_audit,
        "cases": matrix_rows,
    }

    evaluation_template_payload = {
        "task_id": "SGOD-P3-W08-A3",
        "evaluation_status": "PENDING_GD3_EXECUTION",
        "observation_type": "none_executed_definition_only",
        "dependencies_pending": [
            "W08-A1 Threat Model & poisoning fractions",
            "W08-A4 Weight tampering / replay / poisoning attack scripts",
            "C2/C3 CFG-B Blockchain verification & telemetry runs",
            "Mentor approval of PASS/FAIL acceptance thresholds",
        ],
        "metrics": {
            "hmdr": {"value": None, "status": "PENDING_W08_A4_AND_C3"},
            "frr": {"value": None, "status": "PENDING_W08_CFG_B"},
            "rrr": {"value": None, "status": "PENDING_W08_A4_AND_C3"},
            "delta_macro_f1_poison": {"value": None, "status": "PENDING_W08_A1_A4"},
            "delta_fnr_poison": {"value": None, "status": "PENDING_W08_A1_A4"},
            "overhead_cfg_b_vs_cfg_a": {"value": None, "status": "PENDING_CFG_A_AND_CFG_B_LOGS"},
        },
    }

    spec_json_path = out_dir / "security_metrics_spec.json"
    matrix_json_path = out_dir / "security_test_matrix.json"
    matrix_csv_path = out_dir / "security_test_matrix.csv"
    template_json_path = out_dir / "security_eval_status.json"

    _write_json_lf(spec_json_path, metric_spec_payload)
    _write_json_lf(matrix_json_path, matrix_payload)
    _write_csv_lf(matrix_csv_path, REQUIRED_MATRIX_COLUMNS, matrix_rows)
    _write_json_lf(template_json_path, evaluation_template_payload)

    files_to_hash = [
        repo_root / "docs" / "w08_a3" / "README.md",
        repo_root / "reports" / "a3" / "week08" / "A3_W08_Security_Metrics_and_Test_Matrix.md",
        repo_root / "src" / "w08_a3" / "__init__.py",
        repo_root / "src" / "w08_a3" / "security_metrics.py",
        repo_root / "scripts" / "w08_a3" / "generate_w08_a3_artifacts.py",
        repo_root / "tests" / "w08_a3" / "__init__.py",
        repo_root / "tests" / "w08_a3" / "test_w08_a3_security_metrics.py",
        spec_json_path,
        matrix_json_path,
        matrix_csv_path,
        template_json_path,
    ]
    sha_lines: list[str] = []
    for fpath in sorted(files_to_hash, key=lambda p: p.relative_to(repo_root).as_posix()):
        if fpath.is_file():
            rel = fpath.relative_to(repo_root).as_posix()
            sha_lines.append(f"{_compute_sha256(fpath)}  {rel}")

    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "matrix_cases": validation_summary["total_cases"],
        "checksum_entries": len(sha_lines),
        "out_dir": out_dir.relative_to(repo_root).as_posix() if out_dir.is_relative_to(repo_root) else out_dir.name,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SGOD-P3-W08-A3 metric spec and Security Test Matrix.")
    parser.add_argument("--repo-root", type=Path, default=_PKG_ROOT)
    parser.add_argument("--out-dir", type=Path, default=_PKG_ROOT / "results" / "w08_a3")
    args = parser.parse_args(argv)
    summary = generate_w08_a3_outputs(args.repo_root.resolve(), args.out_dir.resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
