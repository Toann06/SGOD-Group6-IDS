"""Partition leakage audit runner and report exporter (SGOD-P2-W04-B2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.federated.client_distribution import (
    analyze_client_distribution,
    export_distribution_artifacts,
)
from src.federated.contracts import (
    MembershipEvidence,
    PartitionBundle,
    PartitionContract,
)
from src.federated.partition_validator import (
    PartitionValidationReport,
    validate_partitions,
)

LEAKAGE_CHECK_IDS = {"PV04", "PV05", "PV06", "PV07", "PV08", "PV09", "PV10", "PV17", "PV19"}


def build_leakage_audit_payload(report: PartitionValidationReport) -> Dict[str, Any]:
    """Extract focused leakage audit summary from a full PartitionValidationReport."""
    leakage_checks = [c for c in report.checks if c.check_id in LEAKAGE_CHECK_IDS]
    statuses = {c.status for c in leakage_checks}
    if "FAIL" in statuses:
        leakage_status = "FAIL"
    elif "NOT_VERIFIABLE" in statuses:
        leakage_status = "NOT_VERIFIABLE"
    elif "WARNING" in statuses:
        leakage_status = "WARNING"
    else:
        leakage_status = "PASS"

    return {
        "task_id": report.task_id,
        "data_source_type": report.data_source_type,
        "partition_strategy": report.partition_strategy,
        "leakage_audit_status": leakage_status,
        "timestamp_utc": report.timestamp_utc,
        "verification_scope": {
            "identity_basis": "(source_file, source_line)",
            "payload_hash_alone_used": False,
            "evidence_source": report.provenance.get("evidence_source"),
        },
        "checks": [
            {
                "check_id": c.check_id,
                "name": c.name,
                "status": c.status,
                "detail": c.detail,
                "evidence": c.evidence,
            }
            for c in leakage_checks
        ],
    }


def render_validation_markdown(
    report: PartitionValidationReport,
    leakage_payload: Dict[str, Any],
) -> str:
    """Render human-readable Markdown report for partition validation and leakage."""
    lines = [
        f"# Partition Validation Report [{report.data_source_type}]",
        "",
        f"- **Task ID:** `{report.task_id}`",
        f"- **Overall Status:** `{report.overall_status}`",
        f"- **Leakage Audit Status:** `{leakage_payload['leakage_audit_status']}`",
        f"- **Partition Strategy:** `{report.partition_strategy}`",
        f"- **Dataset / Schema:** `{report.dataset_version}` / `{report.schema_version}`",
        f"- **Clients:** {report.client_count} | **Total Rows:** {report.total_partition_rows} | **Unique Observations:** {report.unique_observation_count}",
        f"- **Evidence Source:** `{report.provenance.get('evidence_source')}`",
        "",
        "## Validation Checks",
        "",
        "| ID | Check | Status | Detail |",
        "|---|---|---|---|",
    ]
    for c in report.checks:
        lines.append(f"| `{c.check_id}` | `{c.name}` | `{c.status}` | {c.detail} |")
    lines.append("")
    return "\n".join(lines)


def run_partition_leakage_audit(
    bundle: PartitionBundle,
    evidence: Optional[MembershipEvidence],
    contract: Optional[PartitionContract] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full partition validation, leakage audit, and client distribution export."""
    val_report = validate_partitions(bundle, evidence, contract)
    leakage_payload = build_leakage_audit_payload(val_report)
    dist_report = analyze_client_distribution(bundle, contract)

    exported: Dict[str, str] = {}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pa_path = output_dir / "partition_audit.json"
        la_path = output_dir / "leakage_audit.json"
        md_path = output_dir / "partition_validation_report.md"

        pa_path.write_text(
            json.dumps(val_report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        la_path.write_text(
            json.dumps(leakage_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(
            render_validation_markdown(val_report, leakage_payload),
            encoding="utf-8",
        )
        exported = {
            "partition_audit_json": str(pa_path),
            "leakage_audit_json": str(la_path),
            "partition_validation_report_md": str(md_path),
        }
        exported.update(export_distribution_artifacts(dist_report, output_dir))

    return {
        "validation_report": val_report,
        "leakage_audit": leakage_payload,
        "client_distribution": dist_report,
        "exported_files": exported,
    }
