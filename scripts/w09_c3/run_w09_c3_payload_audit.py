"""Audit the W09-B1 versioned payload set through the W08-C3 hash ledger mock.

By default the B1 payload set is generated in a temporary workspace directory
and removed automatically. The durable outputs are a summary JSON and JSONL
audit log under results/w09_c3/.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blockchain.simulator import PermissionedHashLedger  # noqa: E402
from src.w09_b1.verify import verify_payload  # noqa: E402


def audit_payload_set(payload_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = payload_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    events: list[dict[str, Any]] = []

    for case in manifest["cases"]:
        if case.get("op") != "verify":
            continue

        record_data = case.get("record")
        ledger_record = None
        transaction_id = None
        ledger_count = 0
        if record_data is not None:
            participant = record_data["participant_id"]
            ledger = PermissionedHashLedger(
                authorized_writers={"w09-c3-audit"},
                authorized_readers={"w09-c3-audit", "auditor"},
                authorized_participants={record_data["task_id"]: {participant}},
            )
            receipt = ledger.write_hash("w09-c3-audit", record_data)
            ledger_record = ledger.read_hash(
                "auditor",
                task_id=record_data["task_id"],
                update_id=record_data["update_id"],
            )
            transaction_id = receipt.transaction_id
            ledger_count = ledger.record_count

        model = manifest["models"][case["model"]]
        payload = (payload_root / case["payload"]).read_bytes()
        actual = verify_payload(
            case["metadata"],
            payload,
            ledger_record,
            expected_round=case["expected_round"],
            expected_model_id=model["model_id"],
            expected_model_version=model["model_version"],
        )
        events.append(
            {
                "case": case["name"],
                "model": case["model"],
                "expected": case["expected"],
                "actual": actual,
                "passed": actual == case["expected"],
                "transaction_id": transaction_id,
                "ledger_record_count": ledger_count,
                "update_id": case["metadata"].get("update_id"),
                "round_id": case["metadata"].get("round_id"),
                "weights_hash": case["metadata"].get("weights_hash"),
            }
        )

    passed = sum(event["passed"] for event in events)
    summary = {
        "task_id": "SGOD-P3-W09-C3",
        "req": "REQ-07",
        "payload_set_version": manifest.get("payload_set_version"),
        "contract_version": manifest.get("contract_version"),
        "serialization_version": manifest.get("serialization_version"),
        "backend": "in-memory-simulator",
        "payload_note": manifest.get("note"),
        "verify_case_count": len(events),
        "passed": passed,
        "failed": len(events) - passed,
        "status": "PASS" if events and passed == len(events) else "FAIL",
        "events": events,
    }
    return summary, events


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--payload-dir",
        type=Path,
        help="Existing directory created by scripts/w09_b1_payloads.py make; omitted means generate temporary payloads.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "w09_c3",
        help="Directory for durable JSON summary and JSONL audit log.",
    )
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.payload_dir is not None:
        summary, events = audit_payload_set(args.payload_dir.resolve())
        payload_source = "provided"
    else:
        with tempfile.TemporaryDirectory(prefix="sgod-w09-c3-") as temp_dir:
            payload_root = Path(temp_dir) / "payloads"
            make_payloads = runpy.run_path(
                str(REPO_ROOT / "scripts" / "w09_b1_payloads.py")
            )["make"]
            make_payloads(payload_root)
            summary, events = audit_payload_set(payload_root)
        payload_source = "generated-temporarily-from-w09-b1-checkpoints"

    summary["payload_source"] = payload_source
    report_path = args.out_dir / "w09_c3_payload_audit_report.json"
    log_path = args.out_dir / "w09_c3_payload_audit_log.jsonl"
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log_path.write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "passed": summary["passed"],
                "failed": summary["failed"],
                "report": str(report_path),
                "audit_log": str(log_path),
            },
            indent=2,
        )
    )
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
