"""Run a checkpoint-backed mock update through the W09-B3 HTTP and W09-C3 ledger path."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blockchain.simulator import PermissionedHashLedger  # noqa: E402
from models.w05_a2.mlp_model import compute_state_dict_sha256, verify_checkpoint  # noqa: E402
from src.fl.contracts import ClientUpdatePackage  # noqa: E402
from src.fl.server import FLServer  # noqa: E402
from src.fl.transport import encode_client_update  # noqa: E402
from src.w08_b1.hash_metadata import compute_metadata_hash  # noqa: E402
from src.w09_b3.client_hash_api import (  # noqa: E402
    ClientHashAPIServer,
    prepare_client_hash_submission,
    start_http_api_server,
    submit_update_http,
)


def main() -> int:
    checkpoint = REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    output_dir = REPO_ROOT / "results" / "w09_c3"
    output_dir.mkdir(parents=True, exist_ok=True)

    model, checkpoint_meta = verify_checkpoint(
        checkpoint, require_frozen=True, verify_sha256=True
    )
    task_id = "sgod-w09-c3-api-smoke"
    client_id = "c3-smoke-client"
    state = model.export_canonical_state_dict()
    package = ClientUpdatePackage(
        task_id=task_id,
        round_id=1,
        client_id=client_id,
        update_id="sgod-w09-c3-api-smoke-r1-c1",
        model_id=str(checkpoint_meta["model_id"]),
        model_version=str(checkpoint_meta["model_version"]),
        model_signature=str(checkpoint_meta["model_signature"]),
        updated_state_dict=dict(state),
        num_samples=500,
        weights_sha256=compute_state_dict_sha256(state),
        nonce="sgod-w09-c3-api-smoke-nonce-1",
    )

    server = FLServer(
        task_id=task_id,
        checkpoint_path=checkpoint,
        min_fit_clients=1,
        local_epochs=1,
        batch_size=512,
        learning_rate=1e-3,
    )
    c3_ledger = PermissionedHashLedger(
        authorized_writers={"fl-server"},
        authorized_readers={"fl-server", "auditor"},
        authorized_participants={task_id: {client_id}},
    )
    api = ClientHashAPIServer(
        server,
        c3_ledger=c3_ledger,
        allowed_participants={client_id},
    )
    httpd, base_url = start_http_api_server(api)
    try:
        honest = prepare_client_hash_submission(package)
        honest_code, honest_response = submit_update_http(base_url, honest)

        changed_state = dict(state)
        changed_key = next(iter(changed_state))
        changed_state[changed_key] = changed_state[changed_key] + 0.001
        changed_package = copy.copy(package)
        changed_package.updated_state_dict = changed_state
        mismatch = copy.deepcopy(honest)
        mismatch["envelope"] = encode_client_update(changed_package)
        mismatch["payload_sha256"] = hashlib.sha256(
            mismatch["envelope"]["weights"]
        ).hexdigest()
        mismatch_code, mismatch_response = submit_update_http(base_url, mismatch)

        malformed = copy.deepcopy(honest)
        malformed["metadata"]["weights_hash"] = "not-a-sha256"
        malformed["metadata"]["metadata_hash"] = compute_metadata_hash(
            malformed["metadata"]
        )
        malformed_code, malformed_response = submit_update_http(base_url, malformed)

        round_result = server.finalize_round()
    finally:
        httpd.shutdown()
        httpd.server_close()

    report: dict[str, Any] = {
        "task_id": task_id,
        "evidence_type": "checkpoint-backed-mock-update; no local FL training performed",
        "backend": "in-memory-simulator",
        "honest_update": {"http_status": honest_code, **honest_response},
        "weights_mismatch": {"http_status": mismatch_code, **mismatch_response},
        "malformed_hash_format": {
            "http_status": malformed_code,
            **malformed_response,
        },
        "c3_ledger_record_count": c3_ledger.record_count,
        "fl_round": {
            "status": round_result["status"],
            "accepted_clients": round_result["accepted_clients"],
        },
        "audit_log": api.audit_log,
    }
    report["status"] = (
        "PASS"
        if honest_code == 200
        and honest_response.get("ledger_readback") == "VERIFIED"
        and mismatch_response.get("status") == "INVALID"
        and malformed_response.get("status") == "INVALID_METADATA"
        and c3_ledger.record_count == 1
        and round_result["status"] == "completed"
        else "FAIL"
    )

    report_path = output_dir / "w09_c3_api_smoke_report.json"
    log_path = output_dir / "w09_c3_api_smoke_log.jsonl"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in api.audit_log),
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "report": str(report_path), "audit_log": str(log_path)}, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
