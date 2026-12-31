"""W09-B3: Integrate hash & metadata v2 creation at FL client and submit via Server API."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable

import requests

from models.w05_a2.mlp_model import compute_state_dict_sha256, reorder_state_dict_for_model
from src.federated.serialization import SerializationError
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.transport import decode_client_update, encode_client_update
from src.w08_b1.from_package import metadata_from_update_package
from src.w08_b1.hash_metadata import (
    INVALID,
    VALID,
    MetadataError,
    MockLedger,
    check_submission,
    verify_update,
)
from blockchain.simulator import (
    ContractValidationError,
    DuplicateUpdateError,
    PermissionDeniedError,
    PermissionedHashLedger,
)


def prepare_client_hash_submission(
    pkg: ClientUpdatePackage,
    *,
    dataset_version: str | None = None,
    data_schema_version: str | None = None,
    label_mapping_version: str | None = None,
    training_config_hash: str | None = None,
) -> dict[str, Any]:
    """Client-side integration: generate hash_contract v2 metadata + C3 envelope from G4 package."""
    metadata = metadata_from_update_package(
        pkg,
        dataset_version=dataset_version,
        data_schema_version=data_schema_version,
        label_mapping_version=label_mapping_version,
        training_config_hash=training_config_hash,
    )
    envelope = encode_client_update(pkg)
    payload_sha256 = hashlib.sha256(envelope["weights"]).hexdigest()
    return {
        "envelope": envelope,
        "metadata": metadata,
        "payload_sha256": payload_sha256,
    }


def submission_to_json_dict(submission: dict[str, Any]) -> dict[str, Any]:
    """Convert a submission containing raw C3 bytes into a JSON-serializable HTTP payload."""
    env = dict(submission["envelope"])
    raw_weights = env.pop("weights")
    env["weights_b64"] = base64.b64encode(raw_weights).decode("ascii")
    return {
        "envelope": env,
        "metadata": dict(submission["metadata"]),
        "payload_sha256": submission["payload_sha256"],
    }


def submission_from_json_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Restore raw C3 bytes from an HTTP JSON submission payload."""
    env = dict(payload["envelope"])
    if "weights_b64" in env and "weights" not in env:
        env["weights"] = base64.b64decode(
            env.pop("weights_b64").encode("ascii"), validate=True
        )
    return {
        "envelope": env,
        "metadata": dict(payload["metadata"]),
        "payload_sha256": payload.get("payload_sha256"),
    }


class ClientHashAPIServer:
    """Server-side API handler verifying client metadata v2, C3 payload, and FLServer submission."""

    def __init__(
        self,
        fl_server: FLServer,
        *,
        ledger: MockLedger | None = None,
        c3_ledger: PermissionedHashLedger | None = None,
        ledger_writer_id: str = "fl-server",
        ledger_reader_id: str = "fl-server",
        allowed_participants: Iterable[str] | None = None,
    ) -> None:
        self.fl_server = fl_server
        self.ledger = ledger if ledger is not None else MockLedger()
        self.c3_ledger = c3_ledger
        self.ledger_writer_id = ledger_writer_id
        self.ledger_reader_id = ledger_reader_id
        self.allowed_participants = set(allowed_participants) if allowed_participants is not None else None
        self.model_keys = list(fl_server.global_state.keys())
        self.audit_log: list[dict[str, Any]] = []

    def handle_submission(self, submission: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate metadata + ledger replay + C3 decode + weights hash + FLServer.submit_update."""
        if (
            not isinstance(submission, Mapping)
            or not isinstance(submission.get("metadata"), Mapping)
            or not isinstance(submission.get("envelope"), Mapping)
        ):
            resp = {"accepted": False, "status": "INVALID_METADATA"}
            self.audit_log.append(resp)
            return 400, resp

        meta = submission.get("metadata") or {}
        envelope = submission.get("envelope") or {}
        round_id = meta.get("round_id")
        client_id = meta.get("participant_id") or envelope.get("client_id", "unknown")

        # Keep B1 preflight side effects staged until payload and FL validation pass.
        staged_ledger = MockLedger(
            is_mock=self.ledger.is_mock,
            by_update=dict(self.ledger.by_update),
            nonces=dict(self.ledger.nonces),
        )

        # 1. Check metadata & replay/nonce against ledger
        try:
            sub_status = check_submission(
                meta,
                staged_ledger,
                expected_round=self.fl_server.round_id,
                allowed_participants=self.allowed_participants,
            )
        except MetadataError as exc:
            sub_status = exc.code

        if sub_status != VALID:
            resp = {
                "accepted": False,
                "status": sub_status,
                "round_id": round_id,
                "client_id": client_id,
                "weights_hash": meta.get("weights_hash"),
                "metadata_hash": meta.get("metadata_hash"),
            }
            self.audit_log.append(resp)
            return 400, resp

        # 2. Decode C3 envelope & recompute semantic weights_sha256
        try:
            pkg = decode_client_update(envelope)
            reordered = reorder_state_dict_for_model(pkg.updated_state_dict, self.model_keys)
            pkg.updated_state_dict = dict(reordered)
            recomputed_weights_hash = compute_state_dict_sha256(reordered)
        except (SerializationError, ValueError, KeyError, TypeError) as exc:
            resp = {
                "accepted": False,
                "status": "C3_DECODE_ERROR",
                "detail": str(exc),
                "round_id": round_id,
                "client_id": client_id,
                "weights_hash": meta.get("weights_hash"),
                "metadata_hash": meta.get("metadata_hash"),
            }
            self.audit_log.append(resp)
            return 400, resp

        # The metadata and decoded FL package must describe the same update.
        fields = {
            "task_id": "task_id",
            "round_id": "round_id",
            "model_id": "model_id",
            "model_version": "model_version",
            "participant_id": "client_id",
            "update_id": "update_id",
            "num_samples": "num_samples",
            "nonce": "nonce",
            "timestamp": "submitted_at_utc",
            "weights_hash": "weights_sha256",
        }
        if any(
            type(meta[key]) is not type(getattr(pkg, attr))
            or meta[key] != getattr(pkg, attr)
            for key, attr in fields.items()
        ):
            resp = {
                "accepted": False,
                "status": "METADATA_MISMATCH",
                "round_id": round_id,
                "client_id": client_id,
            }
            self.audit_log.append(resp)
            return 422, resp

        payload_hash = submission.get("payload_sha256")
        if not isinstance(payload_hash, str) or re.fullmatch(r"[0-9a-f]{64}", payload_hash) is None:
            resp = {
                "accepted": False,
                "status": "INVALID_PAYLOAD_HASH",
                "round_id": round_id,
                "client_id": client_id,
            }
            self.audit_log.append(resp)
            return 400, resp
        if hashlib.sha256(envelope["weights"]).hexdigest() != payload_hash:
            resp = {
                "accepted": False,
                "status": "PAYLOAD_HASH_MISMATCH",
                "round_id": round_id,
                "client_id": client_id,
            }
            self.audit_log.append(resp)
            return 422, resp

        # 3. Verify against the staged B1 ledger entry.
        verify_status = verify_update(
            meta, staged_ledger, recomputed_weights_hash=recomputed_weights_hash
        )
        if verify_status != VALID:
            resp = {
                "accepted": False,
                "status": verify_status,
                "round_id": round_id,
                "client_id": client_id,
                "weights_hash": meta.get("weights_hash"),
                "recomputed_weights_hash": recomputed_weights_hash,
                "metadata_hash": meta.get("metadata_hash"),
            }
            self.audit_log.append(resp)
            return 422, resp

        # 4. Optionally persist the verified commitment through the C3 ledger.
        # Keep the B1 mock as the metadata/replay preflight; the C3 ledger
        # supplies the write receipt and independent read-back check.
        # Reject invalid G4 updates before writing an irreversible ledger record.
        # UpdateValidator.validate is read-only; submit_update still commits FL state.
        try:
            if self.fl_server.server_status == "stopped":
                raise ValueError("SERVER_STOPPED")
            if self.fl_server.round_status != "initialized":
                raise ValueError("ROUND_NOT_ACTIVE")
            self.fl_server.validator.validate(pkg)
        except (TypeError, ValueError) as exc:
            self.fl_server.rejected_updates.append(
                {"client_id": pkg.client_id, "reason": str(exc)}
            )
            resp = {
                "accepted": False,
                "status": INVALID,
                "detail": str(exc),
                "round_id": round_id,
                "client_id": client_id,
            }
            self.audit_log.append(resp)
            return 422, resp

        c3_receipt = None
        if self.c3_ledger is not None:
            try:
                c3_receipt = self.c3_ledger.write_hash(self.ledger_writer_id, meta)
                readback = self.c3_ledger.read_hash(
                    self.ledger_reader_id,
                    task_id=meta["task_id"],
                    update_id=meta["update_id"],
                )
                if readback is None or not self.c3_ledger.verify_metadata(
                    self.ledger_reader_id, meta
                ):
                    resp = {
                        "accepted": False,
                        "status": "LEDGER_READBACK_MISMATCH",
                        "round_id": round_id,
                        "client_id": client_id,
                        "weights_hash": recomputed_weights_hash,
                        "metadata_hash": meta.get("metadata_hash"),
                        "transaction_id": c3_receipt.transaction_id,
                    }
                    self.audit_log.append(resp)
                    return 503, resp
            except (ContractValidationError, DuplicateUpdateError, PermissionDeniedError, ValueError) as exc:
                resp = {
                    "accepted": False,
                    "status": "LEDGER_WRITE_ERROR",
                    "detail": str(exc),
                    "round_id": round_id,
                    "client_id": client_id,
                    "weights_hash": recomputed_weights_hash,
                    "metadata_hash": meta.get("metadata_hash"),
                }
                self.audit_log.append(resp)
                return 503, resp

        # 5. Submit into C2 FLServer; persist the B1 preflight only on success.
        accepted = self.fl_server.submit_update(pkg)
        if accepted and self.ledger.get(meta["task_id"], meta["update_id"]) is None:
            self.ledger.record(meta)
        resp = {
            "accepted": bool(accepted),
            "status": VALID if accepted else INVALID,
            "round_id": pkg.round_id,
            "client_id": pkg.client_id,
            "weights_hash": recomputed_weights_hash,
            "metadata_hash": meta.get("metadata_hash"),
            "num_samples": pkg.num_samples,
        }
        if c3_receipt is not None:
            resp["transaction_id"] = c3_receipt.transaction_id
            resp["ledger_readback"] = "VERIFIED"
        self.audit_log.append(resp)
        return (200 if accepted else 422), resp


def start_http_api_server(
    api_handler: ClientHashAPIServer,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, str]:
    """Start a lightweight background HTTP JSON server exposing POST /fl/submit_update."""

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/fl/submit_update":
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("negative content length")
                raw_body = self.rfile.read(length)
                payload = json.loads(raw_body.decode("utf-8"))
                submission = submission_from_json_dict(payload)
                code, body = api_handler.handle_submission(submission)
            except (ValueError, TypeError, KeyError, AttributeError, binascii.Error):
                code, body = 400, {"accepted": False, "status": "INVALID_REQUEST"}
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    httpd = ThreadingHTTPServer((host, port), _Handler)
    actual_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://{host}:{actual_port}"


def submit_update_http(base_url: str, submission: dict[str, Any], timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    """Send a client hash + C3 envelope submission over HTTP POST /fl/submit_update."""
    json_payload = submission_to_json_dict(submission)
    resp = requests.post(f"{base_url.rstrip('/')}/fl/submit_update", json=json_payload, timeout=timeout)
    return resp.status_code, resp.json()
