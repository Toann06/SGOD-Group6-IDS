"""W09-B3: Integrate hash & metadata v2 creation at FL client and submit via Server API."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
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
        env["weights"] = base64.b64decode(env.pop("weights_b64").encode("ascii"))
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
        allowed_participants: Iterable[str] | None = None,
    ) -> None:
        self.fl_server = fl_server
        self.ledger = ledger if ledger is not None else MockLedger()
        self.allowed_participants = set(allowed_participants) if allowed_participants is not None else None
        self.model_keys = list(fl_server.global_state.keys())
        self.audit_log: list[dict[str, Any]] = []

    def handle_submission(self, submission: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate metadata + ledger replay + C3 decode + weights hash + FLServer.submit_update."""
        meta = submission.get("metadata") or {}
        envelope = submission.get("envelope") or {}
        round_id = meta.get("round_id")
        client_id = meta.get("participant_id") or envelope.get("client_id", "unknown")

        # 1. Check metadata & replay/nonce against ledger
        try:
            sub_status = check_submission(
                meta,
                self.ledger,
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
        except (SerializationError, ValueError, KeyError) as exc:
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

        # 3. Verify against recorded ledger entry
        verify_status = verify_update(meta, self.ledger, recomputed_weights_hash=recomputed_weights_hash)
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

        # 4. Submit into C2 FLServer
        accepted = self.fl_server.submit_update(pkg)
        resp = {
            "accepted": bool(accepted),
            "status": VALID if accepted else INVALID,
            "round_id": pkg.round_id,
            "client_id": pkg.client_id,
            "weights_hash": recomputed_weights_hash,
            "metadata_hash": meta.get("metadata_hash"),
            "num_samples": pkg.num_samples,
        }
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
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
            submission = submission_from_json_dict(payload)
            code, body = api_handler.handle_submission(submission)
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
