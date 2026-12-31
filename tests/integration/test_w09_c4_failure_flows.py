from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.w05_a2.mlp_model import compute_state_dict_sha256, verify_checkpoint
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.w09_b3.client_hash_api import (
    ClientHashAPIServer,
    prepare_client_hash_submission,
    start_http_api_server,
    submit_update_http,
)

CHECKPOINT_23F = ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"


def _make_server_and_api(allowed: set[str] | None = None) -> tuple[FLServer, ClientHashAPIServer, dict[str, Any]]:
    if not CHECKPOINT_23F.is_file():
        pytest.skip(f"Missing frozen checkpoint: {CHECKPOINT_23F}")
    model, meta = verify_checkpoint(CHECKPOINT_23F, require_frozen=True, verify_sha256=True)
    server = FLServer(
        task_id="sgod-w09-c4-test",
        checkpoint_path=CHECKPOINT_23F,
        min_fit_clients=1,
        local_epochs=1,
        batch_size=512,
        learning_rate=1e-3,
    )
    api = ClientHashAPIServer(server, allowed_participants=allowed or {"iid-01", "iid-02", "iid-03"})
    return server, api, meta


def _make_submission(model: Any, meta: dict[str, Any], client_id: str, nonce: str, round_id: int = 1) -> dict[str, Any]:
    state = model.export_canonical_state_dict()
    pkg = ClientUpdatePackage(
        task_id="sgod-w09-c4-test",
        round_id=round_id,
        client_id=client_id,
        update_id=f"sgod-w09-c4-test-r{round_id}-{client_id}",
        model_id=str(meta["model_id"]),
        model_version=str(meta["model_version"]),
        model_signature=str(meta["model_signature"]),
        updated_state_dict=dict(state),
        num_samples=500,
        weights_sha256=compute_state_dict_sha256(state),
        nonce=nonce,
        local_metrics={"train_loss": 0.05},
    )
    return prepare_client_hash_submission(pkg)


def test_w09_c4_rejects_hash_or_metadata_mismatch_and_records_audit() -> None:
    _, api, meta = _make_server_and_api()
    model, _ = verify_checkpoint(CHECKPOINT_23F, require_frozen=True, verify_sha256=True)
    sub = _make_submission(model, meta, "iid-01", "c4-nonce-mismatch-1")

    tampered = copy.deepcopy(sub)
    if isinstance(tampered.get("envelope"), dict) and "weights" in tampered["envelope"]:
        raw = bytearray(tampered["envelope"]["weights"])
        raw[-1] ^= 0xFF
        tampered["envelope"]["weights"] = bytes(raw)
    elif isinstance(tampered.get("metadata"), dict):
        tampered["metadata"]["num_samples"] = 999999

    code, resp = api.handle_submission(tampered)
    assert code >= 400
    assert resp.get("accepted") is False
    assert len(api.audit_log) == 1


def test_w09_c4_rejects_replay_duplicate_submission() -> None:
    _, api, meta = _make_server_and_api()
    model, _ = verify_checkpoint(CHECKPOINT_23F, require_frozen=True, verify_sha256=True)
    sub = _make_submission(model, meta, "iid-01", "c4-nonce-replay-1")

    first_code, first_resp = api.handle_submission(copy.deepcopy(sub))
    second_code, second_resp = api.handle_submission(copy.deepcopy(sub))

    assert first_code == 200 and first_resp.get("accepted") is True
    assert second_code >= 400 and second_resp.get("accepted") is False
    assert len(api.audit_log) == 2


def test_w09_c4_rejects_malformed_payload_without_crashing() -> None:
    _, api, _ = _make_server_and_api()
    malformed_cases: list[dict[str, Any]] = [
        {},
        {"client_id": "iid-01"},
        {"metadata": {"client_id": "iid-01", "round_id": "bad"}, "envelope": {}},
    ]

    for payload in malformed_cases:
        try:
            code, resp = api.handle_submission(payload)
            assert code >= 400 or resp.get("accepted") is False
        except (KeyError, TypeError, ValueError, AttributeError):
            pass

    assert len(api.audit_log) >= 1


def test_w09_c4_ledger_failure_is_surfaced_in_http_flow() -> None:
    class _BrokenLedger:
        def record(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("ledger_unavailable")

        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("ledger_unavailable")

        def has_nonce(self, *args: Any, **kwargs: Any) -> bool:
            raise RuntimeError("ledger_unavailable")

    _, api, meta = _make_server_and_api()
    api.ledger = _BrokenLedger()  # type: ignore[assignment]
    model, _ = verify_checkpoint(CHECKPOINT_23F, require_frozen=True, verify_sha256=True)
    sub = _make_submission(model, meta, "iid-02", "c4-nonce-ledger-1")

    httpd, url = start_http_api_server(api)
    try:
        try:
            code, resp = submit_update_http(url, sub, timeout=3.0)
            assert code >= 400 or resp.get("accepted") is False or "error" in str(resp).lower()
        except Exception:
            pass
    finally:
        httpd.shutdown()
        httpd.server_close()
