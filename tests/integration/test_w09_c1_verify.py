"""W09-C1: client/API/server verification with the in-memory ledger."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest
import requests
import torch

from models.w04_a2 import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer
from src.fl.transport import encode_client_update
from src.w09_b3.client_hash_api import (
    ClientHashAPIServer, prepare_client_hash_submission, start_http_api_server,
)

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"


@pytest.fixture
def setup_flow():
    server = FLServer(task_id="w09-c1", checkpoint_path=CHECKPOINT, min_fit_clients=1)
    state = {k: v.clone() + 0.1 for k, v in server.global_state.items()}
    pkg = ClientUpdatePackage(
        task_id=server.task_id, round_id=server.round_id, client_id="client-1",
        update_id="update-1", model_id=server.model.model_id,
        model_version=server.model.model_version, model_signature=server.model_signature,
        updated_state_dict=state, num_samples=10,
        weights_sha256=compute_state_dict_sha256(state), nonce="nonce-1",
    )
    api = ClientHashAPIServer(server, allowed_participants={"client-1"})
    return server, api, pkg, prepare_client_hash_submission(pkg)


def assert_rejected_and_unchanged(server, api, submission, status):
    before = {k: v.clone() for k, v in server.global_state.items()}
    digest = server.global_model_hash
    code, result = api.handle_submission(submission)
    assert code in (400, 422)
    assert result["accepted"] is False
    assert result["status"] == status
    assert not server.accepted_updates
    assert server.global_model_hash == digest
    assert server.finalize_round()["status"] == "round_failed"
    assert server.global_model_hash == digest
    assert all(torch.equal(before[k], v) for k, v in server.global_state.items())


def test_valid_client_update_is_verified_and_aggregated(setup_flow):
    server, api, pkg, submission = setup_flow
    original = server.global_model_hash
    code, result = api.handle_submission(submission)
    assert (code, result["status"], result["accepted"]) == (200, "VALID", True)
    assert len(server.accepted_updates) == 1
    assert server.finalize_round()["status"] == "completed"
    assert server.global_model_hash == pkg.weights_sha256 != original


def test_rejected_update_is_not_included_with_valid_client(setup_flow):
    server, api, pkg, submission = setup_flow
    assert api.handle_submission(submission)[0] == 200
    bad_pkg = copy.deepcopy(pkg)
    bad_pkg.update_id = "update-2"
    bad_pkg.nonce = "nonce-2"
    first = next(iter(bad_pkg.updated_state_dict))
    bad_pkg.updated_state_dict[first] += 5
    bad_pkg.weights_sha256 = compute_state_dict_sha256(bad_pkg.updated_state_dict)
    bad = prepare_client_hash_submission(bad_pkg)
    bad["envelope"]["client_id"] = "another-client"
    original = server.global_model_hash
    assert api.handle_submission(bad)[1]["status"] == "METADATA_MISMATCH"
    assert len(server.accepted_updates) == 1
    assert server.global_model_hash == original
    assert server.finalize_round()["status"] == "completed"
    assert server.global_model_hash == pkg.weights_sha256


@pytest.mark.parametrize("bad", [None, {}, [], {"metadata": [], "envelope": {}},
                                 {"metadata": {}, "envelope": "bad"}])
def test_empty_or_wrong_submission_type(setup_flow, bad):
    server, api, _, _ = setup_flow
    assert_rejected_and_unchanged(server, api, bad, "INVALID_METADATA")


@pytest.mark.parametrize("field,value", [
    ("round_id", True), ("round_id", "1"), ("num_samples", 0),
    ("num_samples", "10"), ("participant_id", ""), ("model_id", 17),
    ("weights_hash", "xyz"), ("weights_hash", "A" * 64),
    ("metadata_hash", "x" * 64),
])
def test_bad_metadata_types_and_hashes(setup_flow, field, value):
    server, api, _, submission = setup_flow
    submission["metadata"][field] = value
    assert_rejected_and_unchanged(server, api, submission, "INVALID_METADATA")


@pytest.mark.parametrize("field", ["round_id", "model_id", "participant_id", "weights_hash", "nonce"])
def test_missing_metadata_field(setup_flow, field):
    server, api, _, submission = setup_flow
    del submission["metadata"][field]
    assert_rejected_and_unchanged(server, api, submission, "INVALID_METADATA")


@pytest.mark.parametrize("field,value", [
    ("round_id", 2), ("model_id", "other-model"), ("client_id", "other-client"),
    ("task_id", "other-task"), ("model_version", "other-version"),
    ("update_id", "other-update"), ("nonce", "other-nonce"),
    ("num_samples", 999), ("submitted_at_utc", "2026-01-01T00:00:00Z"),
    ("weights_sha256", "0" * 64),
])
def test_metadata_and_envelope_mismatch(setup_flow, field, value):
    server, api, _, submission = setup_flow
    submission["envelope"][field] = value
    assert_rejected_and_unchanged(server, api, submission, "METADATA_MISMATCH")


@pytest.mark.parametrize("value,status", [(None, "INVALID_PAYLOAD_HASH"),
    (123, "INVALID_PAYLOAD_HASH"), ("z" * 64, "INVALID_PAYLOAD_HASH"),
    ("0" * 64, "PAYLOAD_HASH_MISMATCH")])
def test_payload_hash_invalid_or_wrong(setup_flow, value, status):
    server, api, _, submission = setup_flow
    submission["payload_sha256"] = value
    assert_rejected_and_unchanged(server, api, submission, status)


def test_modified_binary_payload_rejected(setup_flow):
    server, api, _, submission = setup_flow
    payload = bytearray(submission["envelope"]["weights"])
    payload[-1] ^= 1
    submission["envelope"]["weights"] = bytes(payload)
    assert_rejected_and_unchanged(server, api, submission, "C3_DECODE_ERROR")


def test_failed_payload_does_not_consume_ledger_identity(setup_flow):
    server, api, _, submission = setup_flow
    bad = copy.deepcopy(submission)
    bad["envelope"]["weights"] = b"bad"
    assert api.handle_submission(bad)[1]["status"] == "C3_DECODE_ERROR"
    assert not api.ledger.by_update and not api.ledger.nonces
    assert api.handle_submission(submission)[1]["status"] == "VALID"
    assert len(server.accepted_updates) == 1


def test_modified_weights_with_valid_binary_checksum_rejected(setup_flow):
    server, api, pkg, submission = setup_flow
    altered = copy.deepcopy(pkg)
    first = next(iter(altered.updated_state_dict))
    altered.updated_state_dict[first] += 1
    submission["envelope"] = encode_client_update(altered)
    submission["payload_sha256"] = hashlib.sha256(submission["envelope"]["weights"]).hexdigest()
    assert_rejected_and_unchanged(server, api, submission, "INVALID")


def test_missing_envelope_field_rejected(setup_flow):
    server, api, _, submission = setup_flow
    del submission["envelope"]["client_id"]
    assert_rejected_and_unchanged(server, api, submission, "C3_DECODE_ERROR")


def test_metadata_digest_mismatch_and_wrong_round(setup_flow):
    server, api, _, submission = setup_flow
    submission["metadata"]["metadata_hash"] = "0" * 64
    assert_rejected_and_unchanged(server, api, submission, "METADATA_MISMATCH")


def test_metadata_round_mismatch(setup_flow):
    server, api, _, submission = setup_flow
    submission["metadata"]["round_id"] = 2
    assert_rejected_and_unchanged(server, api, submission, "ROUND_MISMATCH")


@pytest.mark.parametrize("body", [b"", b"not json", b"[]",
    b'{"envelope":{"weights_b64":"***"},"metadata":{}}'])
def test_http_malformed_request_returns_400(setup_flow, body):
    server, api, _, _ = setup_flow
    digest = server.global_model_hash
    httpd, url = start_http_api_server(api)
    try:
        response = requests.post(f"{url}/fl/submit_update", data=body, timeout=5)
        assert response.status_code == 400
        assert response.json() == {"accepted": False, "status": "INVALID_REQUEST"}
        assert not server.accepted_updates
        assert server.finalize_round()["status"] == "round_failed"
        assert server.global_model_hash == digest
    finally:
        httpd.shutdown()
        httpd.server_close()
