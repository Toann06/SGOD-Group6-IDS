"""Gói G4 thật (bridge + transport + FLServer + checkpoint W05) -> metadata hash.
MOCK: trọng số 'sau huấn luyện' = checkpoint cộng nhiễu nhỏ (không train trên dữ liệu), sổ cái = MockLedger."""
import hashlib
import secrets
from collections import OrderedDict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.fl.contracts import ClientUpdatePackage  # noqa: E402
from src.fl.server import FLServer  # noqa: E402
from src.fl.transport import decode_client_update, encode_client_update  # noqa: E402
from src.integration.fl_e2e_bridge import build_g4_update_package, transport_and_submit_g4  # noqa: E402
from src.w08_b1.from_package import metadata_from_update_package  # noqa: E402
from src.w08_b1.hash_metadata import (INVALID, VALID, MetadataError, MockLedger, check_submission,  # noqa: E402
                                      verify_update)

CKPT = Path(__file__).resolve().parents[2] / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"


@pytest.fixture()
def setup():
    server = FLServer(task_id="w08-b1-test", checkpoint_path=CKPT, min_fit_clients=1, local_epochs=1,
                      batch_size=32, learning_rate=1e-3)
    g3 = server.create_global_package()
    torch.manual_seed(0)
    sd = OrderedDict((k, v + 1e-4 * torch.randn_like(v)) for k, v in g3.global_state_dict.items())
    pkg = build_g4_update_package(g3, "iid-01", sd, 100, {}, nonce=secrets.token_hex(16))
    return server, pkg


def test_client_and_server_get_same_metadata_hash(setup):
    server, pkg = setup
    envelope = encode_client_update(pkg)
    received = decode_client_update(envelope)
    sent, got = metadata_from_update_package(pkg), metadata_from_update_package(received)
    assert sent == got
    # FLServer yêu cầu thứ tự key như checkpoint, transport thì trả key đã sắp xếp -> đi đúng đường của bridge
    accepted, _ = transport_and_submit_g4(server, pkg, list(server.global_state))
    assert accepted, server.rejected_updates
    ledger = MockLedger()
    assert check_submission(got, ledger, expected_round=pkg.round_id) == VALID
    assert verify_update(got, ledger, recomputed_weights_hash=got["weights_hash"]) == VALID


def test_uses_real_timestamp_and_nonce_from_package(setup):
    _, pkg = setup
    meta = metadata_from_update_package(pkg)
    assert meta["timestamp"] == pkg.submitted_at_utc
    assert meta["nonce"] == pkg.nonce and meta["participant_id"] == pkg.client_id


def test_weights_changed_after_hashing_are_rejected(setup):
    _, pkg = setup
    key = next(iter(pkg.updated_state_dict))
    pkg.updated_state_dict[key] = pkg.updated_state_dict[key] + 1.0
    with pytest.raises(MetadataError) as e:
        metadata_from_update_package(pkg)
    assert e.value.code == INVALID


def test_weights_hash_is_not_hash_of_transport_bytes(setup):
    _, pkg = setup
    payload = encode_client_update(pkg)["weights"]
    assert hashlib.sha256(payload).hexdigest() != pkg.weights_sha256


def test_cnn_v2_weights_get_same_hash_after_transport():
    """1D-CNN v2.0.0 (cần file của W06-A2/W07-A2). Chỉ kiểm hash qua transport, KHÔNG qua FLServer."""
    adapter_mod = pytest.importorskip("src.w07_a2.demo_release_adapter")
    ck = CKPT.parents[1] / "w06_a2/cnn1d_b2_baseline_a_23_best.pt"
    adapter = adapter_mod.DemoSequenceModelAdapter(ck, ck.with_suffix(".meta.json"))
    pkg = ClientUpdatePackage(
        task_id="w08-b1-cnn", round_id=1, client_id="iid-01", update_id="w08-b1-cnn-r1-iid-01",
        model_id=adapter.model_id, model_version=adapter.model_version,
        model_signature=adapter.meta["model_signature"], updated_state_dict=dict(adapter.export_fl_weights()),
        num_samples=100, weights_sha256=adapter.state_dict_sha256, nonce=secrets.token_hex(16))
    received = decode_client_update(encode_client_update(pkg))
    meta = metadata_from_update_package(received)
    assert meta == metadata_from_update_package(pkg)
    assert meta["model_version"] == "2.0.0"


def test_matches_c3_ledger_adapter(setup):
    """Cùng một gói G4: B1 và simulator W08-C3 phải ra cùng metadata_hash (skip nếu chưa có module C3)."""
    sim = pytest.importorskip("blockchain.simulator")
    _, pkg = setup
    ours = metadata_from_update_package(pkg)
    assert ours["metadata_hash"] == sim.metadata_hash(sim.metadata_from_client_update(pkg))
    ledger = sim.PermissionedHashLedger(authorized_writers=["server"],
                                        authorized_participants={pkg.task_id: [pkg.client_id]})
    assert ledger.write_hash("server", ours).metadata_hash == ours["metadata_hash"]
    assert ledger.verify_metadata("server", sim.metadata_from_client_update(pkg))
