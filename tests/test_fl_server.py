
from pathlib import Path

import pytest
import torch

from models.w04_a2 import compute_state_dict_sha256
from src.fl.contracts import ClientUpdatePackage
from src.fl.server import FLServer


CHECKPOINT = Path("checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt")


@pytest.fixture
def server():
    return FLServer(
        task_id="sgod-w04-test",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=2,
    )


def make_update(server, client_id, offset, num_samples, update_id=None):
    state = {
        key: (tensor.clone() + offset).contiguous()
        for key, tensor in server.global_state.items()
    }

    return ClientUpdatePackage(
        task_id=server.task_id,
        round_id=server.round_id,
        client_id=client_id,
        update_id=update_id or f"update-{client_id}",
        model_id=server.model.model_id,
        model_version=server.model.model_version,
        model_signature=server.model_signature,
        updated_state_dict=state,
        num_samples=num_samples,
        weights_sha256=compute_state_dict_sha256(state),
        nonce=f"nonce-{client_id}",
    )


def test_server_loads_verified_checkpoint(server):
    assert server.model.model_id == "mlp_baseline"
    assert server.model.model_version == "1.0.0"
    assert server.checkpoint_meta["n_features"] == 18
    assert server.checkpoint_meta["num_classes"] == 5
    assert server.round_status == "initialized"


def test_global_package_matches_current_server(server):
    package = server.create_global_package()

    assert package.task_id == server.task_id
    assert package.round_id == server.round_id
    assert package.model_signature == server.model_signature
    assert package.global_model_hash == server.global_model_hash
    assert list(package.global_state_dict) == list(server.global_state)


def test_insufficient_clients_preserve_global_weights(server):
    old_hash = server.global_model_hash
    old_state = {
        key: tensor.clone()
        for key, tensor in server.global_state.items()
    }

    update = make_update(server, "client-1", 1.0, 10)
    assert server.submit_update(update) is True

    result = server.finalize_round()

    assert result["status"] == "round_failed"
    assert server.global_model_hash == old_hash

    for key in old_state:
        assert torch.equal(server.global_state[key], old_state[key])

    assert server.round_failed_count == 1


def test_fedavg_uses_num_samples(server):
    initial_state = {
        key: tensor.clone()
        for key, tensor in server.global_state.items()
    }

    update_a = make_update(server, "client-a", 1.0, 1)
    update_b = make_update(server, "client-b", 3.0, 3)

    assert server.submit_update(update_a) is True
    assert server.submit_update(update_b) is True

    result = server.finalize_round()

    assert result["status"] == "completed"
    assert result["accepted_clients"] == 2
    assert result["total_samples"] == 4

    for key, initial in initial_state.items():
        expected = initial + 2.5
        assert torch.allclose(
            server.global_state[key],
            expected,
            atol=1e-5,
            rtol=1e-5,
        )
        assert server.global_state[key].dtype == torch.float32


def test_invalid_hash_is_rejected(server):
    update = make_update(server, "client-bad", 1.0, 10)
    update.weights_sha256 = "invalid-hash"

    assert server.submit_update(update) is False
    assert len(server.accepted_updates) == 0
    assert server.rejected_updates[-1]["reason"] == "WEIGHTS_HASH_MISMATCH"


def test_duplicate_client_is_rejected(server):
    first = make_update(server, "client-1", 1.0, 10)
    second = make_update(
        server,
        "client-1",
        2.0,
        20,
        update_id="another-update",
    )

    assert server.submit_update(first) is True
    assert server.submit_update(second) is False
    assert len(server.accepted_updates) == 1
    assert server.rejected_updates[-1]["reason"] == "DUPLICATE_CLIENT_UPDATE"


def test_next_round_clears_previous_updates(server):
    update = make_update(server, "client-1", 1.0, 10)
    assert server.submit_update(update) is True

    server.finalize_round()
    server.start_next_round()

    assert server.round_id == 2
    assert server.round_status == "initialized"
    assert len(server.accepted_updates) == 0
    assert len(server.rejected_updates) == 0

def test_wrong_task_id_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    update.task_id = "wrong-task"

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "TASK_ID_MISMATCH"


def test_wrong_round_id_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    update.round_id += 1

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "ROUND_ID_MISMATCH"


def test_wrong_model_signature_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    update.model_signature = "invalid-signature"

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "MODEL_SIGNATURE_MISMATCH"


def test_wrong_model_version_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    update.model_version = "2.0.0"

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "MODEL_VERSION_MISMATCH"


def test_cnn_server_rejects_wrong_model_version():
    checkpoint = Path("checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt")
    server = FLServer(task_id="sgod-w06-cnn-version-test", checkpoint_path=checkpoint)
    assert server.model.model_id == "cnn1d_seq"

    update = make_update(server, "client-cnn", 1.0, 10)
    update.model_version = "1.0.0"

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "MODEL_VERSION_MISMATCH"


def test_wrong_tensor_shape_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    key = next(iter(update.updated_state_dict))
    update.updated_state_dict[key] = torch.zeros(1, dtype=torch.float32)

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"].startswith(
        "TENSOR_SHAPE_MISMATCH"
    )


def test_wrong_tensor_dtype_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    key = next(iter(update.updated_state_dict))
    update.updated_state_dict[key] = (
        update.updated_state_dict[key].double().contiguous()
    )
    update.weights_sha256 = compute_state_dict_sha256(
        update.updated_state_dict
    )

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"].startswith(
        "TENSOR_DTYPE_MISMATCH"
    )


def test_non_finite_tensor_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    key = next(iter(update.updated_state_dict))
    update.updated_state_dict[key].view(-1)[0] = float("nan")
    update.weights_sha256 = compute_state_dict_sha256(
        update.updated_state_dict
    )

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"].startswith(
        "NON_FINITE_TENSOR"
    )


@pytest.mark.parametrize("num_samples", [0, -1, True, 1.5])
def test_invalid_num_samples_is_rejected(server, num_samples):
    update = make_update(server, "client-1", 1.0, 10)
    update.num_samples = num_samples

    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "INVALID_NUM_SAMPLES"

def test_update_after_finalized_round_is_rejected(server):
    update = make_update(server, "client-1", 1.0, 10)
    assert server.submit_update(update) is True

    server.finalize_round()

    late_update = make_update(server, "client-2", 2.0, 10)
    assert server.submit_update(late_update) is False
    assert server.rejected_updates[-1]["reason"] == "ROUND_NOT_ACTIVE"


def test_finalize_round_cannot_run_twice(server):
    server.submit_update(make_update(server, "client-1", 1.0, 10))
    server.submit_update(make_update(server, "client-2", 2.0, 10))

    server.finalize_round()

    with pytest.raises(RuntimeError, match="CURRENT_ROUND_NOT_ACTIVE"):
        server.finalize_round()


def test_global_package_cannot_be_created_after_finalization(server):
    server.submit_update(make_update(server, "client-1", 1.0, 10))
    server.finalize_round()

    with pytest.raises(RuntimeError, match="CURRENT_ROUND_NOT_ACTIVE"):
        server.create_global_package()


def test_server_stops_when_failure_threshold_is_reached():
    server = FLServer(
        task_id="sgod-w04-threshold",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=2,
        max_failed_rounds=2,
    )

    first = server.finalize_round()

    assert first["status"] == "round_failed"
    assert first["server_status"] == "running"
    assert first["consecutive_failed_rounds"] == 1
    assert first["failure_threshold_reached"] is False

    server.start_next_round()
    second = server.finalize_round()

    assert second["status"] == "round_failed"
    assert second["server_status"] == "stopped"
    assert second["consecutive_failed_rounds"] == 2
    assert second["failure_threshold_reached"] is True


def test_stopped_server_rejects_new_updates(server):
    server.max_failed_rounds = 1
    server.finalize_round()

    update = make_update(server, "late-client", 1.0, 10)

    assert server.server_status == "stopped"
    assert server.submit_update(update) is False
    assert server.rejected_updates[-1]["reason"] == "SERVER_STOPPED"


def test_stopped_server_cannot_start_next_round(server):
    server.max_failed_rounds = 1
    server.finalize_round()

    with pytest.raises(RuntimeError, match="SERVER_STOPPED"):
        server.start_next_round()


def test_stopped_server_cannot_create_global_package(server):
    server.max_failed_rounds = 1
    server.finalize_round()

    with pytest.raises(RuntimeError, match="SERVER_STOPPED"):
        server.create_global_package()


def test_successful_round_resets_consecutive_failure_count(server):
    server.max_failed_rounds = 3

    server.finalize_round()
    assert server.consecutive_failed_rounds == 1

    server.start_next_round()

    assert server.submit_update(
        make_update(server, "client-a", 1.0, 10)
    )
    assert server.submit_update(
        make_update(server, "client-b", 2.0, 20)
    )

    result = server.finalize_round()

    assert result["status"] == "completed"
    assert server.round_failed_count == 1
    assert server.consecutive_failed_rounds == 0


@pytest.mark.parametrize("max_failed_rounds", [0, -1, True, 1.5])
def test_invalid_failure_threshold_is_rejected(max_failed_rounds):
    with pytest.raises(ValueError, match="max_failed_rounds"):
        FLServer(
            task_id="sgod-w04-invalid-threshold",
            checkpoint_path=CHECKPOINT,
            max_failed_rounds=max_failed_rounds,
        )


def test_round_history_preserves_successful_round_after_next_round(server):
    update_a = make_update(server, "client-a", 1.0, 10)
    update_b = make_update(server, "client-b", 2.0, 20)

    assert server.submit_update(update_a)
    assert server.submit_update(update_b)

    result = server.finalize_round()

    assert result["status"] == "completed"
    assert len(server.round_history) == 1

    history = server.round_history[0]
    assert history["round_id"] == 1
    assert history["status"] == "completed"
    assert history["accepted_client_ids"] == ["client-a", "client-b"]
    assert history["total_samples"] == 30
    assert history["global_model_hash_before"] != history["global_model_hash"]

    server.start_next_round()

    assert server.round_id == 2
    assert len(server.accepted_updates) == 0
    assert len(server.round_history) == 1
    assert server.round_history[0]["round_id"] == 1


def test_round_history_records_rejected_updates(server):
    update = make_update(server, "client-bad", 1.0, 10)
    update.weights_sha256 = "invalid-hash"

    assert server.submit_update(update) is False

    result = server.finalize_round()

    assert result["status"] == "round_failed"
    assert len(server.round_history) == 1

    history = server.round_history[0]
    assert history["round_id"] == 1
    assert history["accepted_client_ids"] == []
    assert len(history["rejected_updates"]) == 1
    assert history["rejected_updates"][0]["client_id"] == "client-bad"
    assert history["rejected_updates"][0]["reason"] == "WEIGHTS_HASH_MISMATCH"
    assert history["global_model_hash_before"] == history["global_model_hash"]


def test_round_history_tracks_multiple_rounds(server):
    server.finalize_round()
    server.start_next_round()

    assert server.submit_update(make_update(server, "client-a", 1.0, 10))
    assert server.submit_update(make_update(server, "client-b", 2.0, 20))
    server.finalize_round()

    assert len(server.round_history) == 2
    assert [item["round_id"] for item in server.round_history] == [1, 2]
    assert [item["status"] for item in server.round_history] == [
        "round_failed",
        "completed",
    ]
    assert server.round_history[1]["total_samples"] == 30
import json


def test_round_log_writes_jsonl_for_multiple_rounds(tmp_path):
    log_path = tmp_path / "logs" / "fl_rounds.jsonl"
    server = FLServer(
        task_id="sgod-w06-log-test",
        checkpoint_path=CHECKPOINT,
        min_fit_clients=2,
        round_log_path=log_path,
    )

    assert server.submit_update(make_update(server, "client-a", 1.0, 10))
    assert server.submit_update(make_update(server, "client-b", 2.0, 20))

    first = server.finalize_round()
    assert first["status"] == "completed"

    server.start_next_round()
    second = server.finalize_round()
    assert second["status"] == "round_failed"

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    records = [json.loads(line) for line in lines]
    assert [item["round_id"] for item in records] == [1, 2]
    assert records[0]["accepted_client_ids"] == ["client-a", "client-b"]
    assert records[0]["total_samples"] == 30
    assert records[1]["status"] == "round_failed"
    assert all("recorded_at_utc" in item for item in records)
    assert all(item["duration_seconds"] >= 0 for item in records)
    assert server.round_log_error is None


def test_aggregation_failure_preserves_global_weights(server, monkeypatch):
    import importlib

    server_module = importlib.import_module("src.fl.server")

    old_hash = server.global_model_hash
    old_state = {
        key: tensor.clone()
        for key, tensor in server.global_state.items()
    }

    assert server.submit_update(make_update(server, "client-a", 1.0, 10))
    assert server.submit_update(make_update(server, "client-b", 2.0, 20))

    def fail_fedavg(*args, **kwargs):
        raise RuntimeError("simulated aggregation failure")

    monkeypatch.setattr(server_module, "fedavg", fail_fedavg)

    result = server.finalize_round()

    assert result["status"] == "round_failed"
    assert result["failure_reason"].startswith("AGGREGATION_FAILED:RuntimeError:")
    assert result["global_model_hash_before"] == old_hash
    assert result["global_model_hash"] == old_hash
    assert server.global_model_hash == old_hash
    assert server.round_failed_count == 1
    assert server.consecutive_failed_rounds == 1
    assert len(server.round_history) == 1

    for key in old_state:
        assert torch.equal(server.global_state[key], old_state[key])
