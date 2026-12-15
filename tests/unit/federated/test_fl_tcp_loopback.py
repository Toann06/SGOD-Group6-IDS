"""G3/G4 package exchange over a real local TCP connection."""

import socket
import threading

import torch

from src.fl.contracts import ClientUpdatePackage, GlobalWeightsPackage
from src.fl.socket_transport import receive_envelope, send_envelope
from src.fl.transport import (
    decode_client_update,
    decode_global_package,
    encode_client_update,
    encode_global_package,
)


def _assert_state_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert actual[name].dtype == tensor.dtype
        assert actual[name].shape == tensor.shape
        assert torch.equal(actual[name], tensor)


def test_g3_g4_exchange_over_tcp_loopback() -> None:
    server_state = {
        "layer.bias": torch.tensor([0.25, -0.5], dtype=torch.float32),
        "layer.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
    }
    g3 = GlobalWeightsPackage(
        task_id="tcp-loopback-task", round_id=1, model_id="test-model",
        model_version="1.0", model_signature="sig-v1",
        global_state_dict=server_state, global_model_hash="global-hash",
        local_epochs=1, batch_size=4, learning_rate=0.01,
        sent_at_utc="2026-12-10T00:00:00+00:00",
    )
    received: dict[str, object] = {}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        address = listener.getsockname()

        def server_side() -> None:
            try:
                with listener.accept()[0] as connection:
                    client_g3 = decode_global_package(receive_envelope(connection))
                    received["g3"] = client_g3
                    client_state = {
                        name: tensor.clone() + 0.125
                        for name, tensor in client_g3.global_state_dict.items()
                    }
                    g4 = ClientUpdatePackage(
                        task_id=client_g3.task_id,
                        round_id=client_g3.round_id,
                        client_id="client-loopback",
                        update_id="update-1",
                        model_id=client_g3.model_id,
                        model_version=client_g3.model_version,
                        model_signature=client_g3.model_signature,
                        updated_state_dict=client_state,
                        num_samples=4,
                        weights_sha256="update-hash",
                        nonce="nonce-1",
                        local_metrics={"loss": 0.5},
                        submitted_at_utc="2026-12-10T00:00:01+00:00",
                    )
                    send_envelope(connection, encode_client_update(g4))
            except BaseException as exc:
                received["error"] = exc

        worker = threading.Thread(target=server_side, daemon=True)
        worker.start()
        with socket.create_connection(address, timeout=5) as client_connection:
            send_envelope(client_connection, encode_global_package(g3))
            returned_g4 = decode_client_update(receive_envelope(client_connection))
        worker.join(timeout=5)

    assert not worker.is_alive(), "loopback server worker did not finish"
    if "error" in received:
        raise received["error"]  # type: ignore[misc]

    received_g3 = received["g3"]
    assert isinstance(received_g3, GlobalWeightsPackage)
    assert received_g3.task_id == g3.task_id
    assert received_g3.round_id == g3.round_id
    _assert_state_equal(received_g3.global_state_dict, server_state)

    assert returned_g4.task_id == g3.task_id
    assert returned_g4.client_id == "client-loopback"
    assert returned_g4.num_samples == 4
    assert returned_g4.local_metrics == {"loss": 0.5}
    expected_update = {name: tensor + 0.125 for name, tensor in server_state.items()}
    _assert_state_equal(returned_g4.updated_state_dict, expected_update)
