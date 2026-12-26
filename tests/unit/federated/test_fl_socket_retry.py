import socket

import pytest

from src.fl import socket_transport


def test_connection_retry_succeeds_after_temporary_failure(monkeypatch):
    attempts = []
    expected_socket = object()

    def fake_create_connection(address, timeout):
        attempts.append((address, timeout))
        if len(attempts) == 1:
            raise ConnectionRefusedError("temporary failure")
        return expected_socket

    monkeypatch.setattr(
        socket_transport.socket,
        "create_connection",
        fake_create_connection,
    )
    monkeypatch.setattr(socket_transport.time, "sleep", lambda delay: None)

    result = socket_transport.create_connection_with_retry(
        ("127.0.0.1", 9000),
        max_attempts=3,
        backoff_seconds=0.01,
    )

    assert result is expected_socket
    assert len(attempts) == 2


def test_connection_retry_raises_after_max_attempts(monkeypatch):
    attempts = []

    def fake_create_connection(address, timeout):
        attempts.append(address)
        raise ConnectionRefusedError("server unavailable")

    monkeypatch.setattr(
        socket_transport.socket,
        "create_connection",
        fake_create_connection,
    )
    monkeypatch.setattr(socket_transport.time, "sleep", lambda delay: None)

    with pytest.raises(ConnectionRefusedError, match="server unavailable"):
        socket_transport.create_connection_with_retry(
            ("127.0.0.1", 9000),
            max_attempts=3,
            backoff_seconds=0.01,
        )

    assert len(attempts) == 3


@pytest.mark.parametrize("max_attempts", [0, -1, True, 1.5])
def test_connection_retry_rejects_invalid_attempt_count(max_attempts):
    with pytest.raises(ValueError, match="max_attempts"):
        socket_transport.create_connection_with_retry(
            ("127.0.0.1", 9000),
            max_attempts=max_attempts,
        )
