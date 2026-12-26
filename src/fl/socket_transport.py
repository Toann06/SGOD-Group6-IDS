"""Length-prefixed JSON transport for FL envelopes over a TCP socket.

This small transport is intended for local integration checks and prototypes.
Production deployments still need an agreed protocol, authentication and TLS.
"""

from __future__ import annotations

import base64
import binascii
import json
import socket
import struct
import time
from typing import Any


DEFAULT_MAX_FRAME_BYTES = 64 * 1024 * 1024


def send_envelope(
    connection: socket.socket,
    envelope: dict[str, Any],
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> None:
    """Send a transport envelope, encoding its binary weights as base64 JSON."""
    if not isinstance(envelope, dict):
        raise TypeError("envelope must be a dictionary")
    if not isinstance(envelope.get("weights"), bytes):
        raise TypeError("envelope['weights'] must be bytes")

    wire_envelope = dict(envelope)
    wire_envelope["weights"] = base64.b64encode(envelope["weights"]).decode("ascii")
    try:
        body = json.dumps(
            wire_envelope,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Envelope is not JSON serializable: {exc}") from exc

    if not body or len(body) > max_frame_bytes:
        raise ValueError(f"Envelope frame exceeds maximum size of {max_frame_bytes} bytes")
    connection.sendall(struct.pack(">I", len(body)) + body)


def _receive_exact(connection: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        chunk = connection.recv(length - len(chunks))
        if not chunk:
            raise EOFError("Socket closed before the complete envelope was received")
        chunks.extend(chunk)
    return bytes(chunks)


def receive_envelope(
    connection: socket.socket,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> dict[str, Any]:
    """Receive one length-prefixed JSON envelope and restore weights bytes."""
    frame_length = struct.unpack(">I", _receive_exact(connection, 4))[0]
    if frame_length == 0 or frame_length > max_frame_bytes:
        raise ValueError(f"Invalid envelope frame size: {frame_length}")

    try:
        envelope = json.loads(_receive_exact(connection, frame_length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON envelope: {exc}") from exc
    if not isinstance(envelope, dict) or not isinstance(envelope.get("weights"), str):
        raise ValueError("Envelope must be an object with a base64 'weights' field")

    try:
        envelope["weights"] = base64.b64decode(envelope["weights"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Envelope weights field is not valid base64") from exc
    return envelope



def create_connection_with_retry(
    address: tuple[str, int],
    *,
    timeout: float = 5.0,
    max_attempts: int = 3,
    backoff_seconds: float = 0.25,
    max_backoff_seconds: float = 2.0,
) -> socket.socket:
    """Connect with bounded retries; does not retry application messages."""
    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or max_attempts < 1
    ):
        raise ValueError("max_attempts must be a positive integer")

    if timeout <= 0:
        raise ValueError("timeout must be positive")

    if backoff_seconds < 0 or max_backoff_seconds < 0:
        raise ValueError("backoff values must not be negative")

    last_error: OSError | None = None

    for attempt in range(max_attempts):
        try:
            return socket.create_connection(address, timeout=timeout)
        except OSError as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                break

            delay = min(
                backoff_seconds * (2 ** attempt),
                max_backoff_seconds,
            )
            if delay > 0:
                time.sleep(delay)

    assert last_error is not None
    raise last_error
