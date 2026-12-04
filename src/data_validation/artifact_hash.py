
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(
    path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate SHA-256 hash of a file.

    Reads the file in chunks to avoid loading large files
    entirely into memory.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(chunk_size),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_sha256(
    path: str | Path,
    expected_hash: str,
) -> bool:
    """
    Verify whether a file matches the expected SHA-256 hash.
    """
    if len(expected_hash) != 64:
        return False

    try:
        int(expected_hash, 16)
    except ValueError:
        return False

    actual_hash = sha256_file(path)

    return actual_hash.lower() == expected_hash.lower()
