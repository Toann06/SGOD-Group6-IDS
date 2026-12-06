
from src.data_validation.artifact_hash import (
    sha256_file,
    verify_sha256,
)


def test_sha256_known_content(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")

    expected = (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )

    assert sha256_file(path) == expected


def test_hash_detects_modified_file(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"before")

    original_hash = sha256_file(path)

    assert verify_sha256(path, original_hash)

    path.write_bytes(b"after")

    assert not verify_sha256(path, original_hash)


def test_invalid_digest_returns_false(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"test")

    assert not verify_sha256(path, "invalid")


def test_different_files_have_different_hashes(tmp_path):
    file_a = tmp_path / "a.bin"
    file_b = tmp_path / "b.bin"

    file_a.write_bytes(b"content A")
    file_b.write_bytes(b"content B")

    assert sha256_file(file_a) != sha256_file(file_b)
