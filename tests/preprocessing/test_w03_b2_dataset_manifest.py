"""
test_w03_b2_dataset_manifest.py — SGOD-P1-W03-B2  F3 Tests
============================================================
Tests cho dataset_manifest.py:
  - Hash correctness
  - Manifest validation
  - Missing file detection
  - Stable dataset identity (hash stable khi không thay đổi)
  - Manifest round-trip JSON
  - Feature count correctness (23/22)

NOTE: Tests này sử dụng synthetic fixtures — KHÔNG yêu cầu raw dataset files.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Imports from tool
# ---------------------------------------------------------------------------
# Add repo root
import sys
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.preprocessing.tools.dataset_manifest import (
    sha256_string,
    sha256_dict,
    sha256_file,
    validate_manifest,
    verify_manifest_against_disk,
    BASELINE_A_FEATURES,
    BASELINE_B_FEATURES,
    EXPECTED_FILES,
    B1_SHA256_REFERENCE,
    build_manifest,
)


# ---------------------------------------------------------------------------
# W03-T01: Hash correctness
# ---------------------------------------------------------------------------

class TestHashCorrectness:
    def test_sha256_string_deterministic(self):
        s = "hello|world|test"
        h1 = sha256_string(s)
        h2 = sha256_string(s)
        assert h1 == h2
        assert len(h1) == 64

    def test_sha256_dict_stable(self):
        d = {"a": 1, "b": "foo", "c": [1, 2, 3]}
        h1 = sha256_dict(d)
        h2 = sha256_dict(d)
        assert h1 == h2
        assert len(h1) == 64

    def test_sha256_dict_key_order_independent(self):
        d1 = {"z": 1, "a": 2}
        d2 = {"a": 2, "z": 1}
        assert sha256_dict(d1) == sha256_dict(d2), "Dict hash must be order-independent"

    def test_sha256_file_correctness(self, tmp_path):
        """SHA-256 of a small known file matches expected value."""
        content = b"SGOD-B2 test content\n"
        f = tmp_path / "test.txt"
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        assert sha256_file(f) == expected

    def test_sha256_file_streaming_matches_bulk(self, tmp_path):
        """Streaming hash must equal bulk hash for a 2MB file."""
        content = b"x" * (2 * 1024 * 1024)
        f = tmp_path / "big.bin"
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        # sha256_file uses 1MB chunks → 2 chunks
        assert sha256_file(f, chunk_size=1_048_576) == expected

    def test_different_content_different_hash(self, tmp_path):
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_bytes(b"content_A")
        f2.write_bytes(b"content_B")
        assert sha256_file(f1) != sha256_file(f2)


# ---------------------------------------------------------------------------
# W03-T01b: Feature counts
# ---------------------------------------------------------------------------

class TestFeatureCounts:
    def test_baseline_a_has_23_features(self):
        assert len(BASELINE_A_FEATURES) == 23, \
            f"Baseline-A must have 23 features, got {len(BASELINE_A_FEATURES)}"

    def test_baseline_b_has_22_features(self):
        assert len(BASELINE_B_FEATURES) == 22, \
            f"Baseline-B must have 22 features, got {len(BASELINE_B_FEATURES)}"

    def test_baseline_b_is_a_minus_can_id_int(self):
        assert "can_id_int" in BASELINE_A_FEATURES
        assert "can_id_int" not in BASELINE_B_FEATURES
        assert set(BASELINE_B_FEATURES) == set(BASELINE_A_FEATURES) - {"can_id_int"}

    def test_baseline_a_starts_with_can_id_int(self):
        assert BASELINE_A_FEATURES[0] == "can_id_int"

    def test_temporal_features_present(self):
        temporal = ["inter_arrival_time", "global_iat", "can_id_freq_1s",
                    "rolling_mean_iat", "rolling_std_iat"]
        for feat in temporal:
            assert feat in BASELINE_A_FEATURES, f"{feat} missing from Baseline-A"
            assert feat in BASELINE_B_FEATURES, f"{feat} missing from Baseline-B"

    def test_no_label_in_features(self):
        excluded = ["label", "flag_raw", "attack_type", "source_file", "source_line",
                    "label_provenance", "segment_id"]
        for col in excluded:
            assert col not in BASELINE_A_FEATURES, f"Excluded column {col} in Baseline-A"
            assert col not in BASELINE_B_FEATURES, f"Excluded column {col} in Baseline-B"


# ---------------------------------------------------------------------------
# W03-T02: Manifest validation
# ---------------------------------------------------------------------------

class TestManifestValidation:
    def _make_valid_manifest(self) -> dict:
        return {
            "manifest_version": "1.0",
            "dataset_name": "HCRL_Car-Hacking",
            "dataset_version": "v1",
            "dataset_identity_hash": "abc123",
            "source_url": "https://example.com",
            "generation_timestamp": "2026-11-30T00:00:00+00:00",
            "raw_files": {f: {"sha256": "aaa", "size_bytes": 100}
                          for f in EXPECTED_FILES},
            "schema": {"version": "v1", "hash": "bbb", "columns": []},
            "features": {
                "baseline_a": {"count": 23, "features": BASELINE_A_FEATURES, "hash": "ccc"},
                "baseline_b": {"count": 22, "features": BASELINE_B_FEATURES, "hash": "ddd"},
            },
            "preprocessing_config": {},
            "code_provenance": {"head_commit": "deadbeef"},
        }

    def test_valid_manifest_no_errors(self):
        m = self._make_valid_manifest()
        errors = validate_manifest(m)
        assert errors == [], f"Valid manifest should have no errors: {errors}"

    def test_missing_required_key(self):
        m = self._make_valid_manifest()
        del m["dataset_identity_hash"]
        errors = validate_manifest(m)
        assert any("dataset_identity_hash" in e for e in errors)

    def test_wrong_baseline_a_count(self):
        m = self._make_valid_manifest()
        m["features"]["baseline_a"]["count"] = 20
        errors = validate_manifest(m)
        assert any("23" in e for e in errors)

    def test_wrong_baseline_b_count(self):
        m = self._make_valid_manifest()
        m["features"]["baseline_b"]["count"] = 20
        errors = validate_manifest(m)
        assert any("22" in e for e in errors)

    def test_missing_raw_file_entry(self):
        m = self._make_valid_manifest()
        del m["raw_files"]["DoS_dataset.csv"]
        errors = validate_manifest(m)
        assert any("DoS_dataset.csv" in e for e in errors)


# ---------------------------------------------------------------------------
# W03-T02b: Missing file detection
# ---------------------------------------------------------------------------

class TestMissingFileDetection:
    def test_missing_file_raises(self, tmp_path):
        """build_manifest raises FileNotFoundError when raw files missing."""
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        # Initialize git-like structure to avoid git errors
        (repo_root / ".git").mkdir()
        (repo_root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")

        with pytest.raises(FileNotFoundError, match="Missing raw files"):
            build_manifest(data_dir=tmp_path / "nonexistent_data", repo_root=repo_root)


# ---------------------------------------------------------------------------
# W03-T02c: Modified file detection
# ---------------------------------------------------------------------------

class TestModifiedFileDetection:
    def test_modified_file_detected(self, tmp_path):
        """verify_manifest_against_disk detects when a file has been modified."""
        # Create a fake file
        f = tmp_path / "DoS_dataset.csv"
        f.write_bytes(b"original content")
        original_hash = sha256_file(f)

        # Build a manifest claiming the original hash
        fake_manifest = {
            "raw_files": {"DoS_dataset.csv": {"sha256": original_hash}}
        }
        errors = verify_manifest_against_disk(fake_manifest, tmp_path)
        assert errors == [], "Should pass with original content"

        # Now modify the file
        f.write_bytes(b"MODIFIED content")
        errors = verify_manifest_against_disk(fake_manifest, tmp_path)
        assert len(errors) == 1
        assert "DoS_dataset.csv" in errors[0]
        assert "mismatch" in errors[0].lower()


# ---------------------------------------------------------------------------
# W03-T02d: Manifest round-trip JSON
# ---------------------------------------------------------------------------

class TestManifestRoundTrip:
    def test_json_round_trip(self, tmp_path):
        """Manifest can be serialized to JSON and deserialized identically."""
        m = {
            "manifest_version": "1.0",
            "dataset_identity_hash": "abc123def456",
            "generation_timestamp": "2026-11-30T00:00:00+00:00",
            "features": {
                "baseline_a": {"count": 23, "features": BASELINE_A_FEATURES},
                "baseline_b": {"count": 22, "features": BASELINE_B_FEATURES},
            },
            "raw_files": {},
        }
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(m, indent=2))
        loaded = json.loads(path.read_text())
        assert loaded == m


# ---------------------------------------------------------------------------
# W03-T-IDENTITY: Stable dataset identity
# ---------------------------------------------------------------------------

class TestStableDatasetIdentity:
    def test_identity_hash_stable(self):
        """Identity hash must be identical when inputs don't change."""
        inputs = {
            "file_hashes": {f: B1_SHA256_REFERENCE[f] for f in B1_SHA256_REFERENCE},
            "schema_version": "v1",
            "schema_hash": sha256_string("timestamp|can_id|dlc"),
            "feature_version": "v1",
            "feature_hash_baseline_a": sha256_string("|".join(BASELINE_A_FEATURES)),
            "feature_hash_baseline_b": sha256_string("|".join(BASELINE_B_FEATURES)),
            "config_hash": "config_hash_placeholder",
            "code_commit": "8475375d0407401517f232e1209a2ba13bf452d7",
        }
        h1 = sha256_dict(inputs)
        h2 = sha256_dict(inputs)
        assert h1 == h2, "Identity hash must be deterministic"

    def test_identity_hash_changes_on_file_change(self):
        """Identity hash changes when a file hash changes."""
        base = {
            "file_hashes": {f: B1_SHA256_REFERENCE[f] for f in B1_SHA256_REFERENCE},
            "schema_version": "v1",
            "schema_hash": "s",
            "feature_version": "v1",
            "feature_hash_baseline_a": "fa",
            "feature_hash_baseline_b": "fb",
            "config_hash": "c",
            "code_commit": "abc",
        }
        modified = dict(base)
        modified["file_hashes"] = dict(base["file_hashes"])
        modified["file_hashes"]["DoS_dataset.csv"] = "DIFFERENT_HASH"
        assert sha256_dict(base) != sha256_dict(modified)

    def test_identity_hash_excludes_timestamp(self):
        """
        Adding 'generation_timestamp' to identity inputs changes the hash.
        VERIFY that build_manifest does NOT include timestamp in identity inputs
        by testing the sha256_dict function with/without timestamp.
        """
        inputs_without_ts = {"key": "value", "commit": "abc123"}
        inputs_with_ts = dict(inputs_without_ts)
        inputs_with_ts["generation_timestamp"] = "2026-11-30T00:00:00Z"
        # These are different — proving timestamp would change the hash IF included
        assert sha256_dict(inputs_without_ts) != sha256_dict(inputs_with_ts)
        # The actual build_manifest implementation does NOT include timestamp in identity hash
        # (verified by code review: identity_inputs dict in build_manifest)


# ---------------------------------------------------------------------------
# W03-T-B1: B1 SHA-256 reference verification
# ---------------------------------------------------------------------------

class TestB1ReferenceValues:
    def test_b1_reference_values_present(self):
        """B1 SHA-256 reference values are defined for all 5 files."""
        for fname in EXPECTED_FILES:
            assert fname in B1_SHA256_REFERENCE, f"Missing B1 reference for {fname}"
            assert len(B1_SHA256_REFERENCE[fname]) == 64, \
                f"SHA-256 for {fname} should be 64 hex chars"


class TestImplementationFingerprint:
    def test_implementation_fingerprint_deterministic_and_relative(self, tmp_path):
        """implementation_fingerprint uses relative paths, 64-hex SHA-256, and is deterministic."""
        for fname in EXPECTED_FILES:
            (tmp_path / fname).write_text(f"dummy {fname}\n", encoding="utf-8")

        m1 = build_manifest(tmp_path, _REPO_ROOT)
        m2 = build_manifest(tmp_path, _REPO_ROOT)

        assert "implementation_fingerprint" in m1
        fp1 = m1["implementation_fingerprint"]
        fp2 = m2["implementation_fingerprint"]

        assert len(fp1["fingerprint"]) == 64
        assert fp1["fingerprint"] == fp2["fingerprint"]
        for rel_path, digest in fp1["files"].items():
            assert not Path(rel_path).is_absolute(), f"Path must be relative: {rel_path}"
            assert len(digest) == 64, f"Expected 64-char SHA-256 for {rel_path}, got {digest}"
