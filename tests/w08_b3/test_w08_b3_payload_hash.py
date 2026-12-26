"""Unit tests for SGOD-P3-W08-B3 intact/tampered client payloads and hash verification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w08_b3.payload_samples import (  # noqa: E402
    build_base_client_envelope,
    create_payload_scenarios,
    verify_client_payload_sample,
)

CHECKPOINT_23F = REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"


class TestW08B3PayloadHash(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CHECKPOINT_23F.is_file():
            raise unittest.SkipTest(f"Missing frozen checkpoint: {CHECKPOINT_23F}")
        cls.base_env, cls.reg_keys = build_base_client_envelope(CHECKPOINT_23F)
        cls.scenarios = create_payload_scenarios(cls.base_env, cls.reg_keys)

    def _verify(self, name: str) -> dict:
        item = self.scenarios[name]
        return verify_client_payload_sample(
            item["envelope"],
            self.reg_keys,
            expected_metadata_hash=item["expected_metadata_hash"],
            expected_payload_sha256=item["expected_payload_sha256"],
        )

    def test_intact_payload_passes(self) -> None:
        res = self._verify("intact")
        self.assertTrue(res["valid"])
        self.assertEqual(res["reason"], "VALID")
        self.assertTrue(res["weights_hash_match"])
        self.assertTrue(res["metadata_hash_match"])

    def test_tampered_weights_rejected(self) -> None:
        res = self._verify("tampered_weights")
        self.assertFalse(res["valid"])
        self.assertEqual(res["reason"], "WEIGHTS_HASH_MISMATCH")
        self.assertFalse(res["weights_hash_match"])

    def test_tampered_c3_bytes_rejected(self) -> None:
        res = self._verify("tampered_c3_bytes")
        self.assertFalse(res["valid"])
        self.assertEqual(res["reason"], "C3_PAYLOAD_CORRUPTED")
        self.assertFalse(res["c3_decode_ok"])

    def test_tampered_metadata_rejected(self) -> None:
        res = self._verify("tampered_metadata")
        self.assertFalse(res["valid"])
        self.assertEqual(res["reason"], "METADATA_MISMATCH")
        self.assertFalse(res["metadata_hash_match"])

    def test_poisoned_consistent_passes_hash_only_check(self) -> None:
        res = self._verify("poisoned_consistent")
        self.assertTrue(res["valid"])
        self.assertEqual(res["reason"], "VALID")
        self.assertNotEqual(res["recomputed_weights_sha256"], self.base_env["weights_sha256"])


if __name__ == "__main__":
    unittest.main()
