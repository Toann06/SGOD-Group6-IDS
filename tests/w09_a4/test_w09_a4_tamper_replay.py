"""Automated tests for SGOD-P3-W09-A4 weight tampering, replay & security-boundary verification."""

from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.w09_a4.run_w09_a4_tamper_replay_suite import (  # noqa: E402
    deserialize_state_dict_v1,
    load_real_checkpoint_state_dict,
    run_w09_a4_suite,
    serialize_state_dict_v1,
    sha256_file,
)


class TestW09A4TamperAndReplaySuite(unittest.TestCase):
    def test_wire_roundtrip_and_corruption_detection_on_cnn1d_and_mlp(self) -> None:
        for rel_pt, rel_meta in (
            ("checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt", "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json"),
            ("checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt", "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json"),
        ):
            sd, meta = load_real_checkpoint_state_dict(REPO_ROOT / rel_pt, REPO_ROOT / rel_meta)
            self.assertTrue(meta["checkpoint_frozen"])
            wire = serialize_state_dict_v1(sd)
            decoded = deserialize_state_dict_v1(wire)
            self.assertEqual(list(decoded.keys()), sorted(sd.keys()))
            for k in sd:
                self.assertTrue(np.array_equal(sd[k], decoded[k]))

            # Flip 1 byte inside payload -> must raise PAYLOAD_CORRUPTED
            corrupted = bytearray(wire)
            corrupted[20] ^= 0x01
            with self.assertRaisesRegex(ValueError, "PAYLOAD_CORRUPTED"):
                deserialize_state_dict_v1(bytes(corrupted))

    def test_full_36_scenario_suite_kpis_and_security_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "w09_a4"
            rep = run_w09_a4_suite(repo_root=REPO_ROOT, output_dir=out_dir)
            kpis = rep["kpis"]
            self.assertEqual(kpis["total_scenarios"], 36)
            self.assertTrue(kpis["all_scenarios_passed"])
            self.assertEqual(kpis["weight_tampering_detection_rate"], 1.0)
            self.assertEqual(kpis["replay_metadata_rejection_rate"], 1.0)
            self.assertEqual(kpis["benign_false_rejection_rate"], 0.0)
            # Explicitly confirm L1 hash does NOT block valid-hash poisoning (requires L2/L3 in W10)
            self.assertEqual(kpis["l1_valid_hash_poisoning_bypass_rate"], 1.0)
            self.assertEqual(rep["ledger_backend"], "marked_local_mock_v2")

            sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(sums_lines), 3)
            for line in sums_lines:
                digest, fname = line.split("  ", 1)
                fpath = out_dir / fname
                raw = fpath.read_bytes()
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                self.assertNotIn(b"\r\n", raw)
                self.assertIsNone(re.search(r"[A-Za-z]:\\", raw.decode("utf-8")))
                self.assertEqual(sha256_file(fpath), digest)

    def test_exported_w09_a4_artifacts_in_repo_match_sha256(self) -> None:
        res_dir = REPO_ROOT / "results" / "w09_a4"
        sums_path = res_dir / "SHA256SUMS.txt"
        self.assertTrue(sums_path.is_file(), "results/w09_a4/SHA256SUMS.txt missing")
        for line in sums_path.read_text(encoding="utf-8").strip().splitlines():
            digest, fname = line.split("  ", 1)
            self.assertEqual(sha256_file(res_dir / fname), digest)

        with (res_dir / "w09_a4_tamper_replay_matrix.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(r["scenario_passed"] == "True" for r in rows))

        rep = json.loads((res_dir / "w09_a4_tamper_replay_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["task"], "SGOD-P3-W09-A4")
        self.assertEqual(rep["kpis"]["total_scenarios"], 36)


if __name__ == "__main__":
    unittest.main()

