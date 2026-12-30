"""Tests for the W07-C3 audit of exported W07-B3 G4 weight-contract evidence."""

from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.w07_c3.audit_w07_b3_weights import REPO_ROOT, audit_w07_b3_weights


class TestW07C3WeightsAudit(unittest.TestCase):
    def test_audit_checks_all_exported_g4_updates(self) -> None:
        report = audit_w07_b3_weights(
            config_path=REPO_ROOT / "configs/w07_b3/w07_b3_demo_config.json",
            summary_dir=REPO_ROOT / "outputs/w07_b3/summary",
            benchmark_path=REPO_ROOT / "outputs/w07_c2_benchmark/benchmark_summary.json",
        )

        self.assertEqual(report["status"], "PASS_LOG_CONTRACT_CHECKPOINT_BYTES_UNAVAILABLE")
        self.assertEqual(report["scope"]["accepted_client_updates"], 50)
        self.assertEqual(report["scope"]["rounds_per_scenario"], 5)
        self.assertFalse(report["checks"]["update_digest_recomputed_from_weights"])

    def test_audit_rejects_duplicate_client_round_update(self) -> None:
        source_summary = REPO_ROOT / "outputs/w07_b3/summary"
        with tempfile.TemporaryDirectory() as temp_dir:
            copied_summary = Path(temp_dir) / "summary"
            shutil.copytree(source_summary, copied_summary)
            csv_path = copied_summary / "client_round_all_scaled.csv"
            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
                fieldnames = list(rows[0])

            rows[1]["scenario"] = rows[0]["scenario"]
            rows[1]["round"] = rows[0]["round"]
            rows[1]["client_id"] = rows[0]["client_id"]
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(ValueError, "Duplicate client update identity"):
                audit_w07_b3_weights(
                    config_path=REPO_ROOT / "configs/w07_b3/w07_b3_demo_config.json",
                    summary_dir=copied_summary,
                    benchmark_path=REPO_ROOT / "outputs/w07_c2_benchmark/benchmark_summary.json",
                )


if __name__ == "__main__":
    unittest.main()
