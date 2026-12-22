"""Unit tests for SGOD-P2-W06-B3 multi-round runner helpers and output validator."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.w06_b3.multi_round_runner import (
    RunSpec,
    build_fl_command,
    select_best_round,
    verify_run_outputs,
)


class TestW06B3MultiRoundRunner(unittest.TestCase):
    def test_build_fl_command_flags(self) -> None:
        spec = RunSpec(
            scenario="iid_K5_seed42",
            seed=42,
            out_dir=Path("outputs/runs/iid_s42"),
            rounds=3,
            scaled_subsample=True,
            eval_clients=True,
        )
        cmd = build_fl_command(
            python_exe="python",
            repo_root=Path("SGOD-Group6-IDS"),
            export_root=Path("W06_scaled_subsample_data"),
            spec=spec,
        )
        self.assertIn("--scaled-subsample", cmd)
        self.assertIn("--eval-clients", cmd)
        self.assertIn("--rounds", cmd)
        self.assertIn("3", cmd)

    def test_select_best_round_tie_breaks_by_lowest_val_loss(self) -> None:
        rows = [
            {"round": "0", "status": "initial", "val_macro_f1": "0.99", "val_loss": "0.10"},
            {"round": "1", "status": "completed", "val_macro_f1": "0.9700", "val_loss": "0.25"},
            {"round": "2", "status": "completed", "val_macro_f1": "0.9700", "val_loss": "0.18"},
            {"round": "3", "status": "completed", "val_macro_f1": "0.9650", "val_loss": "0.12"},
        ]
        best = select_best_round(rows)
        self.assertIsNotNone(best)
        self.assertEqual(best["round"], "2")

    def test_verify_run_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run_config.json").write_text("{}", encoding="utf-8")
            (out / "best_round.json").write_text(
                json.dumps({"best_round": 2, "val_macro_f1": 0.971}), encoding="utf-8"
            )
            with (out / "round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["round", "status", "val_macro_f1"])
                w.writerow(["0", "initial", "0.95"])
                w.writerow(["1", "completed", "0.96"])
            with (out / "client_round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["round", "client_id", "num_samples"])
                w.writerow(["1", "iid-01", "100"])

            summary = verify_run_outputs(out)
            self.assertEqual(summary["num_round_rows"], 2)
            self.assertEqual(summary["num_client_rows"], 1)
            self.assertEqual(summary["best_round"], 2)


if __name__ == "__main__":
    unittest.main()
