"""Unit tests for SGOD-P2-W06-B3 multi-round FL runner and config resolution."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts import w06_run_fl_rounds as runner


class TestW06B3Runner(unittest.TestCase):
    def test_resolve_uses_config_defaults_and_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "exp.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "fl": {
                            "rounds": 50,
                            "local_epochs": 1,
                            "batch_size": 512,
                            "learning_rate": 0.001,
                            "min_fit_clients": 2,
                            "early_stopping_patience": 5,
                            "seed": 42,
                            "init": "checkpoint",
                        },
                        "model": {"checkpoint": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"},
                    }
                ),
                encoding="utf-8",
            )
            args = runner.parse(
                [
                    "--config",
                    str(cfg_path),
                    "--scenario",
                    "iid_K5_seed42",
                    "--export-root",
                    str(tmp),
                    "--out-dir",
                    str(Path(tmp) / "out"),
                    "--rounds",
                    "3",
                    "--seed",
                    "43",
                ]
            )
            resolved, _ = runner.resolve(args)
            self.assertEqual(resolved.rounds, 3)
            self.assertEqual(resolved.seed, 43)
            self.assertEqual(resolved.early_stopping_patience, 5)
            self.assertEqual(resolved.batch_size, 512)
            self.assertEqual(resolved.task_id, "sgod-w06-iid_K5_seed42")


if __name__ == "__main__":
    unittest.main()

