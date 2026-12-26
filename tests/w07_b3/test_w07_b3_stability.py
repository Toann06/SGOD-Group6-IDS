"""Unit tests for SGOD-P2-W07-B3 FL stability gate checker and artifact exporter."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w07_b3.stability_exporter import (  # noqa: E402
    evaluate_run_stability,
    export_checkpoint_manifest,
)


class TestW07B3StabilityExporter(unittest.TestCase):
    def _create_mock_run(self, root: Path, *, failed: bool = False, with_ckpt: bool = True) -> Path:
        run_dir = root / "iid_K5_seed42_s42"
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["round", "status", "accepted_clients", "val_macro_f1", "val_false_positive_rate"])
            w.writerow(["0", "initial", "", "0.9538", "0.0149"])
            w.writerow(["1", "completed", "5", "0.9700", "0.0110"])
            w.writerow(["2", "failed" if failed else "completed", "5", "0.9750", "0.0090"])

        (run_dir / "best_round.json").write_text(
            json.dumps({"best_round": 2, "val_macro_f1": 0.9750, "val_loss": 0.032}),
            encoding="utf-8",
        )
        if with_ckpt:
            (run_dir / "best_global_state.pt").write_bytes(b"dummy_checkpoint_bytes")
        return run_dir

    def test_stability_gates_pass_and_manifest_exported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = self._create_mock_run(tmp_path)
            res = evaluate_run_stability(run_dir)
            self.assertTrue(res["stable"])
            self.assertIsNotNone(res["checkpoint_sha256"])

            out = export_checkpoint_manifest([res], {"fl": {"rounds": 5}}, tmp_path / "summary")
            self.assertTrue(out["config_snapshot"].is_file())
            self.assertTrue(out["stability_report"].is_file())
            self.assertTrue(out["checkpoint_manifest"].is_file())
            report = json.loads(out["stability_report"].read_text(encoding="utf-8"))
            self.assertTrue(report["all_stable"])

    def test_stability_gates_fail_on_failed_round(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._create_mock_run(Path(tmp), failed=True)
            res = evaluate_run_stability(run_dir)
            self.assertFalse(res["stable"])
            self.assertFalse(res["checks"]["failed_rounds_ok"])


if __name__ == "__main__":
    unittest.main()
