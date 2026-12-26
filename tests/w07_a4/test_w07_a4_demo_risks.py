"""Comprehensive Demo-breaking failure-mode tests for SGOD-P2-W07-A4 (ClickUp z8tj1hzwfu)."""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.w07_a4.demo_risk_guard import (
    CANONICAL_FEATURE_ORDERS,
    estimate_eager_3d_ram_mib,
    measure_sequence_fragmentation,
    run_demo_risk_audit,
    sha256_file,
    validate_demo_input,
    verify_frozen_checkpoint_for_demo,
)


class TestW07A4DemoInputFailureModes(unittest.TestCase):
    def setUp(self) -> None:
        self.order_23 = CANONICAL_FEATURE_ORDERS["b2_baseline_a_23"]
        self.x2d = np.zeros((4, 23), dtype=np.float32)
        self.x2d[:, 0] = 256.0
        self.x2d[:, 1] = 8.0
        self.x2d[:, 10:18] = 1.0
        self.x3d = np.repeat(self.x2d[:, np.newaxis, :], 16, axis=1)

    def test_valid_2d_and_3d_inputs_accepted(self) -> None:
        validate_demo_input(self.x2d, provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="frame_2d")
        validate_demo_input(self.x3d, provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="sequence_3d")

    def test_rejects_empty_batch_and_empty_window(self) -> None:
        with self.assertRaises(ValueError):
            validate_demo_input(self.x2d[:0], provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="frame_2d")
        with self.assertRaises(ValueError):
            validate_demo_input(self.x3d[:0], provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="sequence_3d")
        with self.assertRaises(ValueError):
            validate_demo_input(self.x3d[:, :0, :], provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="sequence_3d")

    def test_rejects_nan_and_inf_in_2d_and_3d(self) -> None:
        x_nan = self.x2d.copy()
        x_nan[1, 3] = np.nan
        with self.assertRaises(ValueError):
            validate_demo_input(x_nan, provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="frame_2d")

        x_inf = self.x3d.copy()
        x_inf[0, 5, 18] = np.inf
        with self.assertRaises(ValueError):
            validate_demo_input(x_inf, provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="sequence_3d")

    def test_rejects_wrong_dimensions_dtype_and_column_order(self) -> None:
        with self.assertRaises(ValueError):
            validate_demo_input(self.x2d[:, :22], provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="frame_2d")
        with self.assertRaises(ValueError):
            validate_demo_input(self.x2d, provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="sequence_3d")
        with self.assertRaises(TypeError):
            validate_demo_input(self.x2d.astype(np.float64), provided_feature_order=self.order_23, expected_feature_order=self.order_23, input_mode="frame_2d")

        swapped = [self.order_23[1], self.order_23[0], *self.order_23[2:]]
        with self.assertRaises(ValueError):
            validate_demo_input(self.x2d, provided_feature_order=swapped, expected_feature_order=self.order_23, input_mode="frame_2d")

        legacy = [*self.order_23[:-1], "payload_changed_bytes"]
        with self.assertRaises(ValueError):
            validate_demo_input(self.x2d, provided_feature_order=legacy, expected_feature_order=self.order_23, input_mode="frame_2d")


class TestW07A4ReleaseAndRealWorldDemoRisks(unittest.TestCase):
    def test_w07_a2_primary_cnn1d_checkpoint_and_manifest_drift_guard(self) -> None:
        manifest = json.loads(
            (REPO_ROOT / "results" / "w07_a2" / "w07_a2_demo_release_manifest.json").read_text(encoding="utf-8")
        )
        src_pt = REPO_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
        src_meta = REPO_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.meta.json"

        ok = verify_frozen_checkpoint_for_demo(src_pt, src_meta, manifest_entry=manifest["models"]["cnn1d_23f"])
        self.assertTrue(ok["verified"])
        self.assertTrue(ok["manifest_aligned"])
        self.assertEqual(ok["model_id"], "cnn1d_seq")

        # PR #53 vs PR #61 risk: feeding MLP manifest entry to CNN checkpoint must fail immediately
        with self.assertRaises(ValueError):
            verify_frozen_checkpoint_for_demo(src_pt, src_meta, manifest_entry=manifest["models"]["mlp_23f"])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pt_copy = tdir / "ckpt.pt"
            meta_copy = tdir / "ckpt.meta.json"
            shutil.copy2(src_pt, pt_copy)
            base_meta = json.loads(src_meta.read_text(encoding="utf-8"))

            m_unfrozen = copy.deepcopy(base_meta)
            m_unfrozen["checkpoint_frozen"] = False
            meta_copy.write_text(json.dumps(m_unfrozen), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_frozen_checkpoint_for_demo(pt_copy, meta_copy)

            meta_copy.write_text(json.dumps(base_meta), encoding="utf-8")
            raw = bytearray(pt_copy.read_bytes())
            raw[-1] ^= 0x01
            pt_copy.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                verify_frozen_checkpoint_for_demo(pt_copy, meta_copy)

            pt_copy.write_bytes(b"corrupted-not-a-zip")
            m_corrupt = copy.deepcopy(base_meta)
            m_corrupt["checkpoint_sha256"] = sha256_file(pt_copy)
            meta_copy.write_text(json.dumps(m_corrupt), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_frozen_checkpoint_for_demo(pt_copy, meta_copy)

    def test_pr50_sequence_fragmentation_and_windows_oom_estimate(self) -> None:
        rng = np.random.default_rng(42)
        full_lines = np.arange(1, 5001, dtype=np.int64)
        iid_lines = np.sort(rng.choice(full_lines, size=1000, replace=False))
        block_lines = full_lines[:1000]

        iid_stats = measure_sequence_fragmentation(iid_lines, seq_len=16)
        block_stats = measure_sequence_fragmentation(block_lines, seq_len=16)
        self.assertGreater(iid_stats["single_frame_reset_ratio"], 0.75)
        self.assertLess(block_stats["single_frame_reset_ratio"], 0.01)
        self.assertGreater(block_stats["full_window_ratio"], 0.98)

        # Full 13.99M HCRL eager 3D (N, 16, 23) float32 exceeds 16 GiB RAM -> Windows OOM risk
        eager_mib = estimate_eager_3d_ram_mib(13_990_000, seq_len=16, n_features=23)
        self.assertGreater(eager_mib, 16_384.0)

    def test_run_demo_risk_audit_and_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "w07_a4"
            rep = run_demo_risk_audit(repo_root=REPO_ROOT, output_dir=out_dir)
            self.assertTrue(rep["all_failure_probes_rejected"])
            self.assertEqual(set(rep["verified_release_checkpoints"].keys()), {"cnn1d_23f", "cnn1d_22f", "mlp_23f"})

            rep_file = out_dir / "demo_risk_audit_report.json"
            raw = rep_file.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r\n", raw)
            self.assertIsNone(re.search(r"[A-Za-z]:\\", raw.decode("utf-8")))


if __name__ == "__main__":
    unittest.main()

