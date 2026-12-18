"""Unit & integration tests for SGOD-P2-W04-A3 locked config and CFG-0 vs CFG-A evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

SIBLING_W03_A3 = PKG_ROOT.parents[1] / "SGOD_Tuan_3" / "P1-W3-A3"
if SIBLING_W03_A3.is_dir() and str(SIBLING_W03_A3) not in sys.path:
    sys.path.append(str(SIBLING_W03_A3))

from training.w04_a3.eval_cfg0_vs_cfga import (
    evaluate_cfg0_and_cfga,
    load_prediction_npz,
)
from training.w04_a3.locked_config_loader import load_locked_experiment_config

DEFAULT_LOCKED_CONFIG = PKG_ROOT / "configs" / "w04_a3" / "experiment_config.json"


def _make_sample_a2_artifacts(tmpdir: Path, *, manifest_sha: str = "a" * 64) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    n = 100
    y_true = (np.arange(n, dtype=np.int64) % 5)
    y_prob = rng.uniform(0.01, 0.05, size=(n, 5)).astype(np.float32)
    for i, c in enumerate(y_true):
        y_prob[i, c] += 0.9
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int64)

    npz_path = tmpdir / "sample_preds.npz"
    np.savez_compressed(npz_path, y_true=y_true, y_pred=y_pred, y_prob=y_prob)

    meta = {
        "feature_profile": "hcrl_frame_18",
        "task_mode": "multiclass",
        "num_classes": 5,
        "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"],
        "seed": 42,
        "split_manifest_sha256": manifest_sha,
        "checkpoint_frozen": True,
        "checkpoint_sha256": "b" * 64,
        "model_signature": "c" * 64,
    }
    meta_path = tmpdir / "sample.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return npz_path, meta_path


class TestLockedConfigV10(unittest.TestCase):
    def test_load_v10_locked_config_passes(self) -> None:
        cfg, digest = load_locked_experiment_config(DEFAULT_LOCKED_CONFIG)
        self.assertEqual(cfg["version"], "v1.0-locked")
        self.assertEqual(cfg["status"], "LOCKED_PHASE2_V1_0")
        self.assertTrue(cfg["origin_real_unlocked"])
        self.assertEqual(cfg["pending_decisions"], [])
        self.assertEqual(len(digest), 64)
        self.assertIn("global_iat", cfg["feature_profiles"]["b2_baseline_a_23"]["feature_order"])
        self.assertIn("global_iat", cfg["feature_profiles"]["b2_baseline_b_22"]["feature_order"])
        self.assertIn("extra_field", cfg["excluded_leakage_columns"])

    def test_rejects_unlocked_or_pending_config(self) -> None:
        base_cfg, _ = load_locked_experiment_config(DEFAULT_LOCKED_CONFIG)
        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "bad_config.json"
            bad_cfg = dict(base_cfg)
            bad_cfg["pending_decisions"] = ["DEC-007"]
            bad_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_locked_experiment_config(bad_path)

            bad_cfg2 = dict(base_cfg)
            bad_cfg2["version"] = "1.0.0-draft"
            bad_path.write_text(json.dumps(bad_cfg2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_locked_experiment_config(bad_path)


class TestCfg0VsCfgAIntegration(unittest.TestCase):
    def test_load_prediction_npz_rejects_nan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "nan_preds.npz"
            y_true = np.array([0, 1, 2, 3, 4], dtype=np.int64)
            y_pred = np.array([0, 1, 2, 3, 4], dtype=np.int64)
            y_prob = np.eye(5, dtype=np.float32)
            y_prob[0, 0] = np.nan
            np.savez(npz_path, y_true=y_true, y_pred=y_pred, y_prob=y_prob)
            with self.assertRaises(ValueError):
                load_prediction_npz(npz_path, num_classes=5)

    def test_real_cfg0_and_mock_cfga_pipeline_and_config_sha_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz_path, meta_path = _make_sample_a2_artifacts(root)
            out_dir = root / "out"
            res = evaluate_cfg0_and_cfga(
                config_path=DEFAULT_LOCKED_CONFIG,
                cfg0_npz_path=npz_path,
                cfg0_meta_path=meta_path,
                output_dir=out_dir,
            )
            cfg0_payload = res["cfg0_bundle"]["payload"]
            cmp_payload = res["cmp_bundle"]["payload"]
            self.assertEqual(cfg0_payload["config_sha256"], res["config_sha256"])
            self.assertEqual(cmp_payload["config_sha256"], res["config_sha256"])
            self.assertFalse(cfg0_payload["is_mock_or_sample"])
            self.assertTrue(cmp_payload["is_mock_or_sample"])
            self.assertFalse(res["comparison"]["strictly_comparable"])
            self.assertIn("mismatch:origin", res["comparison"]["comparability_issues"])

    def test_real_cfg0_vs_real_cfga_strict_comparability_and_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            npz_path, meta_path = _make_sample_a2_artifacts(root, manifest_sha="a" * 64)
            res = evaluate_cfg0_and_cfga(
                config_path=DEFAULT_LOCKED_CONFIG,
                cfg0_npz_path=npz_path,
                cfg0_meta_path=meta_path,
                output_dir=root / "out_ok",
                cfg_a_npz_path=npz_path,
                cfg_a_real=True,
                cfg_a_split_manifest_sha256="a" * 64,
            )
            self.assertTrue(res["comparison"]["strictly_comparable"])
            self.assertEqual(res["comparison"]["comparability_issues"], [])
            self.assertFalse(res["cmp_bundle"]["payload"]["is_mock_or_sample"])

            with self.assertRaises(ValueError):
                evaluate_cfg0_and_cfga(
                    config_path=DEFAULT_LOCKED_CONFIG,
                    cfg0_npz_path=npz_path,
                    cfg0_meta_path=meta_path,
                    output_dir=root / "out_bad",
                    cfg_a_npz_path=npz_path,
                    cfg_a_real=True,
                    cfg_a_split_manifest_sha256="f" * 64,
                )

    def test_real_a2_100k_metric_parity_if_present(self) -> None:
        a2_root = PKG_ROOT.parents[1] / "SGOD_P2_W04_A2"
        a2_npz = a2_root / "results" / "w04_a2" / "real_hcrl_100k_test_predictions.npz"
        a2_meta = a2_root / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.meta.json"
        if not a2_npz.is_file() or not a2_meta.is_file():
            self.skipTest("Sibling SGOD_P2_W04_A2 real artifacts not present in this checkout.")
        with tempfile.TemporaryDirectory() as td:
            res = evaluate_cfg0_and_cfga(
                config_path=DEFAULT_LOCKED_CONFIG,
                cfg0_npz_path=a2_npz,
                cfg0_meta_path=a2_meta,
                output_dir=Path(td),
            )
            m = res["cfg0_bundle"]["payload"]["runs"][0]["metrics"]
            self.assertEqual(m["sample_count"], 15002)
            self.assertAlmostEqual(m["accuracy"], 0.994067, places=5)
            self.assertAlmostEqual(m["macro_f1"], 0.972996, places=5)
            self.assertAlmostEqual(m["benign_fpr"], 0.006560, places=5)


if __name__ == "__main__":
    unittest.main()
