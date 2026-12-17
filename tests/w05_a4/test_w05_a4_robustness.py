"""Automated unit and integration tests for SGOD-P2-W05-A4 (robustness, CAN ID sensitivity, W06 weaknesses)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.w05_a4.run_robustness_and_error_audit import (
    load_verified_mlp_checkpoint,
    mlp_forward_probs,
    run_input_guard_probes,
    run_w05_a4_audit,
    sha256_file,
    standardize_features,
    validate_raw_can_batch,
)


class TestW05A4CheckpointsAndGuards(unittest.TestCase):
    def test_both_a2_best_checkpoints_pass_sha256_and_state_dict_verification(self) -> None:
        for fname in ("mlp_b2_baseline_a_23_best", "mlp_b2_baseline_b_22_best"):
            ckpt = REPO_ROOT / "checkpoints" / "w05_a2" / f"{fname}.pt"
            meta_path = REPO_ROOT / "checkpoints" / "w05_a2" / f"{fname}.meta.json"
            sd, meta, backend = load_verified_mlp_checkpoint(ckpt, meta_path)
            self.assertEqual(len(sd), 10)
            self.assertTrue(meta["checkpoint_frozen"])
            self.assertIn(backend, ("torch_weights_only", "numpy_zip_verified"))

            # Verify deterministic repeat forward pass
            n_feat = int(meta["n_features"])
            x = np.zeros((4, n_feat), dtype=np.float32)
            p1 = mlp_forward_probs(sd, standardize_features(x, meta["scaler_stats"]))
            p2 = mlp_forward_probs(sd, standardize_features(x, meta["scaler_stats"]))
            self.assertEqual(p1.shape, (4, 5))
            self.assertTrue(np.array_equal(p1, p2))
            self.assertTrue(np.all(np.isfinite(p1)))
            self.assertTrue(np.allclose(p1.sum(axis=1), 1.0, atol=1e-5))

    def test_input_guards_reject_all_invalid_edge_cases(self) -> None:
        for fname in ("mlp_b2_baseline_a_23_best", "mlp_b2_baseline_b_22_best"):
            meta_path = REPO_ROOT / "checkpoints" / "w05_a2" / f"{fname}.meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            guards = run_input_guard_probes(list(meta["feature_order"]))
            self.assertTrue(all(v == "REJECTED" for v in guards.values()), f"Guard leak: {guards}")

    def test_validate_raw_can_batch_accepts_clean_valid_batch(self) -> None:
        meta_path = REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        order = list(meta["feature_order"])
        x = np.zeros((2, len(order)), dtype=np.float32)
        col = {name: i for i, name in enumerate(order)}
        x[:, col["can_id_int"]] = 320.0
        x[:, col["dlc"]] = 4.0
        for b in range(4):
            x[:, col[f"payload_mask_{b}"]] = 1.0
            x[:, col[f"data_{b}"]] = 42.0
        validate_raw_can_batch(x, order)

    def test_validate_raw_can_batch_rejects_fractional_id_dlc_and_payload(self) -> None:
        meta_path = REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        order = list(meta["feature_order"])
        col = {name: i for i, name in enumerate(order)}

        def _valid_batch() -> np.ndarray:
            arr = np.zeros((2, len(order)), dtype=np.float32)
            arr[:, col["can_id_int"]] = 320.0
            arr[:, col["dlc"]] = 4.0
            for b in range(4):
                arr[:, col[f"payload_mask_{b}"]] = 1.0
                arr[:, col[f"data_{b}"]] = 42.0
            return arr

        for bad_col, bad_val in (("can_id_int", 1.5), ("dlc", 7.5), ("data_0", 1.5)):
            x_bad = _valid_batch()
            x_bad[0, col[bad_col]] = bad_val
            with self.assertRaises(ValueError, msg=f"Should reject fractional {bad_col}={bad_val}"):
                validate_raw_can_batch(x_bad, order)


class TestW05A4EndToEndAudit(unittest.TestCase):
    def test_end_to_end_audit_parity_with_a2_and_lf_sha256_outputs(self) -> None:
        a2_csv = REPO_ROOT / "results" / "w05_a2" / "w05_a2_ablation_summary.csv"
        with a2_csv.open("r", encoding="utf-8", newline="") as fh:
            a2_rows = {row["feature_profile"]: row for row in csv.DictReader(fh)}

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "w05_a4"
            rep = run_w05_a4_audit(repo_root=REPO_ROOT, output_dir=out_dir)

            agg = rep["real_3seed_error_audit"]["per_profile_aggregate"]
            for profile in ("b2_baseline_a_23", "b2_baseline_b_22"):
                self.assertAlmostEqual(
                    agg[profile]["accuracy_mean"],
                    float(a2_rows[profile]["test_accuracy_mean"]),
                    places=5,
                )
                self.assertAlmostEqual(
                    agg[profile]["macro_f1_mean"],
                    float(a2_rows[profile]["test_macro_f1_mean"]),
                    places=5,
                )
                self.assertAlmostEqual(
                    agg[profile]["benign_fpr_mean"],
                    float(a2_rows[profile]["test_benign_fpr_mean"]),
                    places=5,
                )
                self.assertAlmostEqual(
                    agg[profile]["per_class"]["fuzzy"]["recall_mean"],
                    float(a2_rows[profile]["test_fuzzy_recall_mean"]),
                    places=5,
                )

            # Verify CAN ID sensitivity: 23f flips under CAN ID shuffle; 22f is 0% invariant
            pert_rows = rep["live_perturbation_robustness"]["results"]
            r_23_shuf = next(
                r for r in pert_rows
                if r["feature_profile"] == "b2_baseline_a_23" and r["scenario"] == "can_id_random_11bit_shuffle"
            )
            r_22_inv = next(
                r for r in pert_rows
                if r["feature_profile"] == "b2_baseline_b_22" and r["scenario"] == "can_id_removed_invariance_check"
            )
            self.assertGreater(r_23_shuf["prediction_flip_rate"], 0.0)
            self.assertEqual(r_22_inv["prediction_flip_rate"], 0.0)

            # Verify weakness catalog structure
            catalog = json.loads((out_dir / "weakness_catalog_w06.json").read_text(encoding="utf-8"))
            self.assertEqual(len(catalog["weaknesses"]), 6)
            for item in catalog["weaknesses"]:
                self.assertIn(item["severity"], ("HIGH", "MEDIUM", "LOW"))
                self.assertTrue(item["w06_recommendation_for_a2"])

            # Verify LF normalization & SHA256SUMS.txt integrity
            sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(sums_lines), 4)
            for line in sums_lines:
                digest, fname = line.split("  ", 1)
                fpath = out_dir / fname
                self.assertNotIn(b"\r\n", fpath.read_bytes())
                self.assertEqual(sha256_file(fpath), digest)


if __name__ == "__main__":
    unittest.main()

