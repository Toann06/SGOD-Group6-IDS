"""Automated unit & artifact-integrity tests for SGOD-P2-W06-A4 (runs self-contained from repo root)."""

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

from scripts.w06_a4.run_fp_fn_bias_analysis import (
    analyze_prediction_npz,
    run_w06_a4_analysis,
    sha256_file,
    validate_raw_can_sequence_batch,
)

FEATURE_ORDER_23: list[str] = (
    ["can_id_int", "dlc"]
    + [f"data_{i}" for i in range(8)]
    + [f"payload_mask_{i}" for i in range(8)]
    + ["inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat"]
)


class TestW06A4SequenceGuard(unittest.TestCase):
    def test_valid_3d_sequence_window_passes(self) -> None:
        x_seq = np.zeros((4, 8, 23), dtype=np.float32)
        x_seq[:, :, 0] = 512.0  # can_id_int
        x_seq[:, :, 1] = 8.0  # dlc
        x_seq[:, :, 10:18] = 1.0  # payload_mask_0..7
        validate_raw_can_sequence_batch(x_seq, FEATURE_ORDER_23)

    def test_rejects_bad_ndim_empty_nan_and_dlc_mismatch_in_3d(self) -> None:
        x_ok = np.zeros((2, 4, 23), dtype=np.float32)
        x_ok[:, :, 1] = 8.0
        x_ok[:, :, 10:18] = 1.0

        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_ok.reshape(8, 23), FEATURE_ORDER_23)
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_ok[:0], FEATURE_ORDER_23)

        x_nan = x_ok.copy()
        x_nan[0, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_nan, FEATURE_ORDER_23)

        x_bad_dlc = x_ok.copy()
        x_bad_dlc[1, 0, 1] = 9.0
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_bad_dlc, FEATURE_ORDER_23)

        x_bad_mask = x_ok.copy()
        x_bad_mask[0, 1, 1] = 4.0  # masks still 1.0
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_bad_mask, FEATURE_ORDER_23)

        # P2-02: Schema guards reject empty feature_order, duplicate names, and missing CAN columns
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(np.zeros((2, 4, 0), dtype=np.float32), [])
        dup_cols = ["dlc", "dlc", *FEATURE_ORDER_23[2:]]
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_ok, dup_cols)
        renamed_cols = ["can_id_int", "not_dlc", *FEATURE_ORDER_23[2:]]
        with self.assertRaises(ValueError):
            validate_raw_can_sequence_batch(x_bad_dlc, renamed_cols)


class TestW06A4AnalysisAndArtifacts(unittest.TestCase):
    def test_analyze_real_w05_mlp_22f_detects_dos_fnr_and_normal_to_fuzzy(self) -> None:
        npz_path = REPO_ROOT / "results" / "w05_a2" / "predictions_22f_seed42.npz"
        metrics, y_true, y_pred = analyze_prediction_npz(npz_path)
        self.assertEqual(len(y_true), 15002)
        self.assertEqual(len(y_pred), 15002)
        self.assertGreater(metrics["normal_to_fuzzy_fp"], 0)
        self.assertGreater(metrics["dos_fn_count"], 0)
        self.assertGreater(metrics["dos_fnr"], 0.0)

    def test_run_w06_a4_analysis_end_to_end_on_synthetic_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            w05_dir = tmp_dir / "w05"
            w06_dir = tmp_dir / "w06"
            out_dir = tmp_dir / "out"
            w05_dir.mkdir()
            w06_dir.mkdir()

            y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
            sample_ids = np.array([f"SYNTH:row_{i}" for i in range(len(y_true))])
            y_pred_clean = y_true.copy()
            y_prob_clean = np.full((12, 5), 0.025, dtype=np.float32)
            for i, yt in enumerate(y_true):
                y_prob_clean[i, yt] = 0.90

            for ftag in ("23f", "22f"):
                for seed in (42, 43, 44):
                    np.savez_compressed(
                        w05_dir / f"predictions_{ftag}_seed{seed}.npz",
                        y_true=y_true,
                        y_pred=y_pred_clean,
                        y_prob=y_prob_clean,
                        sample_ids=sample_ids,
                    )
            for model in ("cnn1d", "lstm"):
                for ftag in ("23f", "22f"):
                    for seed in (42, 43, 44):
                        np.savez_compressed(
                            w06_dir / f"predictions_{model}_{ftag}_seed{seed}.npz",
                            y_true=y_true,
                            y_pred=y_pred_clean,
                            y_prob=y_prob_clean,
                            sample_ids=sample_ids,
                        )

            rep = run_w06_a4_analysis(w05_a2_dir=w05_dir, w06_a2_dir=w06_dir, output_dir=out_dir)
            self.assertEqual(len(rep["per_model_aggregate"]), 6)
            sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(sums_lines), 4)
            for line in sums_lines:
                digest, fname = line.split("  ", 1)
                self.assertEqual(sha256_file(out_dir / fname), digest)

            # P1-03: Swapping two same-label sample_ids must fail closed
            swapped_ids = sample_ids.copy()
            swapped_ids[0], swapped_ids[1] = swapped_ids[1], swapped_ids[0]
            np.savez_compressed(
                w06_dir / "predictions_cnn1d_23f_seed43.npz",
                y_true=y_true,
                y_pred=y_pred_clean,
                y_prob=y_prob_clean,
                sample_ids=swapped_ids,
            )
            with self.assertRaisesRegex(ValueError, "SAMPLE_IDS_MISMATCH"):
                run_w06_a4_analysis(w05_a2_dir=w05_dir, w06_a2_dir=w06_dir, output_dir=out_dir)

            # P1-03: Duplicate sample_ids must fail closed
            dup_ids = sample_ids.copy()
            dup_ids[1] = dup_ids[0]
            np.savez_compressed(
                w06_dir / "predictions_cnn1d_23f_seed43.npz",
                y_true=y_true,
                y_pred=y_pred_clean,
                y_prob=y_prob_clean,
                sample_ids=dup_ids,
            )
            with self.assertRaisesRegex(ValueError, "SAMPLE_IDS_DUPLICATE"):
                run_w06_a4_analysis(w05_a2_dir=w05_dir, w06_a2_dir=w06_dir, output_dir=out_dir)

    def test_exported_w06_a4_artifacts_pass_hygiene_and_sha256(self) -> None:
        res_dir = REPO_ROOT / "results" / "w06_a4"
        sums_path = res_dir / "SHA256SUMS.txt"
        self.assertTrue(sums_path.is_file(), "results/w06_a4/SHA256SUMS.txt missing")

        sums_lines = sums_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(sums_lines), 4)
        for line in sums_lines:
            digest, fname = line.split("  ", 1)
            fpath = res_dir / fname
            raw = fpath.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {fname}")
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {fname}")
            self.assertIsNone(re.search(r"[A-Za-z]:\\", raw.decode("utf-8")), f"Local path leaked in {fname}")
            self.assertEqual(sha256_file(fpath), digest)

        with (res_dir / "fp_fn_per_model_summary.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = {r["experiment"]: r for r in csv.DictReader(fh)}
        self.assertEqual(set(rows.keys()), {"mlp_23f", "mlp_22f", "cnn1d_23f", "cnn1d_22f", "lstm_23f", "lstm_22f"})
        self.assertLess(float(rows["cnn1d_23f"]["benign_fpr_mean"]), float(rows["mlp_23f"]["benign_fpr_mean"]))
        self.assertLess(float(rows["cnn1d_22f"]["dos_fnr_mean"]), float(rows["mlp_22f"]["dos_fnr_mean"]))

        mat = json.loads((res_dir / "w05_weakness_resolution_matrix.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mat["w05_weakness_status"]), 6)
        self.assertEqual(len(mat["new_w06_biases_identified"]), 3)


if __name__ == "__main__":
    unittest.main()

