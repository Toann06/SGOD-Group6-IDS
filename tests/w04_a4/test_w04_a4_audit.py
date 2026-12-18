"""Comprehensive 30-test edge-input & prediction reliability suite for SGOD-P2-W04-A4 (v1.0)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w04_a4.audit import ORDER, predict_checked, reliability, validate


class _DummyGoodModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 5), dtype=torch.float32)


class _DummyNaNModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.shape[0], 5), dtype=torch.float32)
        out[0, 0] = float("nan")
        return out


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x = torch.zeros(2, 18, dtype=torch.float32)
        self.y = torch.tensor([0, 4], dtype=torch.int64)
        self.order = ORDER.copy()

    def check(self) -> None:
        validate(self.x, self.y, self.order, "raw_11bit")

    # --- Original 22 edge-input tests (preserved 100% from v0.1) ---
    def test_valid(self) -> None:
        self.check()

    def test_scaled(self) -> None:
        validate(self.x, self.y, self.order, "fixed_scaled")

    def test_order(self) -> None:
        self.order[0], self.order[1] = self.order[1], self.order[0]
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_order(self) -> None:
        self.order = []
        with self.assertRaises(ValueError):
            self.check()

    def test_shape(self) -> None:
        self.x = self.x[:, :17]
        with self.assertRaises(ValueError):
            self.check()

    def test_rank(self) -> None:
        self.x = self.x.unsqueeze(0)
        with self.assertRaises(ValueError):
            self.check()

    def test_empty(self) -> None:
        self.x = self.x[:0]
        self.y = self.y[:0]
        with self.assertRaises(ValueError):
            self.check()

    def test_dtype(self) -> None:
        self.x = self.x.double()
        with self.assertRaises(ValueError):
            self.check()

    def test_label_dtype(self) -> None:
        self.y = self.y.float()
        with self.assertRaises(ValueError):
            self.check()

    def test_label_shape(self) -> None:
        self.y = self.y[:, None]
        with self.assertRaises(ValueError):
            self.check()

    def test_label_negative(self) -> None:
        self.y[0] = -1
        with self.assertRaises(ValueError):
            self.check()

    def test_label_upper(self) -> None:
        self.y[0] = 5
        with self.assertRaises(ValueError):
            self.check()

    def test_unknown_domain(self) -> None:
        with self.assertRaises(ValueError):
            validate(self.x, self.y, self.order, "unknown")

    def test_nan(self) -> None:
        self.x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.check()

    def test_inf(self) -> None:
        self.x[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            self.check()

    def test_neg_inf(self) -> None:
        self.x[0, 0] = -float("inf")
        with self.assertRaises(ValueError):
            self.check()

    def test_can(self) -> None:
        self.x[0, 0] = 2048.0
        with self.assertRaises(ValueError):
            self.check()

    def test_dlc(self) -> None:
        self.x[0, 1] = 9.0
        with self.assertRaises(ValueError):
            self.check()

    def test_byte(self) -> None:
        self.x[0, 1] = 1.0
        self.x[0, 10] = 1.0
        self.x[0, 2] = 256.0
        with self.assertRaises(ValueError):
            self.check()

    def test_negative(self) -> None:
        self.x[0, 2] = -1.0
        with self.assertRaises(ValueError):
            self.check()

    def test_mask(self) -> None:
        self.x[0, 10] = 0.5
        with self.assertRaises(ValueError):
            self.check()

    def test_scaled_range(self) -> None:
        self.x[0, 2] = 1.1
        with self.assertRaises(ValueError):
            validate(self.x, self.y, self.order, "fixed_scaled")

    # --- 3 NEW DLC <-> payload_mask & padding consistency tests ---
    def test_dlc_mask_consistency_valid(self) -> None:
        self.x[0, 1] = 4.0
        self.x[0, 2:6] = torch.tensor([10.0, 20.0, 0.0, 255.0])
        self.x[0, 10:14] = 1.0
        self.check()

    def test_dlc_mask_missing_inside_dlc_rejected(self) -> None:
        self.x[0, 1] = 4.0
        self.x[0, 10:13] = 1.0  # payload_mask_3 left at 0 despite dlc=4
        with self.assertRaises(ValueError):
            self.check()

    def test_dlc_nonzero_padding_outside_dlc_rejected(self) -> None:
        self.x[0, 1] = 2.0
        self.x[0, 10:12] = 1.0
        self.x[0, 4] = 7.0  # data_2 non-zero despite dlc=2
        with self.assertRaises(ValueError):
            self.check()

    # --- 2 NEW predict_checked() tests ---
    def test_predict_checked_valid_probabilities(self) -> None:
        probs = predict_checked(_DummyGoodModel(), self.x, self.y, self.order, "raw_11bit")
        self.assertEqual(tuple(probs.shape), (2, 5))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5))

    def test_predict_checked_rejects_nonfinite_logits(self) -> None:
        with self.assertRaises(ValueError):
            predict_checked(_DummyNaNModel(), self.x, self.y, self.order, "raw_11bit")

    # --- 3 NEW reliability() tests ---
    def test_reliability_metrics_and_high_conf_errors(self) -> None:
        y = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        p = np.array(
            [
                [0.95, 0.02, 0.01, 0.01, 0.01],  # correct
                [0.92, 0.05, 0.01, 0.01, 0.01],  # high-conf error (pred=0, true=1)
                [0.05, 0.05, 0.80, 0.05, 0.05],  # correct
                [0.05, 0.05, 0.05, 0.80, 0.05],  # correct
                [0.05, 0.05, 0.05, 0.05, 0.80],  # correct
            ],
            dtype=np.float32,
        )
        pred = p.argmax(axis=1).astype(np.int64)
        res = reliability(y, pred, p)
        self.assertEqual(res["n"], 5)
        self.assertAlmostEqual(res["accuracy"], 0.8, places=6)
        self.assertEqual(res["errors"], 1)
        self.assertEqual(res["high_confidence_errors"], 1)
        self.assertGreaterEqual(res["ece_10"], 0.0)
        self.assertGreaterEqual(res["brier"], 0.0)

    def test_reliability_rejects_nan_or_bad_prob_sum(self) -> None:
        y = np.array([0, 1], dtype=np.int64)
        p = np.array([[0.5, 0.5, 0.0, 0.0, 0.0], [np.nan, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        pred = np.array([0, 4], dtype=np.int64)
        with self.assertRaises(ValueError):
            reliability(y, pred, p)

    def test_reliability_rejects_pred_argmax_mismatch(self) -> None:
        y = np.array([0, 1], dtype=np.int64)
        p = np.array([[0.8, 0.2, 0.0, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0, 0.0]], dtype=np.float32)
        pred_wrong = np.array([1, 1], dtype=np.int64)
        with self.assertRaises(ValueError):
            reliability(y, pred_wrong, p)


if __name__ == "__main__":
    unittest.main()
