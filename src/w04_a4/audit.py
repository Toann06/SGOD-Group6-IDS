"""SGOD-P2-W04-A4: Edge-input validation guardrails and prediction reliability audit.

Owner: A4 (Nguyen Quoc Viet) — Phase 2, Week 4 (v1.0)
Checks:
- Input contract: 2D float32 tensor (B >= 1, 18), exact hcrl_frame_18 feature_order,
  0 NaN/Inf, raw 11-bit CAN bounds or fixed_scaled [0, 1] bounds, binary payload_mask {0, 1},
  and DLC <-> payload_mask / padding consistency.
- Label contract: 1D int64 tensor (B,), values in [0, num_classes - 1].
- Output contract: 2D float32 finite logits (B, num_classes) -> normalized softmax probabilities.
- Prediction reliability: Accuracy, error count, ECE (10-bin), Brier score,
  high-confidence errors (conf >= 0.9), confusion matrix, per-class recall & FNR.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

ORDER: list[str] = [
    "can_id_int",
    "dlc",
    *[f"data_{i}" for i in range(8)],
    *[f"payload_mask_{i}" for i in range(8)],
]
ALLOWED_DOMAINS: tuple[str, ...] = ("raw_11bit", "fixed_scaled")


def validate(
    x: torch.Tensor,
    y: torch.Tensor,
    order: Sequence[str],
    domain: str,
    *,
    num_classes: int = 5,
    check_dlc_mask_consistency: bool = True,
) -> None:
    """Validate CAN-bus feature tensor x and label tensor y against edge/domain bounds."""
    if (
        not torch.is_tensor(x)
        or x.dtype != torch.float32
        or x.ndim != 2
        or x.shape[0] < 1
        or x.shape[1] != len(ORDER)
    ):
        raise ValueError("input contract: expected 2D non-empty float32 tensor with 18 features.")

    if list(order) != ORDER:
        raise ValueError("feature order mismatch against canonical hcrl_frame_18.")

    if not torch.isfinite(x).all():
        raise ValueError("nonfinite input: tensor contains NaN or Inf.")

    if domain not in ALLOWED_DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {ALLOWED_DOMAINS}.")

    limits = (
        torch.tensor([2047.0, 8.0, *([255.0] * 8), *([1.0] * 8)], dtype=torch.float32, device=x.device)
        if domain == "raw_11bit"
        else torch.ones(len(ORDER), dtype=torch.float32, device=x.device)
    )
    if ((x < 0.0) | (x > limits)).any():
        raise ValueError(f"range violation for domain={domain!r}.")

    masks = x[:, 10:18]
    if not ((masks == 0.0) | (masks == 1.0)).all():
        raise ValueError("mask violation: payload_mask_0..7 must be binary {0, 1}.")

    if check_dlc_mask_consistency and domain == "raw_11bit":
        dlc = x[:, 1]
        if not torch.equal(dlc, torch.floor(dlc)):
            raise ValueError("dlc violation: raw_11bit dlc must be an integer in [0, 8].")
        byte_idx = torch.arange(8, device=x.device, dtype=torch.float32).unsqueeze(0)
        expected_mask = (byte_idx < dlc.unsqueeze(1)).to(dtype=torch.float32)
        if not torch.equal(masks, expected_mask):
            raise ValueError("dlc_mask_consistency violation: payload_mask does not match dlc.")
        padded_bytes = x[:, 2:10] * (1.0 - expected_mask)
        if not torch.equal(padded_bytes, torch.zeros_like(padded_bytes)):
            raise ValueError("dlc_padding violation: bytes at index >= dlc must be 0.")

    if (
        not torch.is_tensor(y)
        or y.dtype != torch.int64
        or y.shape != (x.shape[0],)
        or ((y < 0) | (y >= num_classes)).any()
    ):
        raise ValueError(f"label contract: expected 1D int64 tensor in [0, {num_classes - 1}].")


def predict_checked(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    order: Sequence[str],
    domain: str,
    *,
    num_classes: int = 5,
    check_dlc_mask_consistency: bool = True,
) -> torch.Tensor:
    """Run guarded model inference verifying input contract and output logits contract."""
    validate(
        x,
        y,
        order,
        domain,
        num_classes=num_classes,
        check_dlc_mask_consistency=check_dlc_mask_consistency,
    )
    model.eval()
    with torch.no_grad():
        logits = model(x)

    if (
        not torch.is_tensor(logits)
        or logits.shape != (x.shape[0], num_classes)
        or logits.dtype != torch.float32
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("output contract: model logits must be finite float32 (B, num_classes).")
    return logits.softmax(dim=-1)


def reliability(
    y: np.ndarray,
    pred: np.ndarray,
    p: np.ndarray,
    *,
    num_classes: int = 5,
    high_conf_threshold: float = 0.9,
) -> dict[str, Any]:
    """Compute prediction reliability & calibration metrics (ECE-10, Brier, high-conf errors)."""
    if (
        y.dtype != np.int64
        or pred.dtype != np.int64
        or y.ndim != 1
        or pred.shape != y.shape
        or len(y) == 0
        or p.ndim != 2
        or p.shape != (len(y), num_classes)
        or not np.isfinite(p).all()
        or np.any((p < 0.0) | (p > 1.0))
        or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5, rtol=0.0)
        or np.any((y < 0) | (y >= num_classes))
        or not np.array_equal(pred, p.argmax(axis=1))
    ):
        raise ValueError("prediction contract violation in (y, pred, p).")

    conf = p.max(axis=1)
    correct = y == pred
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (y, pred), 1)

    bins = np.minimum((conf * 10.0).astype(int), 9)
    ece = float(
        sum(
            float(np.mean(bins == idx))
            * abs(float(correct[bins == idx].mean()) - float(conf[bins == idx].mean()))
            for idx in range(10)
            if bool((bins == idx).any())
        )
    )
    one_hot = np.eye(num_classes, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p.astype(np.float64) - one_hot) ** 2, axis=1)))

    support = cm.sum(axis=1)
    recall = [float(cm[i, i] / support[i]) if support[i] > 0 else None for i in range(num_classes)]
    fnr = [None if r is None else float(1.0 - r) for r in recall]

    return {
        "n": len(y),
        "accuracy": float(correct.mean()),
        "errors": int((~correct).sum()),
        "mean_confidence": float(conf.mean()),
        "ece_10": ece,
        "brier": brier,
        "high_confidence_threshold": high_conf_threshold,
        "high_confidence_errors": int(((conf >= high_conf_threshold) & ~correct).sum()),
        "confusion_matrix": cm.tolist(),
        "recall": recall,
        "fnr": fnr,
        "support": support.tolist(),
    }
