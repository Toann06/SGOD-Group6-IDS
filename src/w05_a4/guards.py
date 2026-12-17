"""Strict raw CAN batch input guardrails for SGOD-P2-W05-A4."""

from __future__ import annotations

import numpy as np


def _is_integer_valued(arr: np.ndarray) -> bool:
    return bool(np.all(np.equal(np.mod(arr, 1.0), 0.0)))


def validate_raw_can_batch(
    x_raw: np.ndarray,
    feature_order: list[str],
) -> None:
    """Strict input guard checking dtype, finiteness, dimensionality, integer CAN fields & mask consistency."""
    if not isinstance(x_raw, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(x_raw).__name__}")
    if x_raw.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {x_raw.shape}")
    if x_raw.shape[0] == 0:
        raise ValueError("Empty batch (N == 0) is rejected")
    if x_raw.shape[1] != len(feature_order):
        raise ValueError(f"Feature dim mismatch: expected {len(feature_order)}, got {x_raw.shape[1]}")
    if x_raw.dtype != np.float32:
        raise TypeError(f"Expected float32 input, got {x_raw.dtype}")
    if not np.all(np.isfinite(x_raw)):
        raise ValueError("Non-finite values (NaN/Inf) detected in input batch")

    col_idx = {name: idx for idx, name in enumerate(feature_order)}
    if "can_id_int" in col_idx:
        cid = x_raw[:, col_idx["can_id_int"]]
        if not _is_integer_valued(cid):
            raise ValueError("can_id_int must be integer-valued")
        if np.any(cid < 0.0) or np.any(cid > 2047.0):
            raise ValueError("can_id_int out of valid 11-bit CAN range [0, 2047]")
    if "dlc" in col_idx:
        dlc = x_raw[:, col_idx["dlc"]]
        if not _is_integer_valued(dlc):
            raise ValueError("dlc must be integer-valued")
        if np.any(dlc < 0.0) or np.any(dlc > 8.0):
            raise ValueError("dlc out of valid CAN 2.0 range [0, 8]")
        for byte_i in range(8):
            m_name = f"payload_mask_{byte_i}"
            d_name = f"data_{byte_i}"
            if m_name in col_idx:
                mask_vals = x_raw[:, col_idx[m_name]]
                expected_mask = (dlc > byte_i).astype(np.float32)
                if not np.allclose(mask_vals, expected_mask, atol=1e-5):
                    raise ValueError(f"dlc/payload_mask inconsistency at byte {byte_i}")
            if d_name in col_idx:
                bvals = x_raw[:, col_idx[d_name]]
                if not _is_integer_valued(bvals):
                    raise ValueError(f"{d_name} must be integer-valued byte")
                if np.any(bvals < 0.0) or np.any(bvals > 255.0):
                    raise ValueError(f"{d_name} out of valid byte range [0, 255]")
