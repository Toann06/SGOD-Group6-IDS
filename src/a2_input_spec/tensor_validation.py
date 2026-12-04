"""Tensor shape, dtype, finiteness, and label bounds validation."""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd


class TensorValidationError(ValueError):
    """Raised when an input or target tensor violates the IDS tensor specification."""


def validate_feature_tensor(
    tensor: np.ndarray,
    expected_n_features: int,
    expected_dtype: np.dtype = np.dtype(np.float32),
    allow_single_1d: bool = True,
    allow_sequence_3d: bool = False,
    expected_seq_len: Optional[int] = None,
) -> None:
    """Validate feature tensor shape, dtype, and finiteness."""
    if not isinstance(tensor, np.ndarray):
        raise TensorValidationError(
            f"Expected numpy.ndarray for feature tensor, got {type(tensor).__name__}."
        )
    if tensor.dtype != np.dtype(expected_dtype):
        raise TensorValidationError(
            f"Feature tensor dtype mismatch: expected {expected_dtype}, got {tensor.dtype}."
        )
    if tensor.size == 0:
        raise TensorValidationError("Feature tensor is empty (size == 0).")
    if not np.issubdtype(tensor.dtype, np.number):
        raise TensorValidationError(
            f"Feature tensor dtype must be numeric, got {tensor.dtype}."
        )
    if not np.isfinite(tensor).all():
        raise TensorValidationError("Feature tensor contains NaN or +/-Inf values.")

    if tensor.ndim == 1:
        if not allow_single_1d:
            raise TensorValidationError(
                f"1D tensor shape {tensor.shape} is disallowed; expected 2D (batch_size, {expected_n_features})."
            )
        if tensor.shape[0] != expected_n_features:
            raise TensorValidationError(
                f"1D feature tensor length mismatch: expected ({expected_n_features},), got {tensor.shape}."
            )
    elif tensor.ndim == 2:
        if tensor.shape[0] <= 0 or tensor.shape[1] != expected_n_features:
            raise TensorValidationError(
                f"2D feature tensor shape mismatch: expected (batch_size, {expected_n_features}), got {tensor.shape}."
            )
    elif tensor.ndim == 3:
        if not allow_sequence_3d:
            raise TensorValidationError(
                f"3D sequence tensor shape {tensor.shape} received, but sequence mode is disabled."
            )
        if tensor.shape[2] != expected_n_features:
            raise TensorValidationError(
                f"3D tensor feature dim mismatch: expected {expected_n_features}, got {tensor.shape[2]}."
            )
        if expected_seq_len is not None and tensor.shape[1] != expected_seq_len:
            raise TensorValidationError(
                f"3D tensor sequence_length mismatch: expected {expected_seq_len}, got {tensor.shape[1]}."
            )
    else:
        raise TensorValidationError(
            f"Unsupported tensor rank ndim={tensor.ndim} (shape={tensor.shape})."
        )


def validate_label_tensor(
    labels: np.ndarray,
    num_classes: int,
    expected_batch_size: Optional[int] = None,
    expected_dtype: np.dtype = np.dtype(np.int64),
) -> None:
    """Validate label tensor shape, dtype, and class index range."""
    if not isinstance(labels, np.ndarray):
        raise TensorValidationError(
            f"Expected numpy.ndarray for label tensor, got {type(labels).__name__}."
        )
    if labels.dtype != np.dtype(expected_dtype):
        raise TensorValidationError(
            f"Label tensor dtype mismatch: expected {expected_dtype}, got {labels.dtype}."
        )
    if labels.ndim != 1 or labels.size == 0:
        raise TensorValidationError(
            f"Label tensor must be non-empty 1D (batch_size,), got shape {labels.shape}."
        )
    if expected_batch_size is not None and labels.shape[0] != expected_batch_size:
        raise TensorValidationError(
            f"Batch size mismatch between X ({expected_batch_size}) and y ({labels.shape[0]})."
        )
    if (labels < 0).any() or (labels >= num_classes).any():
        raise TensorValidationError(
            f"Label indices out of bounds [0, {num_classes - 1}]: "
            f"min={int(labels.min())}, max={int(labels.max())}."
        )


def validate_tensor_pair(
    X: np.ndarray,
    y: np.ndarray,
    expected_n_features: int,
    num_classes: int,
    allow_sequence_3d: bool = False,
    expected_seq_len: Optional[int] = None,
) -> None:
    """Validate paired (X, y) tensors before model training or evaluation."""
    validate_feature_tensor(
        X,
        expected_n_features=expected_n_features,
        allow_single_1d=False,
        allow_sequence_3d=allow_sequence_3d,
        expected_seq_len=expected_seq_len,
    )
    validate_label_tensor(
        y,
        num_classes=num_classes,
        expected_batch_size=X.shape[0],
    )


def validate_model_output_contract(
    logits: np.ndarray,
    targets: np.ndarray,
    task_mode: Literal["binary", "multiclass"],
    num_classes: int,
) -> None:
    """Validate model output logits shape/dtype against IDS task_mode and target contract.

    - binary     : allows (B,), (B, 1) for BCEWithLogitsLoss OR (B, 2) for CrossEntropyLoss.
    - multiclass : requires (B, C) where C == num_classes >= 2 for CrossEntropyLoss.
    """
    if not isinstance(logits, np.ndarray):
        raise TensorValidationError(
            f"Expected numpy.ndarray for logits, got {type(logits).__name__}."
        )
    if logits.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TensorValidationError(
            f"Logits dtype must be float32 or float64, got {logits.dtype}."
        )
    if logits.size == 0 or not np.isfinite(logits).all():
        raise TensorValidationError("Logits tensor must be non-empty and finite.")

    validate_label_tensor(targets, num_classes=num_classes, expected_batch_size=logits.shape[0])

    if task_mode == "binary":
        if num_classes != 2:
            raise TensorValidationError(
                f"Binary task_mode requires num_classes=2, got {num_classes}."
            )
        valid_1d = logits.ndim == 1
        valid_2d = logits.ndim == 2 and logits.shape[1] in (1, 2)
        if not (valid_1d or valid_2d):
            raise TensorValidationError(
                f"Binary logits must have shape (B,), (B, 1), or (B, 2); got {logits.shape}."
            )
    elif task_mode == "multiclass":
        if num_classes < 2:
            raise TensorValidationError(
                f"Multiclass task_mode requires num_classes >= 2, got {num_classes}."
            )
        if logits.ndim != 2 or logits.shape[1] != num_classes:
            raise TensorValidationError(
                f"Multiclass logits shape mismatch: expected (B, {num_classes}), got {logits.shape}."
            )
    else:
        raise TensorValidationError(f"Unsupported task_mode: {task_mode!r}")


def _boundary_token(val: object) -> object:
    """Normalize metadata cell values so missing values compare deterministically."""
    if pd.isna(val):
        return ("__NA__",)
    return val


def build_causal_3d_sequences(
    X_2d: np.ndarray,
    y_1d: np.ndarray,
    seq_len: int,
    num_classes: int,
    metadata_df: Optional[pd.DataFrame] = None,
    gap_seconds: float = 1.0,
    require_boundary_metadata: bool = False,
    group_columns: Tuple[str, ...] = (
        "source_file",
        "split",
        "segment_id",
        "session_id",
        "flow_id",
        "group_id",
        "client_id",
    ),
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct optional 3D causal sequences (B_seq, L, d) without crossing split/source/session/gap.

    Each window [t - seq_len + 1 .. t] gets the label y_1d[t] of the latest frame in that window.
    Windows never cross source_file, split, segment_id, session/flow/group/client boundaries,
    backward timestamps, or gaps > gap_seconds.
    """
    if seq_len < 1:
        raise TensorValidationError(f"seq_len must be >= 1, got {seq_len}.")
    validate_tensor_pair(
        X_2d,
        y_1d,
        expected_n_features=X_2d.shape[1] if X_2d.ndim == 2 else -1,
        num_classes=num_classes,
        allow_sequence_3d=False,
    )
    n_rows, n_features = X_2d.shape
    if require_boundary_metadata:
        if metadata_df is None or metadata_df.empty:
            raise TensorValidationError(
                "Boundary metadata_df is required when require_boundary_metadata=True."
            )
        has_any_boundary_col = any(
            c in metadata_df.columns for c in (*group_columns, "timestamp")
        )
        if not has_any_boundary_col:
            raise TensorValidationError(
                "metadata_df lacks boundary columns (source_file/split/segment_id/session_id/timestamp)."
            )

    if metadata_df is not None and len(metadata_df) != n_rows:
        raise TensorValidationError(
            f"metadata_df row count ({len(metadata_df)}) must match X_2d ({n_rows})."
        )

    active_group_cols = (
        [c for c in group_columns if c in metadata_df.columns]
        if metadata_df is not None
        else []
    )
    group_arrays = (
        {col: [_boundary_token(v) for v in metadata_df[col].tolist()] for col in active_group_cols}
        if metadata_df is not None
        else {}
    )
    has_ts = metadata_df is not None and "timestamp" in metadata_df.columns
    if has_ts and metadata_df is not None:
        ts_raw = metadata_df["timestamp"]
        ts_arr = pd.to_numeric(ts_raw, errors="coerce").to_numpy(dtype=np.float64)
        if np.isnan(ts_arr).any() or not np.isfinite(ts_arr).all():
            raise TensorValidationError(
                "metadata_df['timestamp'] contains non-numeric, NaN, or +/-Inf values."
            )
    else:
        ts_arr = None

    # Identify contiguous valid run start indices
    run_start = 0
    windows_x = []
    windows_y = []
    for i in range(n_rows):
        if i > 0 and metadata_df is not None:
            boundary = any(group_arrays[col][i] != group_arrays[col][i - 1] for col in active_group_cols)
            if not boundary and ts_arr is not None:
                dt = ts_arr[i] - ts_arr[i - 1]
                if not np.isfinite(dt) or dt < 0.0 or dt > gap_seconds:
                    boundary = True
            if boundary:
                run_start = i

        if (i - run_start + 1) >= seq_len:
            windows_x.append(X_2d[i - seq_len + 1 : i + 1])
            windows_y.append(y_1d[i])

    if not windows_x:
        raise TensorValidationError(
            f"No valid causal 3D sequences of length L={seq_len} could be formed within boundaries."
        )

    X_3d = np.stack(windows_x, axis=0).astype(np.float32, copy=False)
    y_seq = np.asarray(windows_y, dtype=np.int64)
    validate_tensor_pair(
        X_3d,
        y_seq,
        expected_n_features=n_features,
        num_classes=num_classes,
        allow_sequence_3d=True,
        expected_seq_len=seq_len,
    )
    return X_3d, y_seq
