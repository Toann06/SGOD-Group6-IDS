"""Causal sequence_3d feature builder with source_line gap reset & log1p IAT transform (SGOD-P2-W06-A2).

Upgrades over W05-A2 (models/w05_a2/feature_profiles.py) addressing W05-A1 #9 and W05-A4 W01/W04:
1. Preserves exact FEATURE_ORDER_23 (b2_baseline_a_23) and FEATURE_ORDER_22 (b2_baseline_b_22).
2. Resets causal temporal state AND sequence segment boundaries on:
   - source_file change,
   - global timestamp gap > segment_gap_sec (1.0s), OR
   - source_line discontinuity (source_line - prev_source_line > max_line_gap or <= 0).
3. Applies causal log1p + clipping to the 5 temporal features (IATs and frequency) before
   train-only StandardScaler to mitigate IAT 10x burst sensitivity (W05-A4-W04).
4. Provides CausalSequenceDataset yielding strictly past-only (L, F) windows that never cross
   segment boundaries while preserving 1-to-1 sample_ids alignment with W05-A2 (15,002 test rows).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_ORDER_MULTICLASS: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")

FEATURE_ORDER_18: tuple[str, ...] = (
    "can_id_int",
    "dlc",
    "data_0",
    "data_1",
    "data_2",
    "data_3",
    "data_4",
    "data_5",
    "data_6",
    "data_7",
    "payload_mask_0",
    "payload_mask_1",
    "payload_mask_2",
    "payload_mask_3",
    "payload_mask_4",
    "payload_mask_5",
    "payload_mask_6",
    "payload_mask_7",
)

TEMPORAL_FEATURES_5: tuple[str, ...] = (
    "inter_arrival_time",
    "global_iat",
    "can_id_freq_1s",
    "rolling_mean_iat",
    "rolling_std_iat",
)

FEATURE_ORDER_23: tuple[str, ...] = FEATURE_ORDER_18 + TEMPORAL_FEATURES_5
FEATURE_ORDER_22: tuple[str, ...] = FEATURE_ORDER_18[1:] + TEMPORAL_FEATURES_5

DEFAULT_IAT_CLIP_MAX: float = 1.0
DEFAULT_FREQ_CLIP_MAX: float = 5000.0
SCALER_POLICY_W06: str = "train_only_log1p_clip_standard_scaler"


@dataclass(frozen=True)
class SequenceScalerStats:
    """Train-only StandardScaler + deterministic log1p/clip config stored in .meta.json."""

    feature_profile: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    policy: str = SCALER_POLICY_W06
    temporal_transform: str = "log1p_clip"
    iat_clip_max: float = DEFAULT_IAT_CLIP_MAX
    freq_clip_max: float = DEFAULT_FREQ_CLIP_MAX

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "feature_profile": self.feature_profile,
            "temporal_transform": self.temporal_transform,
            "iat_clip_max": float(self.iat_clip_max),
            "freq_clip_max": float(self.freq_clip_max),
            "mean": list(self.mean),
            "std": list(self.std),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SequenceScalerStats:
        mean_raw = data.get("mean")
        std_raw = data.get("std")
        if not isinstance(mean_raw, list) or not isinstance(std_raw, list) or len(mean_raw) != len(std_raw):
            raise ValueError("Invalid scaler_stats: mean and std must be equal-length lists.")
        mean = tuple(float(v) for v in mean_raw)
        std = tuple(float(v) for v in std_raw)
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or any(v <= 0.0 for v in std):
            raise ValueError("Invalid scaler_stats: non-finite values or non-positive std.")
        iat_raw = data.get("iat_clip_max", DEFAULT_IAT_CLIP_MAX)
        freq_raw = data.get("freq_clip_max", DEFAULT_FREQ_CLIP_MAX)
        if not isinstance(iat_raw, (int, float)) or isinstance(iat_raw, bool):
            raise TypeError("Invalid scaler_stats: iat_clip_max must be numeric.")
        if not isinstance(freq_raw, (int, float)) or isinstance(freq_raw, bool):
            raise TypeError("Invalid scaler_stats: freq_clip_max must be numeric.")
        iat_clip = float(iat_raw)
        freq_clip = float(freq_raw)
        if not np.isfinite(iat_clip) or iat_clip <= 0.0 or not np.isfinite(freq_clip) or freq_clip <= 0.0:
            raise ValueError("Invalid scaler_stats: clip bounds must be positive finite floats.")
        return cls(
            feature_profile=str(data.get("feature_profile", "")),
            mean=mean,
            std=std,
            policy=str(data.get("policy", SCALER_POLICY_W06)),
            temporal_transform=str(data.get("temporal_transform", "log1p_clip")),
            iat_clip_max=iat_clip,
            freq_clip_max=freq_clip,
        )


def apply_temporal_log1p_clip(
    x: np.ndarray,
    *,
    iat_clip_max: float = DEFAULT_IAT_CLIP_MAX,
    freq_clip_max: float = DEFAULT_FREQ_CLIP_MAX,
) -> np.ndarray:
    """Apply deterministic log1p(clip(.)) to the last 5 temporal columns of a 23f or 22f array.

    Columns [-5, -4, -2, -1] are IAT metrics (inter_arrival_time, global_iat,
    rolling_mean_iat, rolling_std_iat); column [-3] is can_id_freq_1s.
    """
    if x.ndim != 2 or x.shape[1] not in (22, 23):
        raise ValueError(f"Expected 2D array with 22 or 23 features, got {x.shape}")
    out = np.array(x, dtype=np.float32, copy=True)
    for col_idx in (-5, -4, -2, -1):
        out[:, col_idx] = np.log1p(np.clip(out[:, col_idx], 0.0, iat_clip_max))
    out[:, -3] = np.log1p(np.clip(out[:, -3], 0.0, freq_clip_max))
    if not np.isfinite(out).all():
        raise ValueError("Non-finite value produced by apply_temporal_log1p_clip.")
    return np.ascontiguousarray(out, dtype=np.float32)


def build_causal_23_and_22_with_segments(
    x_18: np.ndarray,
    timestamps: np.ndarray,
    source_files: Sequence[str],
    source_lines: Sequence[int] | np.ndarray | None = None,
    *,
    rolling_window: int = 10,
    freq_window_sec: float = 1.0,
    segment_gap_sec: float = 1.0,
    max_line_gap: int = 1,
    apply_log1p: bool = True,
    iat_clip_max: float = DEFAULT_IAT_CLIP_MAX,
    freq_clip_max: float = DEFAULT_FREQ_CLIP_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal float32 (N, 23), (N, 22), and int64 segment_ids (N,).

    Resets temporal state and increments segment_id whenever:
    - source_file changes,
    - timestamp gap > segment_gap_sec, OR
    - source_lines is provided and (cur_line - prev_line > max_line_gap or cur_line <= prev_line).
    """
    if x_18.ndim != 2 or x_18.shape[1] != 18:
        raise ValueError(f"Expected x_18 shape (N, 18), got {x_18.shape}")
    n = x_18.shape[0]
    if len(timestamps) != n or len(source_files) != n:
        raise ValueError("x_18, timestamps, and source_files must have identical length.")
    if source_lines is not None and len(source_lines) != n:
        raise ValueError("source_lines must have identical length to x_18.")
    if rolling_window < 2:
        raise ValueError(f"rolling_window must be >= 2, got {rolling_window}")
    if freq_window_sec <= 0.0 or segment_gap_sec <= 0.0 or max_line_gap < 1:
        raise ValueError("freq_window_sec, segment_gap_sec must be > 0 and max_line_gap >= 1.")

    x18_f32 = np.ascontiguousarray(x_18, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(ts).all():
        raise ValueError("Non-finite timestamp (NaN or Inf) encountered.")
    can_ids = np.rint(x18_f32[:, 0]).astype(np.int64)

    temporal = np.zeros((n, 5), dtype=np.float32)
    segment_ids = np.zeros(n, dtype=np.int64)

    cur_seg = -1
    prev_file: str | None = None
    prev_line: int | None = None
    prev_global_ts: float | None = None
    last_ts_by_id: dict[int, float] = {}
    win_ts_by_id: dict[int, deque[float]] = defaultdict(deque)
    win_iat_by_id: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=rolling_window))

    def _start_new_segment() -> None:
        nonlocal cur_seg, prev_global_ts
        cur_seg += 1
        prev_global_ts = None
        last_ts_by_id.clear()
        win_ts_by_id.clear()
        win_iat_by_id.clear()

    for idx in range(n):
        cur_file = source_files[idx]
        cur_ts = float(ts[idx])
        cid = int(can_ids[idx])
        cur_line = source_lines[idx] if source_lines is not None else None

        if cur_file != prev_file:
            prev_file = cur_file
            prev_line = cur_line
            _start_new_segment()
        else:
            if prev_global_ts is not None and cur_ts < prev_global_ts:
                raise ValueError(
                    f"Non-monotonic timestamp in {cur_file!r} at row {idx}: {cur_ts} < {prev_global_ts}"
                )
            time_break = prev_global_ts is not None and (cur_ts - prev_global_ts) > segment_gap_sec
            line_break = (
                cur_line is not None
                and prev_line is not None
                and ((cur_line - prev_line) > max_line_gap or cur_line <= prev_line)
            )
            if time_break or line_break:
                _start_new_segment()
            prev_line = cur_line

        segment_ids[idx] = cur_seg

        # 1. global_iat (causal; 0.0 at segment start)
        global_iat = 0.0 if prev_global_ts is None else (cur_ts - prev_global_ts)
        prev_global_ts = cur_ts

        # 2. per-CAN-ID inter_arrival_time
        prev_id_ts = last_ts_by_id.get(cid)
        has_prev_id = prev_id_ts is not None
        id_iat = 0.0 if prev_id_ts is None else (cur_ts - prev_id_ts)
        last_ts_by_id[cid] = cur_ts

        # 3. can_id_freq_1s: half-open window (cur_ts - freq_window_sec, cur_ts]
        ts_q = win_ts_by_id[cid]
        cutoff = cur_ts - freq_window_sec
        while ts_q and ts_q[0] <= cutoff:
            ts_q.popleft()
        ts_q.append(cur_ts)
        freq_1s = float(len(ts_q))

        # 4 & 5. rolling_mean_iat & rolling_std_iat (sample std ddof=1)
        iat_q = win_iat_by_id[cid]
        if has_prev_id:
            iat_q.append(id_iat)
        q_len = len(iat_q)
        if q_len == 0:
            mean_iat = 0.0
            std_iat = 0.0
        elif q_len == 1:
            mean_iat = iat_q[0]
            std_iat = 0.0
        else:
            mean_iat = sum(iat_q) / q_len
            var_iat = sum((v - mean_iat) ** 2 for v in iat_q) / (q_len - 1)
            std_iat = float(np.sqrt(max(0.0, var_iat)))

        temporal[idx, 0] = id_iat
        temporal[idx, 1] = global_iat
        temporal[idx, 2] = freq_1s
        temporal[idx, 3] = mean_iat
        temporal[idx, 4] = std_iat

    if not np.isfinite(temporal).all():
        raise ValueError("Non-finite value encountered in causal temporal features.")

    x_23 = np.ascontiguousarray(np.concatenate([x18_f32, temporal], axis=1), dtype=np.float32)
    if apply_log1p:
        x_23 = apply_temporal_log1p_clip(x_23, iat_clip_max=iat_clip_max, freq_clip_max=freq_clip_max)
    x_22 = np.ascontiguousarray(x_23[:, 1:], dtype=np.float32)
    return x_23, x_22, segment_ids


def fit_sequence_scaler(
    x_train: np.ndarray,
    feature_profile: str,
    *,
    eps: float = 1e-6,
    iat_clip_max: float = DEFAULT_IAT_CLIP_MAX,
    freq_clip_max: float = DEFAULT_FREQ_CLIP_MAX,
) -> SequenceScalerStats:
    """Fit train-only StandardScaler on (already log1p-clipped) 2D training features."""
    if x_train.ndim != 2 or x_train.shape[0] < 1:
        raise ValueError(f"Expected non-empty 2D x_train, got {x_train.shape}")
    arr = x_train.astype(np.float64, copy=False)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return SequenceScalerStats(
        feature_profile=feature_profile,
        mean=tuple(float(v) for v in mean),
        std=tuple(float(v) for v in std),
        iat_clip_max=iat_clip_max,
        freq_clip_max=freq_clip_max,
    )


def apply_sequence_scaler(x: np.ndarray, stats: SequenceScalerStats) -> np.ndarray:
    """Apply pre-fitted train-only StandardScaler returning contiguous float32."""
    mean = np.asarray(stats.mean, dtype=np.float64)
    std = np.asarray(stats.std, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(mean):
        raise ValueError(f"Feature dim mismatch: x has {x.shape}, scaler expects {len(mean)}")
    scaled = (x.astype(np.float64, copy=False) - mean) / std
    out = np.ascontiguousarray(scaled, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite value produced by apply_sequence_scaler.")
    return out


def compute_segment_starts(segment_ids: np.ndarray) -> np.ndarray:
    """For each row index i, return the starting index of its contiguous segment."""
    if segment_ids.ndim != 1 or len(segment_ids) == 0:
        raise ValueError(f"Expected non-empty 1D segment_ids, got {segment_ids.shape}")
    n = len(segment_ids)
    starts = np.zeros(n, dtype=np.int64)
    cur_start = 0
    for i in range(1, n):
        if segment_ids[i] != segment_ids[i - 1]:
            cur_start = i
        starts[i] = cur_start
    return starts


def build_causal_window_at(
    x_2d: np.ndarray,
    seg_starts: np.ndarray,
    idx: int,
    sequence_length: int,
) -> np.ndarray:
    """Extract strictly causal (L, F) window ending at idx, left-padded with 0.0 inside segment."""
    start = max(int(seg_starts[idx]), idx - sequence_length + 1)
    chunk = x_2d[start : idx + 1]
    pad_len = sequence_length - chunk.shape[0]
    if pad_len == 0:
        return np.ascontiguousarray(chunk, dtype=np.float32)
    out = np.zeros((sequence_length, x_2d.shape[1]), dtype=np.float32)
    out[pad_len:] = chunk
    return out


class CausalSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-efficient strictly causal sequence_3d dataset preserving 1-to-1 sample alignment.

    Each item idx returns:
    - x_seq: float32 tensor of shape (L, F) containing frames [max(seg_start, idx-L+1) .. idx],
      left-padded with 0.0 (train mean after StandardScaler) at segment boundaries.
    - y: int64 scalar label for frame idx.
    """

    def __init__(
        self,
        x_2d: np.ndarray,
        y: np.ndarray,
        segment_ids: np.ndarray,
        sequence_length: int = 16,
    ) -> None:
        if x_2d.ndim != 2:
            raise ValueError(f"Expected 2D x_2d, got {x_2d.shape}")
        if len(y) != len(x_2d) or len(segment_ids) != len(x_2d):
            raise ValueError("x_2d, y, and segment_ids must have identical length.")
        if sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {sequence_length}")
        self.x_2d = np.ascontiguousarray(x_2d, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.int64)
        self.segment_ids = np.ascontiguousarray(segment_ids, dtype=np.int64)
        self.seg_starts = compute_segment_starts(self.segment_ids)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        win = build_causal_window_at(self.x_2d, self.seg_starts, index, self.sequence_length)
        return torch.from_numpy(win), torch.tensor(int(self.y[index]), dtype=torch.long)


def materialize_causal_sequences(
    x_2d: np.ndarray,
    segment_ids: np.ndarray,
    sequence_length: int = 16,
) -> np.ndarray:
    """Vectorized builder producing exact (N, L, F) float32 causal windows (bit-identical to CausalSequenceDataset)."""
    if x_2d.ndim != 2:
        raise ValueError(f"Expected 2D x_2d, got {x_2d.shape}")
    if len(segment_ids) != len(x_2d):
        raise ValueError("x_2d and segment_ids must have identical length.")
    if sequence_length < 2:
        raise ValueError(f"sequence_length must be >= 2, got {sequence_length}")

    x_f32 = np.ascontiguousarray(x_2d, dtype=np.float32)
    seg_starts = compute_segment_starts(np.asarray(segment_ids, dtype=np.int64))
    n = x_f32.shape[0]
    row_idx = np.arange(n, dtype=np.int64)[:, None]
    offsets = np.arange(-(sequence_length - 1), 1, dtype=np.int64)[None, :]
    gather_idx = row_idx + offsets  # (N, L)
    valid_mask = gather_idx >= seg_starts[:, None]
    safe_idx = np.where(valid_mask, gather_idx, 0)
    out = x_f32[safe_idx]
    out = np.where(valid_mask[:, :, None], out, np.float32(0.0))
    return np.ascontiguousarray(out, dtype=np.float32)
