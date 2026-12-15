"""Causal 23f (b2_baseline_a_23) & 22f (b2_baseline_b_22) feature builders for SGOD-P2-W05-A2.

Aligned 100% with docs/model_interface.md (v1.0.2) and B2 feature_extraction_spec_v1.md:
- hcrl_frame_18 (18f): can_id_int, dlc, data_0..7, payload_mask_0..7
- b2_baseline_a_23 (23f): hcrl_frame_18 + (inter_arrival_time, global_iat,
  can_id_freq_1s, rolling_mean_iat, rolling_std_iat)
- b2_baseline_b_22 (22f): b2_baseline_a_23 with direct can_id_int column removed

Zero-leakage & B2-aligned temporal rules:
1. Timestamps must be finite and monotonically non-decreasing within each source_file.
2. Temporal state resets at every source_file change AND whenever global gap > 1.0s
   (segment boundary per B2 feature_extraction_spec_v1.md §2).
3. can_id_freq_1s counts past frames in half-open window (cur_ts - 1.0, cur_ts].
4. rolling_mean_iat and rolling_std_iat (sample std, ddof=1) aggregate only defined
   per-ID IAT observations (past-only, W=10); undefined first-frame values are 0.0.
5. StandardScaler statistics (mean, std) are fit strictly on the train split only.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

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


@dataclass(frozen=True)
class ScalerStats:
    """Train-only StandardScaler statistics stored in checkpoint metadata."""

    feature_profile: str
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": "train_only_standard_scaler",
            "feature_profile": self.feature_profile,
            "mean": list(self.mean),
            "std": list(self.std),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ScalerStats:
        mean_raw = data.get("mean")
        std_raw = data.get("std")
        if not isinstance(mean_raw, list) or not isinstance(std_raw, list) or len(mean_raw) != len(std_raw):
            raise ValueError("Invalid scaler_stats: mean and std must be equal-length lists.")
        mean = tuple(float(v) for v in mean_raw)
        std = tuple(float(v) for v in std_raw)
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or any(v <= 0.0 for v in std):
            raise ValueError("Invalid scaler_stats: non-finite values or non-positive std.")
        return cls(feature_profile=str(data.get("feature_profile", "")), mean=mean, std=std)


def build_causal_23_and_22_features(
    x_18: np.ndarray,
    timestamps: np.ndarray,
    source_files: Sequence[str],
    *,
    rolling_window: int = 10,
    freq_window_sec: float = 1.0,
    segment_gap_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal float32 (N, 23) and (N, 22) feature matrices from (N, 18) + timestamps.

    Enforces finite, monotonically non-decreasing timestamps per source_file and resets
    all temporal state at every source_file change or gap > segment_gap_sec (per B2 spec).
    """
    if x_18.ndim != 2 or x_18.shape[1] != 18:
        raise ValueError(f"Expected x_18 shape (N, 18), got {x_18.shape}")
    n = x_18.shape[0]
    if len(timestamps) != n or len(source_files) != n:
        raise ValueError("x_18, timestamps, and source_files must have identical length.")
    if rolling_window < 2:
        raise ValueError(f"rolling_window must be >= 2, got {rolling_window}")
    if freq_window_sec <= 0.0 or segment_gap_sec <= 0.0:
        raise ValueError("freq_window_sec and segment_gap_sec must be > 0.")

    x18_f32 = np.ascontiguousarray(x_18, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(ts).all():
        raise ValueError("Non-finite timestamp (NaN or Inf) encountered.")
    can_ids = np.rint(x18_f32[:, 0]).astype(np.int64)

    temporal = np.zeros((n, 5), dtype=np.float32)

    prev_file: str | None = None
    prev_global_ts: float | None = None
    last_ts_by_id: dict[int, float] = {}
    win_ts_by_id: dict[int, deque[float]] = defaultdict(deque)
    win_iat_by_id: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=rolling_window))

    def _reset_segment() -> None:
        nonlocal prev_global_ts
        prev_global_ts = None
        last_ts_by_id.clear()
        win_ts_by_id.clear()
        win_iat_by_id.clear()

    for idx in range(n):
        cur_file = source_files[idx]
        cur_ts = float(ts[idx])
        cid = int(can_ids[idx])

        if cur_file != prev_file:
            prev_file = cur_file
            _reset_segment()
        elif prev_global_ts is not None:
            if cur_ts < prev_global_ts:
                raise ValueError(
                    f"Non-monotonic timestamp in {cur_file!r} at row {idx}: {cur_ts} < {prev_global_ts}"
                )
            if (cur_ts - prev_global_ts) > segment_gap_sec:
                _reset_segment()

        # 1. global_iat (causal; 0.0 at segment start)
        global_iat = 0.0 if prev_global_ts is None else (cur_ts - prev_global_ts)
        prev_global_ts = cur_ts

        # 2. per-CAN-ID inter_arrival_time (causal; undefined/0.0 on first frame of ID in segment)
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

        # 4 & 5. rolling_mean_iat & rolling_std_iat (sample std ddof=1 over defined IATs only)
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
    x_22 = np.ascontiguousarray(x_23[:, 1:], dtype=np.float32)
    return x_23, x_22


def fit_train_scaler(x_train: np.ndarray, feature_profile: str, *, eps: float = 1e-6) -> ScalerStats:
    """Fit StandardScaler strictly on train split (float64 accumulation, floor std >= eps)."""
    if x_train.ndim != 2 or x_train.shape[0] < 1:
        raise ValueError(f"Expected non-empty 2D x_train, got {x_train.shape}")
    arr = x_train.astype(np.float64, copy=False)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return ScalerStats(
        feature_profile=feature_profile,
        mean=tuple(float(v) for v in mean),
        std=tuple(float(v) for v in std),
    )


def apply_scaler(x: np.ndarray, stats: ScalerStats) -> np.ndarray:
    """Apply pre-fitted train-only StandardScaler returning contiguous float32."""
    mean = np.asarray(stats.mean, dtype=np.float64)
    std = np.asarray(stats.std, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(mean):
        raise ValueError(f"Feature dim mismatch: x has {x.shape}, scaler expects {len(mean)}")
    scaled = (x.astype(np.float64, copy=False) - mean) / std
    out = np.ascontiguousarray(scaled, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite value produced by apply_scaler.")
    return out


def transform_18f_stream_to_profile(
    x_18: np.ndarray,
    timestamps: np.ndarray,
    source_files: Sequence[str],
    feature_profile: str,
    scaler_stats: ScalerStats | Mapping[str, object] | None = None,
) -> np.ndarray:
    """Bridge adapter for B2/B3: convert 18f stream + timestamps into scaled 23f or 22f tensor."""
    x_23, x_22 = build_causal_23_and_22_features(x_18, timestamps, source_files)
    if feature_profile == "b2_baseline_a_23":
        raw = x_23
    elif feature_profile == "b2_baseline_b_22":
        raw = x_22
    else:
        raise ValueError(f"Unsupported profile for 18f->23f/22f bridge: {feature_profile!r}")
    if scaler_stats is None:
        return raw
    stats = scaler_stats if isinstance(scaler_stats, ScalerStats) else ScalerStats.from_dict(scaler_stats)
    return apply_scaler(raw, stats)
