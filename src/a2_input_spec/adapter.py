"""Adapter bridging B1/B2 HCRL normalized data into A2 canonical model features.

Key technical contributions discovered during B1/B2 audit:
1. Parses `can_id` and `data_0..data_7` safely whether encoded as 2-char hex strings
   (B1 `preprocess.py` & B2 `can_parser.py` output) OR integers (mock / synthetic fixtures).
   This explicitly avoids B2 `feature_extraction.py`'s silent bug where
   `pd.to_numeric("fe")` becomes NaN -> 0.0 and `"10"` becomes decimal 10 instead of 0x10=16.
2. Enforces DLC-aware padding (`i >= dlc` -> value=0.0, payload_mask_i=0) while rejecting
   unexpected non-empty payload values beyond `dlc` unless explicitly permitted.
3. Normalizes B1 (`observed_flag`/`inferred_from_source`) vs B2 (`observed`/`inferred`)
   `label_provenance` metadata without leaking provenance into features.
4. Supports causal-only temporal features with strict boundary resets (`source_file`, `split`,
   `segment_id`, gap > `gap_seconds`, timestamp decrease) AND chunked streaming state so
   chunked streaming matches single-shot execution bit-for-bit without loading huge CSVs in RAM.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from src.a2_input_spec.feature_config import EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS

HEX_ID_RE = re.compile(r"^(?:0[xX])?([0-9A-Fa-f]+)$")
HEX_BYTE_RE = re.compile(r"^(?:0[xX])?([0-9A-Fa-f]{1,2})$")

PayloadEncodingMode = Literal["auto", "hex", "decimal"]
WithinDlcMissingPolicy = Literal["reject", "mark_missing"]
CanIdEncodingStrategy = Literal["domain_29bit", "type_separated", "domain_11bit_strict"]


class AdapterParseError(ValueError):
    """Raised when normalized B1/B2 CAN fields violate format or range rules."""


@dataclass
class AdapterReport:
    """Audit summary of adaptation from raw/normalized B1/B2 columns to model features."""

    row_count: int
    can_id_mode: str  # "hex_and_or_int"
    payload_encoding_detected: str  # "hex_str", "numeric", "mixed", "empty_only"
    payload_encoding_config: str = "auto"
    encoding_ambiguous: bool = False
    within_dlc_missing_policy: str = "reject"
    standard_11bit_count: int = 0
    extended_29bit_count: int = 0
    within_dlc_missing_bytes: int = 0
    outside_dlc_padding_slots: int = 0
    provenance_counts: Dict[str, int] = field(default_factory=dict)
    boundary_resets: int = 0


@dataclass
class StreamingTemporalState:
    """State preserved across consecutive streaming chunks of the same CAN stream."""

    last_source: Optional[str] = None
    last_split: Optional[str] = None
    last_segment: Optional[int] = None
    last_global_ts: Optional[float] = None
    last_ts_by_id: Dict[str, float] = field(default_factory=dict)
    iat_history_by_id: Dict[str, Deque[float]] = field(default_factory=dict)
    ts_window_by_id: Dict[str, Deque[float]] = field(default_factory=dict)

    def reset_histories(self) -> None:
        self.last_global_ts = None
        self.last_ts_by_id.clear()
        self.iat_history_by_id.clear()
        self.ts_window_by_id.clear()


@dataclass
class AdaptedBatch:
    """Output of adapting a normalized chunk or DataFrame cleanly separating X, target, metadata."""

    features_df: pd.DataFrame
    metadata_df: pd.DataFrame
    target_df: pd.DataFrame
    report: AdapterReport
    missing_within_dlc_mask: Optional[np.ndarray] = None


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def classify_can_id_frame_type(can_id_int: int) -> Literal["standard_11bit", "extended_29bit"]:
    """Classify integer CAN ID into Standard (11-bit, 0..0x7FF) or Extended (29-bit)."""
    if can_id_int < 0 or can_id_int > 0x1FFFFFFF:
        raise AdapterParseError(f"CAN ID out of [0, 0x1FFFFFFF]: {can_id_int}")
    return "standard_11bit" if can_id_int <= 0x7FF else "extended_29bit"


def encode_can_id_fixed_domain(
    can_id_int: int,
    strategy: CanIdEncodingStrategy = "type_separated",
    is_extended: Optional[bool] = None,
) -> Tuple[float, float]:
    """Scale 11-bit/29-bit CAN ID deterministically to [0.0, 1.0] (PROPOSED helper).

    Returns `(is_extended_flag, scaled_can_id)`:
    - `'type_separated'` (PROPOSED): divides 11-bit IDs by 2047.0 (`is_extended_flag=0.0`)
      and 29-bit IDs by 536870911.0 (`is_extended_flag=1.0`), avoiding >1.0 overflow.
    - `'domain_29bit'` (PROPOSED): divides all IDs uniformly by 536870911.0 (`0x1FFFFFFF`).
    - `'domain_11bit_strict'`: accepts standard 11-bit only (`<= 0x7FF`) and divides by 2047.0.
    """
    if isinstance(can_id_int, bool) or not isinstance(can_id_int, (int, np.integer)):
        raise AdapterParseError(f"CAN ID must be an integer, got {can_id_int!r}")
    cid = int(can_id_int)
    if cid < 0 or cid > 0x1FFFFFFF:
        raise AdapterParseError(f"CAN ID out of [0, 0x1FFFFFFF]: {cid}")

    inferred_ext = classify_can_id_frame_type(cid) == "extended_29bit"
    if is_extended is False and inferred_ext:
        raise AdapterParseError(f"CAN ID {cid} exceeds 11-bit limit 2047 with is_extended=False.")
    ext_flag = inferred_ext if is_extended is None else bool(is_extended)

    if strategy == "domain_11bit_strict":
        if ext_flag or cid > 0x7FF:
            raise AdapterParseError(
                f"CAN ID {cid} is extended 29-bit (>2047), forbidden under 'domain_11bit_strict'."
            )
        return 0.0, float(cid / 2047.0)
    if strategy == "domain_29bit":
        return (1.0 if ext_flag else 0.0), float(cid / float(0x1FFFFFFF))
    if strategy == "type_separated":
        denom = float(0x1FFFFFFF) if ext_flag else 2047.0
        return (1.0 if ext_flag else 0.0), float(cid / denom)
    raise AdapterParseError(f"Unsupported CAN ID encoding strategy: {strategy!r}")


def encode_can_id_bit_vector(can_id_int: int, width: Literal[11, 29] = 29) -> np.ndarray:
    """Encode CAN ID into an MSB-first binary float32 vector of shape `(width,)` (PROPOSED)."""
    if width not in (11, 29):
        raise AdapterParseError(f"CAN ID bit width must be 11 or 29, got {width}.")
    if isinstance(can_id_int, bool) or not isinstance(can_id_int, (int, np.integer)):
        raise AdapterParseError(f"CAN ID must be an integer, got {can_id_int!r}")
    cid = int(can_id_int)
    max_val = (1 << width) - 1
    if cid < 0 or cid > max_val:
        raise AdapterParseError(f"CAN ID {cid} out of {width}-bit range [0, {max_val}].")
    bits = [(cid >> shift) & 1 for shift in range(width - 1, -1, -1)]
    return np.asarray(bits, dtype=np.float32)


def parse_can_id_value(
    val: Any,
    allow_extended: bool = True,
    base: Literal["auto", "hex", "dec"] = "auto",
) -> int:
    """Parse CAN ID from hex ('043f', '0x043f') or int/decimal string [0, 0x1FFFFFFF]."""
    if _is_missing_scalar(val) or isinstance(val, bool):
        raise AdapterParseError(f"Invalid or missing can_id: {val!r}")
    if isinstance(val, (int, np.integer)):
        if base == "hex":
            raise AdapterParseError(f"Expected hex string for can_id under base='hex', got int {val!r}")
        cid = int(val)
    elif isinstance(val, (float, np.floating)):
        if base == "hex" or not math.isfinite(float(val)) or abs(float(val) % 1.0) > 1e-9:
            raise AdapterParseError(f"Invalid float can_id: {val!r}")
        cid = int(val)
    else:
        s = str(val).strip()
        if base == "dec":
            if not s.isdigit():
                raise AdapterParseError(f"Invalid decimal can_id: {val!r}")
            cid = int(s, 10)
        else:
            m = HEX_ID_RE.fullmatch(s)
            if not m:
                raise AdapterParseError(f"Invalid hex can_id: {val!r}")
            cid = int(m.group(1), 16)

    max_id = 0x1FFFFFFF if allow_extended else 0x7FF
    if not (0 <= cid <= max_id):
        raise AdapterParseError(
            f"can_id {cid} out of valid range [0, {max_id}] (allow_extended={allow_extended})."
        )
    return cid


def parse_payload_byte_value(
    val: Any,
    prefer_hex_strings: bool = True,
    payload_encoding: PayloadEncodingMode = "auto",
) -> Tuple[Optional[float], str]:
    """Parse one payload slot into [0.0..255.0] or None if empty/NaN.

    Args:
        val: Raw scalar cell value.
        prefer_hex_strings: Heuristic fallback for string values when `payload_encoding='auto'`.
        payload_encoding: Explicit encoding contract ('auto', 'hex', or 'decimal').

    Returns:
        `(parsed_float_or_None, detected_kind)` where kind is `'null'`, `'numeric'`, or `'hex_str'`.
    """
    if payload_encoding not in ("auto", "hex", "decimal"):
        raise AdapterParseError(
            f"Unsupported payload_encoding={payload_encoding!r}. Valid: 'auto', 'hex', 'decimal'."
        )
    if _is_missing_scalar(val):
        return None, "null"
    if isinstance(val, bool):
        raise AdapterParseError(f"Boolean is invalid for CAN payload byte: {val!r}")
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        if not (0 <= ival <= 255):
            raise AdapterParseError(f"Payload byte int out of range [0, 255]: {ival}")
        return float(ival), "numeric"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval) or abs(fval % 1.0) > 1e-9 or not (0.0 <= fval <= 255.0):
            raise AdapterParseError(f"Invalid float payload byte: {val!r}")
        return float(int(round(fval))), "numeric"

    s = str(val).strip()
    if payload_encoding == "hex":
        m = HEX_BYTE_RE.fullmatch(s)
        if not m:
            raise AdapterParseError(
                f"Invalid payload byte {val!r} under explicit payload_encoding='hex'."
            )
        return float(int(m.group(1), 16)), "hex_str"

    if payload_encoding == "decimal":
        if s.lower().startswith("0x") or any(ch in "abcdefABCDEF" for ch in s):
            raise AdapterParseError(
                f"Hex token {val!r} is forbidden under explicit payload_encoding='decimal'."
            )
        try:
            fval = float(s)
        except ValueError as exc:
            raise AdapterParseError(
                f"Unparseable payload byte {val!r} under explicit payload_encoding='decimal'."
            ) from exc
        if not math.isfinite(fval) or abs(fval % 1.0) > 1e-9 or not (0.0 <= fval <= 255.0):
            raise AdapterParseError(f"Out-of-range/fractional payload byte: {val!r}")
        return float(int(round(fval))), "numeric"

    if prefer_hex_strings:
        if s.lower().startswith("0x"):
            m = HEX_BYTE_RE.fullmatch(s)
            if not m:
                raise AdapterParseError(f"Invalid hex payload byte: {val!r}")
            return float(int(m.group(1), 16)), "hex_str"
        # B1 normalized CSV / B2 can_parser use 2-char hex ("01", "10", "fe")
        if re.fullmatch(r"[0-9A-Fa-f]{2}", s):
            return float(int(s, 16)), "hex_str"
        # Decimal strings from integer CSVs ("255", "18.0", "5")
        try:
            fval = float(s)
        except ValueError as exc:
            raise AdapterParseError(f"Unparseable payload byte string: {val!r}") from exc
        if not math.isfinite(fval) or abs(fval % 1.0) > 1e-9 or not (0.0 <= fval <= 255.0):
            raise AdapterParseError(f"Out-of-range/fractional payload byte: {val!r}")
        return float(int(round(fval))), "numeric"

    try:
        fval = float(s)
        if math.isfinite(fval) and abs(fval % 1.0) <= 1e-9 and 0.0 <= fval <= 255.0:
            return float(int(round(fval))), "numeric"
    except ValueError:
        pass
    m = HEX_BYTE_RE.fullmatch(s)
    if not m:
        raise AdapterParseError(f"Invalid payload byte: {val!r}")
    return float(int(m.group(1), 16)), "hex_str"


def normalize_provenance_value(raw: Any) -> str:
    """Map B1 and B2 provenance conventions into an auditable summary token."""
    if _is_missing_scalar(raw):
        return "unspecified"
    s = str(raw).strip().lower()
    if s in ("observed_flag", "observed"):
        return "observed"
    if s in ("inferred_from_source", "inferred"):
        return "inferred"
    return f"other:{s}"


def compute_causal_temporal_features(
    df: pd.DataFrame,
    gap_seconds: float = 1.0,
    iat_window: int = 10,
    freq_window_s: float = 1.0,
    state: Optional[StreamingTemporalState] = None,
) -> Tuple[pd.DataFrame, int, StreamingTemporalState]:
    """Compute B2-compatible causal temporal features with strict boundary/gap resets.

    Boundaries that trigger complete temporal history reset:
    - source_file change (if column present)
    - split change (if column present)
    - explicit segment_id change (if column present)
    - timestamp delta > gap_seconds or timestamp delta < 0 (monotonicity break)
    """
    if "timestamp" not in df.columns:
        raise AdapterParseError(
            "Cannot compute temporal features without 'timestamp' column."
        )

    st = state if state is not None else StreamingTemporalState()
    ts_vals = pd.to_numeric(df["timestamp"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(ts_vals).all():
        raise AdapterParseError("Timestamp column contains NaN or Inf values.")

    can_id_keys = df["can_id"].astype(str).str.strip().str.lower().tolist()
    sources = (
        df["source_file"].astype(str).tolist()
        if "source_file" in df.columns
        else [None] * len(df)
    )
    splits = (
        df["split"].astype(str).tolist()
        if "split" in df.columns
        else [None] * len(df)
    )
    segments = (
        pd.to_numeric(df["segment_id"], errors="raise").astype(int).tolist()
        if "segment_id" in df.columns
        else [None] * len(df)
    )

    n = len(df)
    iat_arr = np.full(n, np.nan, dtype=np.float64)
    global_iat_arr = np.full(n, np.nan, dtype=np.float64)
    freq_arr = np.full(n, np.nan, dtype=np.float64)
    mean_arr = np.full(n, np.nan, dtype=np.float64)
    std_arr = np.full(n, np.nan, dtype=np.float64)
    resets = 0

    for idx in range(n):
        ts = float(ts_vals[idx])
        cid = can_id_keys[idx]
        src = sources[idx]
        spl = splits[idx]
        seg = segments[idx]

        boundary_changed = (
            (src is not None and st.last_source is not None and src != st.last_source)
            or (spl is not None and st.last_split is not None and spl != st.last_split)
            or (seg is not None and st.last_segment is not None and seg != st.last_segment)
        )
        gap_or_backward = False
        if not boundary_changed and st.last_global_ts is not None:
            delta_global = ts - st.last_global_ts
            if delta_global < 0.0 or delta_global > gap_seconds:
                gap_or_backward = True

        if boundary_changed or gap_or_backward:
            st.reset_histories()
            resets += 1

        # Global IAT
        if st.last_global_ts is not None:
            global_iat_arr[idx] = ts - st.last_global_ts
        st.last_global_ts = ts

        # Per-ID IAT & rolling stats (matching pandas Series.rolling(window, min_periods=1).std(ddof=1))
        prev_id_ts = st.last_ts_by_id.get(cid)
        if prev_id_ts is not None:
            id_iat = ts - prev_id_ts
            iat_arr[idx] = id_iat
            hist = st.iat_history_by_id.setdefault(cid, deque(maxlen=iat_window))
            hist.append(id_iat)
            vals = np.fromiter(hist, dtype=np.float64)
            mean_arr[idx] = float(vals.mean())
            if len(vals) >= 2:
                std_arr[idx] = float(vals.std(ddof=1))
        st.last_ts_by_id[cid] = ts

        # Causal frequency in (ts - freq_window_s, ts]
        win = st.ts_window_by_id.setdefault(cid, deque())
        win.append(ts)
        lo = ts - freq_window_s
        while win and win[0] <= lo:
            win.popleft()
        freq_arr[idx] = float(len(win))

        st.last_source = src
        st.last_split = spl
        st.last_segment = seg

    temp_df = pd.DataFrame(
        {
            "inter_arrival_time": iat_arr,
            "global_iat": global_iat_arr,
            "can_id_freq_1s": freq_arr,
            "rolling_mean_iat": mean_arr,
            "rolling_std_iat": std_arr,
        },
        index=df.index,
    )
    return temp_df, resets, st


def adapt_normalized_to_features(
    df: pd.DataFrame,
    include_can_id: bool = True,
    include_temporal: bool = False,
    strict_padding: bool = True,
    payload_encoding: PayloadEncodingMode = "auto",
    strict_encoding: bool = False,
    within_dlc_missing_policy: WithinDlcMissingPolicy = "reject",
    gap_seconds: float = 1.0,
    iat_window: int = 10,
    freq_window_s: float = 1.0,
    state: Optional[StreamingTemporalState] = None,
) -> Tuple[AdaptedBatch, Optional[StreamingTemporalState]]:
    """Convert B1/B2 normalized DataFrame cleanly into X features, metadata, and targets."""
    if df.empty:
        raise AdapterParseError("Input normalized DataFrame is empty (0 rows).")
    if payload_encoding not in ("auto", "hex", "decimal"):
        raise AdapterParseError(
            f"Unsupported payload_encoding={payload_encoding!r}. Valid: 'auto', 'hex', 'decimal'."
        )
    if within_dlc_missing_policy not in ("reject", "mark_missing"):
        raise AdapterParseError(
            f"Unsupported within_dlc_missing_policy={within_dlc_missing_policy!r}. "
            "Valid: 'reject', 'mark_missing'."
        )
    for req in ("can_id", "dlc"):
        if req not in df.columns:
            raise AdapterParseError(f"Missing required normalized column '{req}'.")

    # Determine hex vs numeric preference consistently across byte columns
    hex_explicit_tokens = 0
    decimal_only_tokens = 0
    ambiguous_2digit_tokens = 0
    num_byte_tokens = 0
    for i in range(8):
        col = f"data_{i}"
        if col in df.columns:
            for val in df[col]:
                if _is_missing_scalar(val):
                    continue
                if isinstance(val, (int, float, np.integer, np.floating)):
                    num_byte_tokens += 1
                elif isinstance(val, str):
                    s = val.strip()
                    if s.lower().startswith("0x"):
                        hex_explicit_tokens += 1
                    elif re.fullmatch(r"[0-9A-Fa-f]{2}", s) and any(
                        ch in "abcdefABCDEF" for ch in s
                    ):
                        hex_explicit_tokens += 1
                    elif re.fullmatch(r"[0-9]{2}", s):
                        ambiguous_2digit_tokens += 1
                    elif not re.fullmatch(r"[0-9A-Fa-f]{2}", s) and (
                        len(s) >= 3 or "." in s
                    ):
                        try:
                            fval = float(s)
                            if (
                                math.isfinite(fval)
                                and abs(fval % 1.0) <= 1e-9
                                and 0.0 <= fval <= 255.0
                            ):
                                decimal_only_tokens += 1
                        except ValueError:
                            pass

    encoding_ambiguous = (
        payload_encoding == "auto"
        and hex_explicit_tokens == 0
        and decimal_only_tokens == 0
        and num_byte_tokens == 0
        and ambiguous_2digit_tokens > 0
    )
    if payload_encoding == "auto" and hex_explicit_tokens > 0 and decimal_only_tokens > 0:
        raise AdapterParseError(
            "Conflicting mixed payload encodings: explicit hex tokens ('0x..' or a-f) "
            "cannot be combined with non-hex decimal strings in the same batch."
        )
    if payload_encoding == "auto" and strict_encoding and encoding_ambiguous:
        raise AdapterParseError(
            "Ambiguous 2-digit payload byte tokens encountered under payload_encoding='auto' "
            "with strict_encoding=True. Specify explicit payload_encoding='hex' or 'decimal'."
        )

    any_object_bytes = any(
        (f"data_{i}" in df.columns and not pd.api.types.is_numeric_dtype(df[f"data_{i}"]))
        for i in range(8)
    )
    if payload_encoding == "hex":
        prefer_hex = True
    elif payload_encoding == "decimal":
        prefer_hex = False
    elif hex_explicit_tokens > 0:
        prefer_hex = True
    elif decimal_only_tokens > 0 or num_byte_tokens > 0:
        prefer_hex = False
    else:
        prefer_hex = any_object_bytes

    n = len(df)
    can_id_ints = np.array([parse_can_id_value(v) for v in df["can_id"]], dtype=np.int64)
    std_count = int((can_id_ints <= 0x7FF).sum())
    ext_count = int(n - std_count)

    dlc_series = pd.to_numeric(df["dlc"], errors="raise")
    if dlc_series.isna().any() or not np.isfinite(dlc_series.to_numpy(dtype=np.float64)).all():
        raise AdapterParseError("DLC column contains NaN/Inf.")
    dlc_arr = dlc_series.to_numpy(dtype=np.float64)
    if (np.abs(dlc_arr % 1.0) > 1e-9).any():
        raise AdapterParseError("DLC must be integer.")
    dlc_int = dlc_arr.astype(np.int64)
    if (dlc_int < 0).any() or (dlc_int > 8).any():
        raise AdapterParseError(f"DLC out of [0, 8] range: min={dlc_int.min()}, max={dlc_int.max()}")

    data_matrix = np.zeros((n, 8), dtype=np.float32)
    mask_matrix = np.zeros((n, 8), dtype=np.int8)
    missing_within_dlc_matrix = np.zeros((n, 8), dtype=bool)
    kinds_seen = set()
    within_missing = 0
    outside_padding = 0

    for i in range(8):
        col = f"data_{i}"
        col_vals = df[col].tolist() if col in df.columns else [None] * n
        for row_idx in range(n):
            d = int(dlc_int[row_idx])
            parsed_val, kind = parse_payload_byte_value(
                col_vals[row_idx],
                prefer_hex_strings=prefer_hex,
                payload_encoding=payload_encoding,
            )
            if kind != "null":
                kinds_seen.add(kind)
            if i < d:
                if parsed_val is None:
                    within_missing += 1
                    if within_dlc_missing_policy == "reject":
                        raise AdapterParseError(
                            f"Missing payload byte at data_{i} within DLC={d} at row {row_idx}. "
                            "Refusing to silently fill 0x00."
                        )
                    mask_matrix[row_idx, i] = 0
                    data_matrix[row_idx, i] = np.float32(np.nan)
                    missing_within_dlc_matrix[row_idx, i] = True
                else:
                    mask_matrix[row_idx, i] = 1
                    data_matrix[row_idx, i] = np.float32(parsed_val)
            else:
                mask_matrix[row_idx, i] = 0
                outside_padding += 1
                if parsed_val is not None and strict_padding and parsed_val != 0.0:
                    raise AdapterParseError(
                        f"Non-zero payload byte {parsed_val} found at data_{i} >= dlc ({d}) at row {row_idx}."
                    )
                data_matrix[row_idx, i] = np.float32(0.0)

    feat_dict: Dict[str, Any] = {}
    if include_can_id:
        feat_dict["can_id_int"] = can_id_ints.astype(np.float32)
    feat_dict["dlc"] = dlc_int.astype(np.float32)
    for i in range(8):
        feat_dict[f"data_{i}"] = data_matrix[:, i]
    for i in range(8):
        feat_dict[f"payload_mask_{i}"] = mask_matrix[:, i].astype(np.float32)

    features_df = pd.DataFrame(feat_dict, index=df.index)

    resets = 0
    next_state = state
    if include_temporal:
        temp_df, resets, next_state = compute_causal_temporal_features(
            df,
            gap_seconds=gap_seconds,
            iat_window=iat_window,
            freq_window_s=freq_window_s,
            state=state,
        )
        features_df = pd.concat([features_df, temp_df], axis=1)

    target_cols = [c for c in ("label", "attack_type", "flag_raw") if c in df.columns]
    metadata_cols = [
        c
        for c in EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS
        if c in df.columns and c not in target_cols
    ]

    prov_counts: Dict[str, int] = {}
    if "label_provenance" in df.columns:
        for p in df["label_provenance"]:
            norm_p = normalize_provenance_value(p)
            prov_counts[norm_p] = prov_counts.get(norm_p, 0) + 1

    encoding_desc = (
        "empty_only"
        if not kinds_seen
        else ("mixed" if len(kinds_seen) > 1 else next(iter(kinds_seen)))
    )
    report = AdapterReport(
        row_count=n,
        can_id_mode="hex_and_or_int",
        payload_encoding_detected=encoding_desc,
        payload_encoding_config=payload_encoding,
        encoding_ambiguous=encoding_ambiguous,
        within_dlc_missing_policy=within_dlc_missing_policy,
        standard_11bit_count=std_count,
        extended_29bit_count=ext_count,
        within_dlc_missing_bytes=within_missing,
        outside_dlc_padding_slots=outside_padding,
        provenance_counts=prov_counts,
        boundary_resets=resets,
    )

    batch = AdaptedBatch(
        features_df=features_df,
        metadata_df=df[metadata_cols].copy() if metadata_cols else pd.DataFrame(index=df.index),
        target_df=df[target_cols].copy() if target_cols else pd.DataFrame(index=df.index),
        report=report,
        missing_within_dlc_mask=(
            missing_within_dlc_matrix if within_missing > 0 else None
        ),
    )
    return batch, next_state


def stream_normalized_csv(
    csv_path: str | Path,
    chunksize: int = 50_000,
    include_can_id: bool = True,
    include_temporal: bool = False,
    payload_encoding: PayloadEncodingMode = "auto",
    strict_encoding: bool = False,
    within_dlc_missing_policy: WithinDlcMissingPolicy = "reject",
    gap_seconds: float = 1.0,
    iat_window: int = 10,
    freq_window_s: float = 1.0,
) -> Iterator[AdaptedBatch]:
    """Stream a B1 normalized CSV in chunks without loading the entire file into RAM."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Normalized CSV not found: {path}")

    state: Optional[StreamingTemporalState] = (
        StreamingTemporalState() if include_temporal else None
    )
    # Read with dtype=str so hex strings like "0130" or "05" are never stripped of leading zeros
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str, keep_default_na=True):
        batch, state = adapt_normalized_to_features(
            chunk,
            include_can_id=include_can_id,
            include_temporal=include_temporal,
            payload_encoding=payload_encoding,
            strict_encoding=strict_encoding,
            within_dlc_missing_policy=within_dlc_missing_policy,
            gap_seconds=gap_seconds,
            iat_window=iat_window,
            freq_window_s=freq_window_s,
            state=state,
        )
        yield batch
