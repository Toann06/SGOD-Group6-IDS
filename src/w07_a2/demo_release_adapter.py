"""SGOD-P2-W07-A2: Phase 2 Demo Model Release Adapter, Canonical Sample IDs, 3D CAN Guard & Calibration Policy.

Directly addresses open handover items from W06-A1 (#55), W06-A2 (#51), W06-A3 (#49), W06-A4 (v1.2):
- Canonical (source_file, int(source_line)) sample ID normalization without <U64 truncation (W06-A1 G1).
- Fail-closed 3D raw CAN sequence input guard (N, L, F) at Demo inference entry (W05-A4-W05).
- Unified sequence_3d & frame_2d Demo/FL model adapter ready for B3/C2 FLServer & C3 serialization.
- Extended Validation-only Temperature Scaling sweep (T=1.0 vs T=0.400 vs fine grid [0.15, 2.00])
  with transparent ECE-10 vs conf>=0.90 trade-off reporting (W06-A2 P2-01, W06-A1 §5).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from models.w05_a2.mlp_model import verify_checkpoint as verify_w05_checkpoint
from models.w06_a2.sequence_features import (
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    SequenceScalerStats,
    apply_sequence_scaler,
    apply_temporal_log1p_clip,
)
from models.w06_a2.sequence_models import (
    compute_state_dict_sha256,
)
from models.w06_a2.sequence_models import (
    verify_checkpoint as verify_w06_checkpoint,
)

CLASS_ORDER_MULTICLASS: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")

DEMO_RELEASE_STATUS = "DEMO_RELEASE_CANDIDATE_PENDING_MENTOR"
REQUIRED_CAN_PROTOCOL_COLS: frozenset[str] = frozenset(
    {"dlc", *(f"data_{i}" for i in range(8)), *(f"payload_mask_{i}" for i in range(8))}
)
HIGH_CONF_THRESHOLD = 0.90


def canonicalize_sample_id(source_file: str, source_line: int | str) -> str:
    """Return canonical '{source_file}:{int_line}' ID, preventing 'a:01' vs 'a:1' alias leaks (W06-A1 G1)."""
    if not isinstance(source_file, str) or not source_file.strip():
        raise ValueError(f"INVALID_SOURCE_FILE: expected non-empty string, got {source_file!r}")
    sf = source_file.strip()
    if isinstance(source_line, bool):
        raise TypeError(f"INVALID_SOURCE_LINE: bool is not a valid integer line: {source_line!r}")
    if isinstance(source_line, int):
        line_int = source_line
    elif isinstance(source_line, str):
        raw = source_line.strip()
        if not raw or not (raw.isdigit() or (raw.startswith("+") and raw[1:].isdigit())):
            raise ValueError(f"INVALID_SOURCE_LINE: expected non-negative integer string, got {source_line!r}")
        line_int = int(raw)
    else:
        raise TypeError(f"INVALID_SOURCE_LINE: expected int or str, got {type(source_line).__name__}")
    if line_int < 0:
        raise ValueError(f"INVALID_SOURCE_LINE: negative line index rejected: {line_int}")
    return f"{sf}:{line_int}"


def validate_canonical_disjoint_splits(
    split_records: Mapping[str, Sequence[tuple[str, int | str]]],
) -> dict[str, list[str]]:
    """Canonicalize and verify zero intra-split duplicates and zero cross-split overlaps (no <U64 truncation)."""
    canonical_by_split: dict[str, list[str]] = {}
    sets_by_split: dict[str, set[str]] = {}
    for split_name, records in split_records.items():
        ids = [canonicalize_sample_id(sf, sl) for sf, sl in records]
        id_set = set(ids)
        if len(id_set) != len(ids):
            raise ValueError(f"SPLIT_INTRA_DUPLICATE: duplicate canonical sample IDs in split '{split_name}'")
        canonical_by_split[split_name] = ids
        sets_by_split[split_name] = id_set

    names = list(sets_by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets_by_split[names[i]] & sets_by_split[names[j]]
            if overlap:
                sample = min(overlap)
                raise ValueError(
                    f"SPLIT_LEAKAGE_OVERLAP: {len(overlap)} shared canonical sample IDs between "
                    f"'{names[i]}' and '{names[j]}' (e.g. {sample!r})"
                )
    return canonical_by_split


def validate_demo_sequence_input(
    x_seq: np.ndarray,
    feature_order: Sequence[str],
) -> None:
    """Fail-closed 3D raw CAN sequence guard (N, L, F) at Demo inference entry (W05-A4-W05)."""
    if not isinstance(x_seq, np.ndarray):
        raise TypeError(f"EXPECTED_NDARRAY: got {type(x_seq).__name__}")
    if x_seq.ndim != 3:
        raise ValueError(f"EXPECTED_3D_SEQUENCE: expected shape (N, L, F), got {x_seq.shape}")
    if x_seq.shape[0] == 0 or x_seq.shape[1] == 0 or x_seq.shape[2] == 0:
        raise ValueError(f"EMPTY_SEQUENCE_DIM: rejected shape {x_seq.shape}")
    if len(feature_order) != x_seq.shape[2]:
        raise ValueError(f"FEATURE_DIM_MISMATCH: feature_order has {len(feature_order)} cols, got F={x_seq.shape[2]}")
    if len(set(feature_order)) != len(feature_order):
        raise ValueError("DUPLICATE_FEATURE_COLUMNS: feature_order contains duplicate names")
    missing = sorted(REQUIRED_CAN_PROTOCOL_COLS - set(feature_order))
    if missing:
        raise ValueError(f"MISSING_CAN_SCHEMA_COLS: {missing}")
    if not np.isfinite(x_seq).all():
        raise ValueError("NON_FINITE_INPUT: NaN or Inf detected in 3D sequence batch")

    col_idx = {name: i for i, name in enumerate(feature_order)}
    flat = x_seq.reshape(-1, x_seq.shape[2])

    if "can_id_int" in col_idx:
        cid = flat[:, col_idx["can_id_int"]]
        if not np.all(np.floor(cid) == cid):
            raise ValueError("NON_INTEGER_CAN_ID: can_id_int must contain exact integer values")
        if np.any((cid < 0) | (cid > 2047)):
            raise ValueError("OUT_OF_RANGE_CAN_ID: can_id_int must be within [0, 2047]")

    dlc = flat[:, col_idx["dlc"]]
    if not np.all(np.floor(dlc) == dlc):
        raise ValueError("NON_INTEGER_DLC: dlc must contain exact integer values")
    if np.any((dlc < 0) | (dlc > 8)):
        raise ValueError("OUT_OF_RANGE_DLC: dlc must be within [0, 8]")

    dlc_int = dlc.astype(np.int64)
    for byte_i in range(8):
        bval = flat[:, col_idx[f"data_{byte_i}"]]
        mval = flat[:, col_idx[f"payload_mask_{byte_i}"]]
        if not np.all(np.floor(bval) == bval):
            raise ValueError(f"NON_INTEGER_PAYLOAD: data_{byte_i} must be integer byte [0..255]")
        if np.any((bval < 0) | (bval > 255)):
            raise ValueError(f"OUT_OF_RANGE_PAYLOAD: data_{byte_i} must be within [0, 255]")
        if not np.all((mval == 0.0) | (mval == 1.0)):
            raise ValueError(f"INVALID_PAYLOAD_MASK: payload_mask_{byte_i} must be binary 0/1")
        expected_mask = (byte_i < dlc_int).astype(np.float64)
        if not np.all(mval == expected_mask):
            raise ValueError(f"DLC_MASK_MISMATCH: payload_mask_{byte_i} inconsistent with dlc")


def _compute_ece_and_brier(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float | int]:
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1).astype(np.float64)
    correct = (y_pred == y_true).astype(np.float64)
    n = len(y_true)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)))
    err_mask = y_pred != y_true
    hce = int(np.sum(err_mask & (conf >= HIGH_CONF_THRESHOLD)))
    return {
        "accuracy": float(np.mean(correct)),
        "ece_10": float(ece),
        "brier": brier,
        "errors": int(np.sum(err_mask)),
        "high_conf_errors": hce,
    }


def evaluate_temperature_policy_on_val(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    *,
    t_min: float = 0.15,
    t_max: float = 2.00,
    t_step: float = 0.01,
) -> dict[str, Any]:
    """Select optimal temperature strictly on Validation logits (never touching Test), comparing T=1.0 vs T_opt."""
    for name, val in (("t_min", t_min), ("t_max", t_max), ("t_step", t_step)):
        if isinstance(val, bool) or not np.isfinite(val):
            raise ValueError(f"INVALID_TEMPERATURE_GRID: {name} must be a finite number, got {val!r}")
    t_min_f = float(t_min)
    t_max_f = float(t_max)
    t_step_f = float(t_step)
    if t_min_f <= 0.0 or t_step_f <= 0.0 or t_min_f > t_max_f:
        raise ValueError(
            f"INVALID_TEMPERATURE_GRID: require 0 < t_min <= t_max and t_step > 0, "
            f"got t_min={t_min_f}, t_max={t_max_f}, t_step={t_step_f}"
        )

    logits_t = torch.from_numpy(np.asarray(val_logits, dtype=np.float64))
    y_t = torch.from_numpy(np.asarray(val_y, dtype=np.int64))
    if logits_t.ndim != 2 or logits_t.shape[0] == 0 or logits_t.shape[1] < 2 or len(y_t) != logits_t.shape[0]:
        raise ValueError(f"LOGITS_SHAPE_MISMATCH: logits={tuple(logits_t.shape)}, y={tuple(y_t.shape)}")
    if not torch.isfinite(logits_t).all():
        raise ValueError("NON_FINITE_VAL_LOGITS: cannot calibrate with NaN/Inf logits")

    raw_steps = (t_max_f - t_min_f) / t_step_f
    if not np.isfinite(raw_steps):
        raise ValueError("INVALID_TEMPERATURE_GRID: non-finite step count")
    n_steps = int(np.floor(raw_steps + 1e-9)) + 1
    grid = [round(t_min_f + i * t_step_f, 4) for i in range(n_steps)]
    if 1.0 not in grid:
        grid.append(1.0)
    if 0.4 not in grid:
        grid.append(0.4)
    grid = sorted(set(grid))

    best_t_nll = 1.0
    best_nll = float("inf")
    best_t_ece = 1.0
    best_ece = float("inf")
    records: list[dict[str, Any]] = []

    for temp in grid:
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"INVALID_TEMPERATURE_GRID: non-positive or non-finite grid temperature {temp!r}")
        scaled = logits_t / float(temp)
        if not torch.isfinite(scaled).all():
            raise ValueError(f"NON_FINITE_CALIBRATION_METRIC: overflow in scaled logits at T={temp}")
        nll = float(torch.nn.functional.cross_entropy(scaled, y_t).item())
        probs = torch.softmax(scaled, dim=1).numpy()
        if not np.isfinite(nll) or not np.isfinite(probs).all():
            raise ValueError(f"NON_FINITE_CALIBRATION_METRIC: non-finite NLL/probs at T={temp}")
        cal = _compute_ece_and_brier(val_y, probs)
        ece_val = float(cal["ece_10"])
        brier_val = float(cal["brier"])
        if not np.isfinite(ece_val) or not np.isfinite(brier_val):
            raise ValueError(f"NON_FINITE_CALIBRATION_METRIC: non-finite ECE/Brier at T={temp}")
        row = {
            "temperature": temp,
            "val_nll": nll,
            "val_ece_10": ece_val,
            "val_brier": brier_val,
            "val_high_conf_errors": int(cal["high_conf_errors"]),
        }
        records.append(row)
        if nll < best_nll:
            best_nll = nll
            best_t_nll = temp
        if ece_val < best_ece:
            best_ece = ece_val
            best_t_ece = temp

    if not np.isfinite(best_nll) or not np.isfinite(best_ece):
        raise ValueError("NON_FINITE_CALIBRATION_RESULT: no finite optimal temperature found")

    by_t = {r["temperature"]: r for r in records}
    return {
        "grid_min": t_min_f,
        "grid_max": t_max_f,
        "grid_step": t_step_f,
        "grid_points": len(grid),
        "val_nll_optimal_temperature": best_t_nll,
        "val_nll_optimal_hits_boundary": best_t_nll in {t_min_f, t_max_f},
        "val_ece_optimal_temperature": best_t_ece,
        "summary_at_t1_00": by_t[1.0],
        "summary_at_t0_40": by_t[0.4],
        "summary_at_t_nll_opt": by_t[best_t_nll],
        "summary_at_t_ece_opt": by_t[best_t_ece],
    }


def apply_temperature_to_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply positive temperature scaling to logits and return finite float32 probabilities."""
    if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"INVALID_TEMPERATURE: must be finite and > 0, got {temperature!r}")
    logits_t = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    if not torch.isfinite(logits_t).all():
        raise ValueError("NON_FINITE_LOGITS")
    scaled = logits_t / float(temperature)
    if not torch.isfinite(scaled).all():
        raise ValueError(f"TEMPERATURE_SCALING_OVERFLOW: non-finite scaled logits at T={temperature!r}")
    probs = torch.softmax(scaled, dim=1).numpy().astype(np.float32)
    if not np.isfinite(probs).all():
        raise ValueError(f"TEMPERATURE_SCALING_OVERFLOW: non-finite probabilities at T={temperature!r}")
    return probs


class DemoSequenceModelAdapter:
    """Unified verified adapter for W06 sequence_3d (1D-CNN/LSTM) & W05 frame_2d (MLP) Demo/FL serving."""

    def __init__(self, pt_path: Path, meta_path: Path) -> None:
        self.pt_path = Path(pt_path)
        self.meta_path = Path(meta_path)
        expected_meta_path = self.pt_path.with_suffix(".meta.json")
        if self.meta_path.resolve() != expected_meta_path.resolve():
            raise ValueError(
                f"META_PATH_MISMATCH: expected metadata companion {expected_meta_path.name} "
                f"for checkpoint {self.pt_path.name}, got {self.meta_path.name}"
            )
        raw_meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        input_mode = str(raw_meta.get("input_mode", ""))

        if input_mode == "sequence_3d":
            verified_model, verified_meta = verify_w06_checkpoint(
                self.pt_path,
                require_frozen=True,
                verify_sha256=True,
            )
            self.model: nn.Module = verified_model
            self.meta: dict[str, Any] = verified_meta
        elif input_mode == "frame_2d":
            verified_model, verified_meta = verify_w05_checkpoint(
                self.pt_path,
                require_frozen=True,
                verify_sha256=True,
            )
            self.model = verified_model
            self.meta = verified_meta
        else:
            raise ValueError(f"UNSUPPORTED_INPUT_MODE: {input_mode!r}")

        self.input_mode = str(self.meta.get("input_mode", ""))
        self.model_id = str(self.meta.get("model_id", ""))
        self.model_version = str(self.meta.get("model_version", ""))
        self.feature_profile = str(self.meta.get("feature_profile", ""))
        self.n_features = int(self.meta["n_features"])
        self.num_classes = int(self.meta.get("num_classes", 5))
        self.sequence_length: int | None = (
            int(self.meta["sequence_length"]) if self.meta.get("sequence_length") is not None else None
        )
        self.feature_order: tuple[str, ...] = tuple(
            self.meta.get(
                "feature_order",
                FEATURE_ORDER_23 if self.feature_profile == "b2_baseline_a_23" else FEATURE_ORDER_22,
            )
        )
        self.calibration_temperature: float = float(self.meta.get("calibration_temperature", 1.0))

        self.model.eval()
        self.state_dict_sha256: str = compute_state_dict_sha256(self.model.state_dict())
        self.checkpoint_sha256: str = hashlib.sha256(self.pt_path.read_bytes()).hexdigest()
        self.param_count: int = sum(int(p.numel()) for p in self.model.parameters())

    def _scale_features(self, x_arr: np.ndarray) -> np.ndarray:
        stats_dict = self.meta["scaler_stats"]
        policy = str(self.meta["scaler_policy"])
        orig_shape = x_arr.shape
        flat = x_arr.reshape(-1, self.n_features).astype(np.float32, copy=False)
        if policy == "train_only_log1p_clip_standard_scaler":
            iat_max = float(stats_dict.get("iat_clip_max", 1.0))
            freq_max = float(stats_dict.get("freq_clip_max", 5000.0))
            if self.feature_profile == "b2_baseline_a_23":
                clipped = apply_temporal_log1p_clip(flat, iat_clip_max=iat_max, freq_clip_max=freq_max)
            else:
                pad = np.zeros((len(flat), 1), dtype=np.float32)
                clipped = apply_temporal_log1p_clip(
                    np.concatenate([pad, flat], axis=1),
                    iat_clip_max=iat_max,
                    freq_clip_max=freq_max,
                )[:, 1:]
            seq_stats = SequenceScalerStats.from_dict(stats_dict)
            scaled_flat = apply_sequence_scaler(clipped, seq_stats)
        elif policy == "train_only_standard_scaler":
            mean = np.asarray(stats_dict["mean"], dtype=np.float64)
            std = np.asarray(stats_dict["std"], dtype=np.float64)
            scaled_flat = ((flat.astype(np.float64) - mean) / std).astype(np.float32)
        else:
            raise ValueError(f"UNSUPPORTED_SCALER_POLICY: {policy!r}")
        return scaled_flat.reshape(orig_shape)

    @torch.no_grad()
    def predict_logits(
        self,
        x_input: np.ndarray,
        *,
        already_scaled: bool = False,
        validate_raw_guard: bool = True,
        batch_size: int = 512,
    ) -> np.ndarray:
        """Run verified forward inference for sequence_3d (N,L,F) or frame_2d (N,F)."""
        if self.input_mode == "sequence_3d":
            if x_input.ndim != 3:
                raise ValueError(f"EXPECTED_3D_INPUT: got shape {x_input.shape}")
            if self.sequence_length is not None and x_input.shape[1] != self.sequence_length:
                raise ValueError(f"SEQUENCE_LENGTH_MISMATCH: expected L={self.sequence_length}, got {x_input.shape[1]}")
            if not already_scaled and validate_raw_guard:
                validate_demo_sequence_input(x_input, self.feature_order)
        else:
            if x_input.ndim != 2 or x_input.shape[1] != self.n_features:
                raise ValueError(f"EXPECTED_2D_INPUT: expected (N,{self.n_features}), got {x_input.shape}")
            if not np.isfinite(x_input).all():
                raise ValueError("NON_FINITE_INPUT")

        x_ready = x_input.astype(np.float32, copy=False) if already_scaled else self._scale_features(x_input)
        chunks: list[np.ndarray] = []
        self.model.eval()
        for start in range(0, len(x_ready), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x_ready[start : start + batch_size], dtype=np.float32))
            logits = self.model(xb).cpu().numpy()
            chunks.append(logits)
        return np.concatenate(chunks, axis=0)

    def predict_proba(
        self,
        x_input: np.ndarray,
        *,
        temperature: float | None = None,
        already_scaled: bool = False,
        validate_raw_guard: bool = True,
        batch_size: int = 512,
    ) -> np.ndarray:
        temp = self.calibration_temperature if temperature is None else float(temperature)
        logits = self.predict_logits(
            x_input,
            already_scaled=already_scaled,
            validate_raw_guard=validate_raw_guard,
            batch_size=batch_size,
        )
        return apply_temperature_to_logits(logits, temp)

    def export_fl_weights(self) -> OrderedDict[str, torch.Tensor]:
        """Export strict CPU float32 OrderedDict compatible with C3 serialization and C2 FedAvg."""
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k, v in self.model.state_dict().items():
            if v.dtype != torch.float32:
                raise ValueError(f"NON_FLOAT32_TENSOR: {k} has dtype {v.dtype}")
            out[k] = v.detach().cpu().contiguous().clone()
        return out

    def load_fl_weights(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        expected_sha256: str | None = None,
    ) -> str:
        """Validate, reorder, and atomically load FL weights (e.g. after C3 deserialize or C2 FedAvg)."""
        current_sd = self.model.state_dict()
        if not isinstance(state_dict, Mapping) or state_dict.keys() != current_sd.keys():
            raise ValueError("STATE_DICT_KEYS_MISMATCH")
        # Walk the registered order directly before any casting so dtype checks stay strict.
        validated: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k, expected_t in current_sd.items():
            v = state_dict[k]
            if not isinstance(v, torch.Tensor):
                raise TypeError(f"INVALID_TENSOR_TYPE: {k} is {type(v).__name__}")
            if v.dtype != torch.float32:
                raise ValueError(f"INVALID_TENSOR_DTYPE: {k} has dtype {v.dtype}")
            if tuple(v.shape) != tuple(expected_t.shape):
                raise ValueError(
                    f"TENSOR_SHAPE_MISMATCH: {k} expected shape {tuple(expected_t.shape)}, got {tuple(v.shape)}"
                )
            if not torch.isfinite(v).all():
                raise ValueError(f"NON_FINITE_WEIGHTS: {k} contains NaN/Inf")
            validated[k] = v.detach().cpu().contiguous().clone()
        new_sha = compute_state_dict_sha256(validated)
        if expected_sha256 is not None and new_sha != expected_sha256:
            raise ValueError(f"WEIGHTS_SHA256_MISMATCH: expected {expected_sha256}, got {new_sha}")
        candidate = deepcopy(self.model)
        candidate.load_state_dict(validated, strict=True)
        candidate.eval()
        if compute_state_dict_sha256(candidate.state_dict()) != new_sha:
            raise ValueError("WEIGHTS_SHA256_MISMATCH: model load changed weights")
        self.model, self.state_dict_sha256 = candidate, new_sha
        return new_sha

    def benchmark_cpu_latency(
        self,
        x_scaled_sample: np.ndarray,
        *,
        n_warmup: int = 2,
        n_runs: int = 10,
    ) -> dict[str, float]:
        """Measure actual CPU forward inference latency (ms/batch and ms/frame)."""
        for _ in range(n_warmup):
            _ = self.predict_logits(x_scaled_sample, already_scaled=True, validate_raw_guard=False)
        elapsed_ms: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = self.predict_logits(x_scaled_sample, already_scaled=True, validate_raw_guard=False)
            elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(elapsed_ms))
        return {
            "batch_size": float(len(x_scaled_sample)),
            "mean_batch_ms": round(mean_ms, 4),
            "std_batch_ms": round(float(np.std(elapsed_ms, ddof=1)), 4) if len(elapsed_ms) > 1 else 0.0,
            "ms_per_frame": round(mean_ms / max(len(x_scaled_sample), 1), 6),
        }


def compute_multiclass_summary(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Benign FPR, DoS/Fuzzy/Gear/RPM FNR, ECE-10, Brier, high-conf errors."""
    y_pred = np.argmax(probs, axis=1)
    n_cls = len(CLASS_ORDER_MULTICLASS)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    f1s: list[float] = []
    fnr_map: dict[str, float] = {}
    for i, cname in enumerate(CLASS_ORDER_MULTICLASS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = tp + fn
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
        fnr_map[cname] = (fn / sup) if sup > 0 else 0.0
    benign_tot = int(cm[0, :].sum())
    benign_fpr = ((benign_tot - int(cm[0, 0])) / benign_tot) if benign_tot > 0 else 0.0
    cal = _compute_ece_and_brier(y_true, probs)
    return {
        "accuracy": round(float(cal["accuracy"]), 6),
        "macro_f1": round(float(np.mean(f1s)), 6),
        "benign_fpr": round(benign_fpr, 6),
        "dos_fnr": round(fnr_map["dos"], 6),
        "fuzzy_fnr": round(fnr_map["fuzzy"], 6),
        "gear_fnr": round(fnr_map["gear"], 6),
        "rpm_fnr": round(fnr_map["rpm"], 6),
        "ece_10": round(float(cal["ece_10"]), 6),
        "brier": round(float(cal["brier"]), 6),
        "high_conf_errors": int(cal["high_conf_errors"]),
    }
