#!/usr/bin/env python3
"""SGOD-P2-W07-A2: Reproducible Demo Phase 2 Model Release Audit (Calibration, Stress Test & FL Adapter).

Evaluates frozen W06 CANConv1DNet (23f primary, 22f ablation) and W05 MLPBaseline (23f fallback)
on real HCRL 100k C1 purged temporal Val (12,011) & Test (15,002) splits and exports:
  - results/w07_a2/w07_a2_demo_release_manifest.json
  - results/w07_a2/w07_a2_calibration_sweep.csv
  - results/w07_a2/w07_a2_input_perturbation_stress.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from models.w06_a2.sequence_features import (
    SequenceScalerStats,
    apply_sequence_scaler,
    apply_temporal_log1p_clip,
    build_causal_23_and_22_with_segments,
    materialize_causal_sequences,
)

DEFAULT_SEQUENCE_LENGTH = 16
from src.w07_a2.demo_release_adapter import (
    DEMO_RELEASE_STATUS,
    DemoSequenceModelAdapter,
    apply_temperature_to_logits,
    compute_multiclass_summary,
    evaluate_temperature_policy_on_val,
    validate_canonical_disjoint_splits,
)


def _load_hcrl_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    x_raw = np.load(split_dir / "X.npy")
    if x_raw.ndim != 2 or x_raw.shape[0] == 0 or x_raw.shape[1] != 18:
        raise ValueError(f"INVALID_SPLIT_X_SHAPE: expected (N, 18) with N > 0, got {x_raw.shape} in {split_dir.name}")
    x_18 = x_raw.astype(np.float32)
    if not np.isfinite(x_18).all():
        raise ValueError(f"NON_FINITE_SPLIT_X: NaN/Inf detected in {split_dir.name}/X.npy")

    y_raw = np.load(split_dir / "y.npy")
    if y_raw.ndim != 1 or not np.issubdtype(y_raw.dtype, np.integer):
        raise ValueError(
            f"INVALID_SPLIT_Y_DTYPE: expected 1D integer labels, got shape={y_raw.shape}, dtype={y_raw.dtype}"
        )
    y = y_raw.astype(np.int64)
    if len(y) != len(x_18):
        raise ValueError(f"SPLIT_ROW_MISMATCH: X has {len(x_18)} rows, y has {len(y)} rows in {split_dir.name}")
    if np.any((y < 0) | (y > 4)):
        raise ValueError(f"INVALID_LABEL_RANGE: labels must be within [0, 4] in {split_dir.name}")

    timestamps: list[float] = []
    source_files: list[str] = []
    source_lines: list[int] = []
    with (split_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required_cols = {"timestamp", "source_file", "source_line"}
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(f"MISSING_METADATA_COLS: expected {sorted(required_cols)} in {split_dir.name}/metadata.csv")
        for row in reader:
            raw_ts = row.get("timestamp")
            raw_sf = row.get("source_file")
            raw_sl = row.get("source_line")
            if raw_ts is None or raw_sf is None or raw_sl is None or not str(raw_sf).strip():
                raise ValueError(f"INVALID_METADATA_ROW: missing value in {split_dir.name}/metadata.csv")
            ts_val = float(raw_ts)
            if not np.isfinite(ts_val):
                raise ValueError(f"NON_FINITE_TIMESTAMP: got {raw_ts!r} in {split_dir.name}/metadata.csv")
            sl_str = str(raw_sl).strip()
            if not sl_str.isdigit():
                raise ValueError(f"INVALID_SOURCE_LINE: expected non-negative integer, got {raw_sl!r}")
            timestamps.append(ts_val)
            source_files.append(str(raw_sf).strip())
            source_lines.append(int(sl_str))

    if len(timestamps) != len(x_18):
        raise ValueError(
            f"SPLIT_ROW_MISMATCH: X has {len(x_18)} rows, metadata.csv has {len(timestamps)} rows in {split_dir.name}"
        )
    return x_18, y, np.asarray(timestamps, dtype=np.float64), source_files, source_lines


def _build_scaled_sequences_from_18f(
    x_18: np.ndarray,
    timestamps: np.ndarray,
    source_files: list[str],
    source_lines: list[int],
    adapter: DemoSequenceModelAdapter,
    *,
    iat_scale_mask: np.ndarray | None = None,
    iat_multiplier: float = 1.0,
) -> np.ndarray:
    x23, x22, seg_ids = build_causal_23_and_22_with_segments(
        x_18,
        timestamps,
        source_files,
        source_lines=source_lines,
        apply_log1p=False,
    )
    x_raw = x23 if adapter.feature_profile == "b2_baseline_a_23" else x22
    if iat_scale_mask is not None and iat_multiplier != 1.0:
        x_raw = x_raw.copy()
        col_idx = {name: i for i, name in enumerate(adapter.feature_order)}
        for col_name in ("inter_arrival_time", "global_iat"):
            if col_name in col_idx:
                x_raw[iat_scale_mask, col_idx[col_name]] *= float(iat_multiplier)
    stats_dict = adapter.meta["scaler_stats"]
    iat_max = float(stats_dict.get("iat_clip_max", 1.0))
    freq_max = float(stats_dict.get("freq_clip_max", 5000.0))
    if adapter.feature_profile == "b2_baseline_a_23":
        x_clipped = apply_temporal_log1p_clip(x_raw, iat_clip_max=iat_max, freq_clip_max=freq_max)
    else:
        pad = np.zeros((len(x_raw), 1), dtype=np.float32)
        x_clipped = apply_temporal_log1p_clip(
            np.concatenate([pad, x_raw], axis=1), iat_clip_max=iat_max, freq_clip_max=freq_max
        )[:, 1:]
    x_scaled = apply_sequence_scaler(x_clipped, SequenceScalerStats.from_dict(stats_dict))
    seq_len = adapter.sequence_length or DEFAULT_SEQUENCE_LENGTH
    return materialize_causal_sequences(x_scaled, seg_ids, sequence_length=seq_len)


def _run_c3_c2_roundtrip_check(adapter: DemoSequenceModelAdapter) -> dict[str, Any]:
    """Verify real C3 serialize/deserialize + C2 FedAvg weight preservation if modules are available."""
    try:
        from src.federated.serialization import deserialize_weights, serialize_weights
        from src.fl.aggregation import fedavg
    except ImportError:
        return {"status": "SKIPPED_NO_C2_C3_ON_PATH"}

    sd = adapter.export_fl_weights()
    orig_sha = adapter.state_dict_sha256
    wire = serialize_weights(sd)
    wire_sha = hashlib.sha256(wire).hexdigest()
    dec = deserialize_weights(wire)
    sha_after_c3 = adapter.load_fl_weights(dec, expected_sha256=orig_sha)
    reord_dec = adapter.export_fl_weights()
    agg = fedavg(
        [
            SimpleNamespace(updated_state_dict=reord_dec, num_samples=20),  # type: ignore[list-item]
            SimpleNamespace(updated_state_dict=reord_dec, num_samples=60),  # type: ignore[list-item]
        ],
        reference_state=sd,
    )
    sha_after_fedavg = adapter.load_fl_weights(agg, expected_sha256=orig_sha)
    return {
        "status": "PASS",
        "wire_bytes": len(wire),
        "wire_kib": round(len(wire) / 1024.0, 2),
        "wire_payload_sha256": wire_sha,
        "canonical_state_dict_sha256": orig_sha,
        "c3_roundtrip_sha_match": sha_after_c3 == orig_sha,
        "c2_fedavg_sha_match": sha_after_fedavg == orig_sha,
    }


def _write_csv_lf(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_w07_a2_audit(
    *,
    export_dir: Path,
    w05_ckpt_dir: Path,
    w06_ckpt_dir: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load real Train/Val/Test metadata & verify canonical disjoint splits (W06-A1 G1)
    _, y_tr, _, sf_tr, sl_tr = _load_hcrl_split(export_dir / "train")
    x18_va, y_va, ts_va, sf_va, sl_va = _load_hcrl_split(export_dir / "val")
    x18_te, y_te, ts_te, sf_te, sl_te = _load_hcrl_split(export_dir / "test")

    canonical_splits = validate_canonical_disjoint_splits(
        {
            "train": list(zip(sf_tr, sl_tr)),
            "val": list(zip(sf_va, sl_va)),
            "test": list(zip(sf_te, sl_te)),
        }
    )
    max_id_len = max(len(sid) for ids in canonical_splits.values() for sid in ids)

    # 2. Load verified Demo Release Candidate adapters
    cnn23 = DemoSequenceModelAdapter(
        w06_ckpt_dir / "cnn1d_b2_baseline_a_23_best.pt",
        w06_ckpt_dir / "cnn1d_b2_baseline_a_23_best.meta.json",
    )
    cnn22 = DemoSequenceModelAdapter(
        w06_ckpt_dir / "cnn1d_b2_baseline_b_22_best.pt",
        w06_ckpt_dir / "cnn1d_b2_baseline_b_22_best.meta.json",
    )
    mlp23 = DemoSequenceModelAdapter(
        w05_ckpt_dir / "mlp_b2_baseline_a_23_best.pt",
        w05_ckpt_dir / "mlp_b2_baseline_a_23_best.meta.json",
    )

    # 3. Validation-only extended calibration sweep & transparent Test evaluation
    cal_rows: list[dict[str, Any]] = []
    cal_summaries: dict[str, Any] = {}
    seq_te_cache: dict[str, np.ndarray] = {}
    clean_pred_cache: dict[str, np.ndarray] = {}

    for label, adapter in (("cnn1d_23f", cnn23), ("cnn1d_22f", cnn22)):
        seq_va = _build_scaled_sequences_from_18f(x18_va, ts_va, sf_va, sl_va, adapter)
        seq_te = _build_scaled_sequences_from_18f(x18_te, ts_te, sf_te, sl_te, adapter)
        seq_te_cache[label] = seq_te

        val_logits = adapter.predict_logits(seq_va, already_scaled=True, validate_raw_guard=False)
        test_logits = adapter.predict_logits(seq_te, already_scaled=True, validate_raw_guard=False)
        clean_pred_cache[label] = np.argmax(test_logits, axis=1)

        val_sweep = evaluate_temperature_policy_on_val(val_logits, y_va, t_min=0.15, t_max=2.00, t_step=0.01)
        cal_summaries[label] = val_sweep

        policy_candidates = [
            ("uncalibrated_t1_00", 1.00),
            ("w06_boundary_t0_40", 0.40),
            ("val_nll_optimal", float(val_sweep["val_nll_optimal_temperature"])),
            ("val_ece_optimal", float(val_sweep["val_ece_optimal_temperature"])),
        ]
        for policy_name, temp in policy_candidates:
            val_probs = apply_temperature_to_logits(val_logits, temp)
            test_probs = apply_temperature_to_logits(test_logits, temp)
            val_m = compute_multiclass_summary(y_va, val_probs)
            test_m = compute_multiclass_summary(y_te, test_probs)
            cal_rows.append(
                {
                    "model_label": label,
                    "policy_name": policy_name,
                    "temperature": round(temp, 4),
                    "val_macro_f1": val_m["macro_f1"],
                    "val_ece_10": val_m["ece_10"],
                    "val_brier": val_m["brier"],
                    "val_high_conf_errors": val_m["high_conf_errors"],
                    "test_accuracy": test_m["accuracy"],
                    "test_macro_f1": test_m["macro_f1"],
                    "test_benign_fpr": test_m["benign_fpr"],
                    "test_ece_10": test_m["ece_10"],
                    "test_brier": test_m["brier"],
                    "test_high_conf_errors": test_m["high_conf_errors"],
                }
            )

    cal_csv = out_dir / "w07_a2_calibration_sweep.csv"
    _write_csv_lf(cal_csv, list(cal_rows[0].keys()), cal_rows)

    # 4. Real Input-Perturbation Stress Test on Test (15,002) — directly closes W05-A4-W04
    rng = np.random.default_rng(seed)
    n_test = len(y_te)
    n_perturb = round(0.05 * n_test)
    perturb_idx = rng.choice(n_test, size=n_perturb, replace=False)
    perturb_mask = np.zeros(n_test, dtype=bool)
    perturb_mask[perturb_idx] = True

    def _make_payload_jitter(delta_bound: int) -> np.ndarray:
        x_mod = x18_te.copy()
        local_rng = np.random.default_rng(seed + delta_bound)
        noise = local_rng.integers(-delta_bound, delta_bound + 1, size=(n_perturb, 8))
        active_masks = x_mod[perturb_idx, 10:18] > 0.5
        payload = x_mod[perturb_idx, 2:10]
        jittered = np.clip(payload + np.where(active_masks, noise, 0), 0.0, 255.0)
        x_mod[perturb_idx, 2:10] = jittered.astype(np.float32)
        return x_mod

    def _make_can_id_spoof() -> np.ndarray:
        x_mod = x18_te.copy()
        local_rng = np.random.default_rng(seed + 101)
        x_mod[perturb_idx, 0] = local_rng.integers(0, 2048, size=n_perturb).astype(np.float32)
        return x_mod

    stress_scenarios: list[tuple[str, np.ndarray, np.ndarray | None, float]] = [
        ("clean_baseline", x18_te, None, 1.0),
        ("iat_burst_5x_5pct", x18_te, perturb_mask, 5.0),
        ("iat_burst_10x_5pct", x18_te, perturb_mask, 10.0),
        ("payload_jitter_pm1_5pct", _make_payload_jitter(1), None, 1.0),
        ("payload_jitter_pm5_5pct", _make_payload_jitter(5), None, 1.0),
        ("can_id_spoof_11bit_5pct", _make_can_id_spoof(), None, 1.0),
    ]

    stress_rows: list[dict[str, Any]] = []
    for label, adapter in (("cnn1d_23f", cnn23), ("cnn1d_22f", cnn22)):
        clean_preds = clean_pred_cache[label]
        for scen_name, x18_mod, iat_mask, iat_mult in stress_scenarios:
            if scen_name == "clean_baseline":
                seq_mod = seq_te_cache[label]
            else:
                seq_mod = _build_scaled_sequences_from_18f(
                    x18_mod,
                    ts_te,
                    sf_te,
                    sl_te,
                    adapter,
                    iat_scale_mask=iat_mask,
                    iat_multiplier=iat_mult,
                )
            probs = adapter.predict_proba(seq_mod, already_scaled=True, validate_raw_guard=False)
            preds = np.argmax(probs, axis=1)
            m = compute_multiclass_summary(y_te, probs)
            flip_rate = float(np.mean(preds != clean_preds))
            stress_rows.append(
                {
                    "model_label": label,
                    "scenario": scen_name,
                    "perturbed_frames": 0 if scen_name == "clean_baseline" else n_perturb,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "benign_fpr": m["benign_fpr"],
                    "dos_fnr": m["dos_fnr"],
                    "fuzzy_fnr": m["fuzzy_fnr"],
                    "ece_10": m["ece_10"],
                    "high_conf_errors": m["high_conf_errors"],
                    "prediction_flip_rate": round(flip_rate, 6),
                }
            )

    stress_csv = out_dir / "w07_a2_input_perturbation_stress.csv"
    _write_csv_lf(stress_csv, list(stress_rows[0].keys()), stress_rows)

    # 5. Real CPU inference latency + C3/C2 round-trip verification (W05 MLP uses raw non-log1p features)
    x23_te_raw, _, _ = build_causal_23_and_22_with_segments(
        x18_te,
        ts_te,
        sf_te,
        sl_te,
        apply_log1p=False,
    )
    mlp_mean = np.asarray(mlp23.meta["scaler_stats"]["mean"], dtype=np.float64)
    mlp_std = np.asarray(mlp23.meta["scaler_stats"]["std"], dtype=np.float64)
    x23_te_mlp_scaled = ((x23_te_raw.astype(np.float64) - mlp_mean) / mlp_std).astype(np.float32)

    benchmarks = {
        "cnn1d_23f": {
            "role": "PRIMARY_DEMO_CANDIDATE",
            "model_id": cnn23.model_id,
            "model_version": cnn23.model_version,
            "input_mode": cnn23.input_mode,
            "sequence_length": cnn23.sequence_length,
            "feature_profile": cnn23.feature_profile,
            "param_count": cnn23.param_count,
            "raw_float32_kib": round(cnn23.param_count * 4 / 1024.0, 2),
            "checkpoint_sha256": cnn23.checkpoint_sha256,
            "state_dict_sha256": cnn23.state_dict_sha256,
            "latency_batch256": cnn23.benchmark_cpu_latency(seq_te_cache["cnn1d_23f"][:256]),
            "c3_c2_fl_check": _run_c3_c2_roundtrip_check(cnn23),
        },
        "cnn1d_22f": {
            "role": "ABLATION_DEMO_CANDIDATE",
            "model_id": cnn22.model_id,
            "model_version": cnn22.model_version,
            "input_mode": cnn22.input_mode,
            "sequence_length": cnn22.sequence_length,
            "feature_profile": cnn22.feature_profile,
            "param_count": cnn22.param_count,
            "raw_float32_kib": round(cnn22.param_count * 4 / 1024.0, 2),
            "checkpoint_sha256": cnn22.checkpoint_sha256,
            "state_dict_sha256": cnn22.state_dict_sha256,
            "latency_batch256": cnn22.benchmark_cpu_latency(seq_te_cache["cnn1d_22f"][:256]),
            "c3_c2_fl_check": _run_c3_c2_roundtrip_check(cnn22),
        },
        "mlp_23f": {
            "role": "FALLBACK_BASELINE",
            "model_id": mlp23.model_id,
            "model_version": mlp23.model_version,
            "input_mode": mlp23.input_mode,
            "sequence_length": None,
            "feature_profile": mlp23.feature_profile,
            "param_count": mlp23.param_count,
            "raw_float32_kib": round(mlp23.param_count * 4 / 1024.0, 2),
            "checkpoint_sha256": mlp23.checkpoint_sha256,
            "state_dict_sha256": mlp23.state_dict_sha256,
            "latency_batch256": mlp23.benchmark_cpu_latency(x23_te_mlp_scaled[:256]),
            "c3_c2_fl_check": _run_c3_c2_roundtrip_check(mlp23),
        },
    }

    manifest = {
        "task_id": "SGOD-P2-W07-A2",
        "owner": "A2 (Truong Trong Tan)",
        "release_status": DEMO_RELEASE_STATUS,
        "b1_demo_partition_alignment": {
            "source_pr": "PR #53 (SGOD-P2-W07-B1, w07-1.0.0-rc1, Release Candidate)",
            "recommended_fl_configs": ["iid_K5_seed42", "label_K5_a0.5_nsiid_seed42", "label_K5_a0.5_seed42"],
            "note": "W07-A2 freezes the IDS model release candidate and sequence_3d FL adapter; official 3-round FL execution belongs to B3/C2.",
        },
        "canonical_split_verification": {
            "train_samples": len(y_tr),
            "val_samples": len(y_va),
            "test_samples": len(y_te),
            "disjoint_canonical_ids_verified": True,
            "max_canonical_id_length": max_id_len,
            "exceeds_u64_limit": max_id_len > 64,
        },
        "models": benchmarks,
        "validation_calibration_sweeps": cal_summaries,
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "device": "cpu",
        },
    }
    manifest_json = out_dir / "w07_a2_demo_release_manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W07-A2 Demo Phase 2 Model Release Audit.")
    parser.add_argument("export_dir", type=Path, help="Path to real HCRL 100k C1 export dir (train/val/test).")
    parser.add_argument("--w05-ckpt-dir", type=Path, default=_PKG_ROOT / "checkpoints" / "w05_a2")
    parser.add_argument("--w06-ckpt-dir", type=Path, default=_PKG_ROOT / "checkpoints" / "w06_a2")
    parser.add_argument("--out-dir", type=Path, default=_PKG_ROOT / "results" / "w07_a2")
    args = parser.parse_args()

    manifest = run_w07_a2_audit(
        export_dir=args.export_dir,
        w05_ckpt_dir=args.w05_ckpt_dir,
        w06_ckpt_dir=args.w06_ckpt_dir,
        out_dir=args.out_dir,
    )
    print(
        json.dumps(
            {
                "release_status": manifest["release_status"],
                "cnn1d_23f_val_nll_opt_T": manifest["validation_calibration_sweeps"]["cnn1d_23f"]["val_nll_optimal_temperature"],
                "cnn1d_22f_val_nll_opt_T": manifest["validation_calibration_sweeps"]["cnn1d_22f"]["val_nll_optimal_temperature"],
                "cnn1d_23f_latency_ms_per_frame": manifest["models"]["cnn1d_23f"]["latency_batch256"]["ms_per_frame"],
                "cnn1d_23f_c3_c2": manifest["models"]["cnn1d_23f"]["c3_c2_fl_check"]["status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
