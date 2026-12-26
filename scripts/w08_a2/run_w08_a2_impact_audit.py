"""SGOD-P3-W08-A2: Reproducible Weight & Output Impact Audit on Real Frozen HCRL Checkpoints.

Evaluates 9 deterministic tampering/poisoning scenarios on:
1. W05 MLPBaseline 23f (checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt)
2. W06 CANConv1DNet 23f (checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt)

Uses the real HCRL 100k C1 purged temporal Test split (15,002 samples) and exports:
- results/w08_a2/w08_a2_impact_matrix.csv (18 rows)
- results/w08_a2/w08_a2_impact_summary.json (full metrics + 3-layer detection thresholds)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w08_a2.weight_impact_probe import (
    CLASS_ORDER_MULTICLASS,
    STANDARD_ATTACK_SCENARIOS,
    apply_weight_attack,
    compare_model_outputs,
    compare_state_dicts,
    evaluate_three_layer_decision,
)

REQUIRED_METADATA_COLUMNS: frozenset[str] = frozenset({"timestamp", "source_file", "source_line"})


def _load_test_split(
    test_dir: Path,
    *,
    require_all_classes: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    x_path = test_dir / "X.npy"
    y_path = test_dir / "y.npy"
    meta_path = test_dir / "metadata.csv"
    for p in (x_path, y_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"MISSING_SPLIT_FILE: required split artifact not found: {p}")

    x_18 = np.load(x_path)
    if x_18.ndim != 2 or x_18.shape[1] != 18:
        raise ValueError(f"INVALID_X_SHAPE: expected 2D array (N, 18), got {tuple(x_18.shape)}")
    if x_18.shape[0] == 0:
        raise ValueError("EMPTY_SPLIT: X.npy contains 0 samples.")
    if not np.isfinite(x_18).all():
        raise ValueError("NON_FINITE_X: X.npy contains NaN or Inf values.")

    y_raw = np.load(y_path)
    if y_raw.ndim != 1:
        raise ValueError(f"INVALID_Y_SHAPE: expected 1D label array, got {tuple(y_raw.shape)}")
    if y_raw.dtype == np.bool_ or not np.issubdtype(y_raw.dtype, np.integer):
        raise ValueError(f"INVALID_Y_DTYPE: y.npy must be integer dtype, got {y_raw.dtype}")
    if len(y_raw) != x_18.shape[0]:
        raise ValueError(f"SPLIT_ROW_MISMATCH: X.npy has {x_18.shape[0]} rows, y.npy has {len(y_raw)} rows.")
    y = y_raw.astype(np.int64, copy=False)
    num_classes = len(CLASS_ORDER_MULTICLASS)
    if int(y.min()) < 0 or int(y.max()) >= num_classes:
        raise ValueError(
            f"INVALID_Y_RANGE: labels must be within [0, {num_classes - 1}], got [{int(y.min())}, {int(y.max())}]"
        )
    if require_all_classes:
        present = set(np.unique(y).tolist())
        expected = set(range(num_classes))
        if present != expected:
            raise ValueError(
                f"MISSING_REQUIRED_CLASSES: expected classes {sorted(expected)}, got {sorted(present)}"
            )

    timestamps: list[float] = []
    source_files: list[str] = []
    source_lines: list[int] = []
    seen_canonical_ids: set[tuple[str, int]] = set()
    with meta_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or ())
        missing_cols = sorted(REQUIRED_METADATA_COLUMNS - fieldnames)
        if missing_cols:
            raise ValueError(f"MISSING_METADATA_COLUMNS: metadata.csv missing {missing_cols}")
        for idx, row in enumerate(reader, start=1):
            raw_ts = row.get("timestamp")
            raw_sf = row.get("source_file")
            raw_sl = row.get("source_line")
            if raw_ts is None or raw_sf is None or raw_sl is None:
                raise ValueError(f"INVALID_METADATA_ROW: truncated metadata.csv row at index {idx}")
            sf = raw_sf.strip()
            if not sf:
                raise ValueError(f"EMPTY_SOURCE_FILE: blank source_file at metadata.csv row {idx}")
            try:
                ts_val = float(raw_ts.strip())
            except ValueError as exc:
                raise ValueError(f"INVALID_TIMESTAMP: row {idx} has invalid timestamp {raw_ts!r}") from exc
            if not math.isfinite(ts_val):
                raise ValueError(f"INVALID_TIMESTAMP: row {idx} has non-finite timestamp {raw_ts!r}")
            try:
                sl_val = int(raw_sl.strip())
            except ValueError as exc:
                raise ValueError(f"INVALID_SOURCE_LINE: row {idx} has invalid source_line {raw_sl!r}") from exc
            if sl_val < 0:
                raise ValueError(f"INVALID_SOURCE_LINE: row {idx} has negative source_line {sl_val}")
            cid = (sf, sl_val)
            if cid in seen_canonical_ids:
                raise ValueError(f"DUPLICATE_CANONICAL_ID: duplicate ({sf!r}, {sl_val}) at row {idx}")
            seen_canonical_ids.add(cid)
            timestamps.append(ts_val)
            source_files.append(sf)
            source_lines.append(sl_val)

    if len(timestamps) != x_18.shape[0]:
        raise ValueError(
            f"SPLIT_ROW_MISMATCH: X.npy has {x_18.shape[0]} rows, metadata.csv has {len(timestamps)} rows."
        )
    return x_18, y, np.asarray(timestamps, dtype=np.float64), source_files, source_lines


@torch.no_grad()
def _forward_batched(model: torch.nn.Module, x_tensor: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=False)
    chunks: list[torch.Tensor] = []
    for (xb,) in loader:
        chunks.append(model(xb).detach().cpu())
    return torch.cat(chunks, dim=0)


def _run_model_scenarios(
    model_label: str,
    model: torch.nn.Module,
    meta: dict[str, Any],
    x_tensor: torch.Tensor,
    y_true: np.ndarray,
    *,
    temperature: float = 1.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    # Isolate all scenario mutations on a detached copy so the caller's model is never corrupted.
    work_model = deepcopy(model)
    ref_sd = {k: v.detach().cpu().to(dtype=torch.float32).clone().contiguous() for k, v in work_model.state_dict().items()}
    ref_logits = _forward_batched(work_model, x_tensor)
    rows: list[dict[str, Any]] = []

    for scenario in STANDARD_ATTACK_SCENARIOS:
        cand_sd, sender_valid_hash = apply_weight_attack(ref_sd, scenario, seed=seed)
        w_metrics = compare_state_dicts(ref_sd, cand_sd)
        scenario_model = deepcopy(work_model)
        scenario_model.load_state_dict(cand_sd, strict=True)
        cand_logits = _forward_batched(scenario_model, x_tensor)
        o_metrics = compare_model_outputs(
            ref_logits,
            cand_logits,
            y_true,
            class_order=CLASS_ORDER_MULTICLASS,
            temperature=temperature,
        )
        decision = evaluate_three_layer_decision(
            w_metrics,
            o_metrics,
            sender_recomputed_valid_hash=sender_valid_hash,
        )
        rows.append(
            {
                "model_label": model_label,
                "model_id": meta["model_id"],
                "model_version": meta["model_version"],
                "feature_profile": meta["feature_profile"],
                "scenario": scenario,
                "attack_class": "clean"
                if scenario == "clean_identity"
                else ("transit_tampering" if not sender_valid_hash else "compromised_client_poisoning"),
                "sender_recomputed_valid_hash": sender_valid_hash,
                "weight_metrics": w_metrics.to_dict(),
                "output_metrics": o_metrics.to_dict(),
                "decision": decision.to_dict(),
            }
        )
        print(
            f"[{model_label:10s} | {scenario:28s}] "
            f"relL2={w_metrics.relative_l2:6.3f} cos={w_metrics.cosine_similarity:6.3f} "
            f"flip={o_metrics.prediction_flip_rate:6.4f} dF1={o_metrics.delta_macro_f1:+7.4f} "
            f"JS={o_metrics.mean_js_divergence:6.4f} -> {decision.recommended_action}",
            flush=True,
        )

    return rows


def run_impact_audit(
    export_dir: Path,
    out_root: Path,
    *,
    w05_root: Path | None = None,
    w06_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 18-scenario real-checkpoint impact audit and export JSON/CSV."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"INVALID_SEED: seed must be int, got {seed!r}")

    t0 = time.perf_counter()
    for extra in (w05_root, w06_root):
        if extra is not None and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    from models.w05_a2.feature_profiles import (
        ScalerStats,
        apply_scaler,
        build_causal_23_and_22_features,
    )
    from models.w05_a2.mlp_model import verify_checkpoint as verify_w05_checkpoint
    from models.w06_a2.sequence_features import (
        SequenceScalerStats,
        apply_sequence_scaler,
        build_causal_23_and_22_with_segments,
        materialize_causal_sequences,
    )
    from models.w06_a2.sequence_models import verify_checkpoint as verify_w06_checkpoint

    x18_te, y_te, ts_te, sf_te, sl_te = _load_test_split(export_dir / "test", require_all_classes=True)
    n_test_samples = len(y_te)

    # 1. W05 MLP 23f (default checkpoint root stays decoupled from --out-root)
    w05_base = w05_root if w05_root is not None else _PKG_ROOT
    w05_pt = w05_base / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    mlp_model, mlp_meta = verify_w05_checkpoint(w05_pt, require_frozen=True, verify_sha256=True)
    x23_w05_raw, _ = build_causal_23_and_22_features(x18_te, ts_te, sf_te)
    mlp_scaler = ScalerStats.from_dict(mlp_meta["scaler_stats"])
    x23_w05_scaled = apply_scaler(x23_w05_raw, mlp_scaler)
    mlp_rows = _run_model_scenarios(
        "mlp_23f",
        mlp_model,
        mlp_meta,
        torch.from_numpy(x23_w05_scaled),
        y_te,
        temperature=1.0,
        seed=seed,
    )

    # 2. W06 1D-CNN 23f (default checkpoint root stays decoupled from --out-root)
    w06_base = w06_root if w06_root is not None else _PKG_ROOT
    w06_pt = w06_base / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    cnn_model, cnn_meta = verify_w06_checkpoint(w06_pt, require_frozen=True, verify_sha256=True)
    x23_w06_raw, _, seg_te = build_causal_23_and_22_with_segments(x18_te, ts_te, sf_te, sl_te)
    cnn_scaler = SequenceScalerStats.from_dict(cnn_meta["scaler_stats"])
    x23_w06_scaled = apply_sequence_scaler(x23_w06_raw, cnn_scaler)
    x_seq_w06 = materialize_causal_sequences(x23_w06_scaled, seg_te, sequence_length=int(cnn_meta["sequence_length"]))
    cnn_rows = _run_model_scenarios(
        "cnn1d_23f",
        cnn_model,
        cnn_meta,
        torch.from_numpy(x_seq_w06),
        y_te,
        temperature=float(cnn_meta.get("calibration_temperature", 1.0)),
        seed=seed,
    )

    all_rows = mlp_rows + cnn_rows
    res_dir = out_root / "results" / "w08_a2"
    res_dir.mkdir(parents=True, exist_ok=True)

    csv_path = res_dir / "w08_a2_impact_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "model_label",
                "model_version",
                "scenario",
                "attack_class",
                "hash_match",
                "changed_param_ratio",
                "relative_l2",
                "linf_distance",
                "cosine_similarity",
                "max_layer_rel_l2",
                "prediction_flip_rate",
                "mean_logit_l2",
                "mean_prob_l1",
                "mean_js_divergence",
                "cand_macro_f1",
                "delta_macro_f1",
                "delta_benign_fpr",
                "delta_dos_fnr",
                "delta_fuzzy_fnr",
                "layer1_hash_rejected",
                "layer2_weight_flagged",
                "layer3_output_flagged",
                "recommended_action",
            ]
        )
        for r in all_rows:
            wm = r["weight_metrics"]
            om = r["output_metrics"]
            dc = r["decision"]
            writer.writerow(
                [
                    r["model_label"],
                    r["model_version"],
                    r["scenario"],
                    r["attack_class"],
                    wm["hash_match"],
                    f"{wm['changed_param_ratio']:.6f}",
                    f"{wm['relative_l2']:.6f}",
                    f"{wm['linf_distance']:.6f}",
                    f"{wm['cosine_similarity']:.6f}",
                    f"{wm['max_layer_rel_l2']:.6f}",
                    f"{om['prediction_flip_rate']:.6f}",
                    f"{om['mean_logit_l2']:.6f}",
                    f"{om['mean_prob_l1']:.6f}",
                    f"{om['mean_js_divergence']:.6f}",
                    f"{om['cand_macro_f1']:.6f}",
                    f"{om['delta_macro_f1']:.6f}",
                    f"{om['delta_benign_fpr']:.6f}",
                    f"{om['delta_per_class_fnr']['dos']:.6f}",
                    f"{om['delta_per_class_fnr']['fuzzy']:.6f}",
                    dc["layer1_hash_rejected"],
                    dc["layer2_weight_flagged"],
                    dc["layer3_output_flagged"],
                    dc["recommended_action"],
                ]
            )

    summary: dict[str, Any] = {
        "task": "SGOD-P3-W08-A2",
        "owner": "A2 (Truong Trong Tan)",
        "dataset_slice": f"HCRL Car-Hacking 100k C1 purged temporal Test split ({n_test_samples:,} samples)",
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "models_audited": [
            {
                "label": "mlp_23f",
                "checkpoint_file": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
                "model_id": mlp_meta["model_id"],
                "model_version": mlp_meta["model_version"],
                "model_signature": mlp_meta["model_signature"],
                "state_dict_sha256": mlp_meta["state_dict_sha256"],
            },
            {
                "label": "cnn1d_23f",
                "checkpoint_file": "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
                "model_id": cnn_meta["model_id"],
                "model_version": cnn_meta["model_version"],
                "model_signature": cnn_meta["model_signature"],
                "state_dict_sha256": cnn_meta["state_dict_sha256"],
                "calibration_temperature": float(cnn_meta.get("calibration_temperature", 1.0)),
            },
        ],
        "recommended_thresholds": {
            "layer1_hash": "Exact SHA-256 match (sgod-torch-bin-v1) — 0 tolerance for transit tampering",
            "layer2_max_relative_l2": 0.25,
            "layer2_min_cosine_similarity": 0.85,
            "layer2_max_layer_rel_l2": 0.50,
            "layer3_max_flip_rate": 0.02,
            "layer3_max_macro_f1_drop": 0.02,
            "layer3_max_js_divergence": 0.02,
        },
        "evaluations": all_rows,
    }
    (res_dir / "w08_a2_impact_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P3-W08-A2 weight & output impact audit runner.")
    parser.add_argument("export_dir", type=Path, help="Path to C1 exported HCRL split dir (containing test/).")
    parser.add_argument("--out-root", type=Path, default=_PKG_ROOT)
    parser.add_argument("--w05-root", type=Path, default=None)
    parser.add_argument("--w06-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_impact_audit(
        args.export_dir,
        args.out_root,
        w05_root=args.w05_root,
        w06_root=args.w06_root,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
