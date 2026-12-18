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
import sys
import time
from collections.abc import Sequence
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


def _load_test_split(test_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    x_18 = np.load(test_dir / "X.npy")
    y = np.load(test_dir / "y.npy").astype(np.int64)
    timestamps: list[float] = []
    source_files: list[str] = []
    source_lines: list[int] = []
    with (test_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            source_files.append(row["source_file"])
            source_lines.append(int(row["source_line"]))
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
    ref_sd = {k: v.detach().cpu().to(dtype=torch.float32).clone().contiguous() for k, v in model.state_dict().items()}
    ref_logits = _forward_batched(model, x_tensor)
    rows: list[dict[str, Any]] = []

    for scenario in STANDARD_ATTACK_SCENARIOS:
        cand_sd, sender_valid_hash = apply_weight_attack(ref_sd, scenario, seed=seed)
        w_metrics = compare_state_dicts(ref_sd, cand_sd)
        model.load_state_dict(cand_sd, strict=True)
        cand_logits = _forward_batched(model, x_tensor)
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

    # Restore clean reference weights
    model.load_state_dict(ref_sd, strict=True)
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

    x18_te, y_te, ts_te, sf_te, sl_te = _load_test_split(export_dir / "test")

    # 1. W05 MLP 23f
    w05_base = w05_root if w05_root is not None else out_root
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

    # 2. W06 1D-CNN 23f
    w06_base = w06_root if w06_root is not None else out_root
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
        "dataset_slice": "HCRL Car-Hacking 100k C1 purged temporal Test split (15,002 samples)",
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
