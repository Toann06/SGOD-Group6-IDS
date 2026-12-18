"""CLI for SGOD-P2-W05-A3: Run Phase2Evaluator on real W04-A2 (18f) & W05-A2 (23f vs 22f, 3 seeds)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w05_a3.can_id_ablation import compute_can_id_ablation
from src.w05_a3.confusion_matrix import export_confusion_matrix
from src.w05_a3.metrics import DEFAULT_CLASS_ORDER, aggregate_three_seeds
from src.w05_a3.phase2_evaluator import EvaluationSpec, Phase2Evaluator


def run_w05_a3_pipeline(
    w04_a2_root: Path,
    w05_a2_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run complete Metrics v1, 3-seed aggregation, Confusion Matrix, and CAN-ID ablation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = out_dir / "confusion_matrix"
    fig_dir = out_dir / "figures"

    specs: list[EvaluationSpec] = [
        EvaluationSpec(
            run_id="A2_W04_18F_S42_REAL_100K",
            model_profile="hcrl_frame_18",
            seed=42,
            npz_path=w04_a2_root / "results" / "w04_a2" / "real_hcrl_100k_test_predictions.npz",
            checkpoint_pt_path=w04_a2_root / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt",
            checkpoint_meta_path=w04_a2_root / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.meta.json",
            require_sample_ids=False,
        )
    ]

    for profile, tag, best_seed in (("b2_baseline_a_23", "23f", 42), ("b2_baseline_b_22", "22f", 44)):
        best_pt = w05_a2_root / "checkpoints" / "w05_a2" / f"mlp_{profile}_best.pt"
        best_meta = w05_a2_root / "checkpoints" / "w05_a2" / f"mlp_{profile}_best.meta.json"
        for seed in (42, 43, 44):
            specs.append(
                EvaluationSpec(
                    run_id=f"A2_W05_{tag.upper()}_S{seed}_REAL_100K",
                    model_profile=profile,
                    seed=seed,
                    npz_path=w05_a2_root / "results" / "w05_a2" / f"predictions_{tag}_seed{seed}.npz",
                    checkpoint_pt_path=best_pt if seed == best_seed else None,
                    checkpoint_meta_path=best_meta if seed == best_seed else None,
                )
            )

    evaluator = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True, zero_division=0.0)
    evaluated_runs: list[dict[str, Any]] = []
    cm_exports: dict[str, dict[str, Any]] = {}

    cm_targets = {"A2_W04_18F_S42_REAL_100K", "A2_W05_23F_S42_REAL_100K", "A2_W05_22F_S44_REAL_100K"}
    for spec in specs:
        res = evaluator.evaluate_run(spec)
        evaluated_runs.append(res)
        if spec.run_id in cm_targets:
            cm_arr = np.asarray(res["confusion_matrix"], dtype=np.int64)
            cm_exports[spec.run_id] = export_confusion_matrix(
                cm_arr,
                run_id=spec.run_id,
                class_order=DEFAULT_CLASS_ORDER,
                cm_dir=cm_dir,
                fig_dir=fig_dir,
            )

    # 1. Write metrics_v1.csv & metrics_v1.json
    csv_cols = [
        "run_id",
        "model_profile",
        "seed",
        "dataset_split",
        "task_mode",
        "origin",
        "observation_type",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "f1_micro",
        "benign_fpr",
        "fnr_dos",
        "fnr_fuzzy",
        "fnr_gear",
        "fnr_rpm",
        "attack_roc_auc",
        "attack_average_precision",
        "sample_count",
        "num_classes",
        "evaluation_status",
        "checkpoint_verified",
        "checkpoint_verification_status",
        "checkpoint_frozen",
        "comparability_mode",
        "has_sample_ids",
        "npz_sha256",
    ]
    with (out_dir / "metrics_v1.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(csv_cols)
        for r in evaluated_runs:
            w.writerow(
                [
                    f"{r[c]:.6f}" if isinstance(r.get(c), float) else ("" if r.get(c) is None else r.get(c))
                    for c in csv_cols
                ]
            )

    metrics_payload = {
        "task": "SGOD-P2-W05-A3",
        "owner": "A3 (Truc Ngan)",
        "status": "COMPLETE_ALL_7_OBSERVED_RUNS",
        "evaluator_contract": {"checkpoint_frozen": True, "require_comparable": True, "zero_division": 0.0},
        "confusion_matrix_exports": cm_exports,
        "runs": evaluated_runs,
    }
    (out_dir / "metrics_v1.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 2. Write three_seed_summary.csv & .json
    three_seed_profiles = [
        aggregate_three_seeds(evaluated_runs, profile="hcrl_frame_18", ddof=1),
        aggregate_three_seeds(evaluated_runs, profile="b2_baseline_a_23", ddof=1),
        aggregate_three_seeds(evaluated_runs, profile="b2_baseline_b_22", ddof=1),
    ]
    with (out_dir / "three_seed_summary.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["metric", "profile", "seed_42", "seed_43", "seed_44", "mean", "std_ddof1", "observation_type", "status"])
        for prof_agg in three_seed_profiles:
            for mrow in prof_agg["metrics"]:
                w.writerow(
                    [
                        mrow["metric"],
                        mrow["profile"],
                        "" if mrow["seed_42"] is None else f"{mrow['seed_42']:.6f}",
                        "" if mrow["seed_43"] is None else f"{mrow['seed_43']:.6f}",
                        "" if mrow["seed_44"] is None else f"{mrow['seed_44']:.6f}",
                        "" if mrow["mean"] is None else f"{mrow['mean']:.6f}",
                        "" if mrow["std"] is None else f"{mrow['std']:.6f}",
                        mrow["observation_type"],
                        mrow["status"],
                    ]
                )

    (out_dir / "three_seed_summary.json").write_text(
        json.dumps({"task": "SGOD-P2-W05-A3", "ddof": 1, "profiles": three_seed_profiles}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 3. Write ablation_23f_vs_22f_summary.json & ablation_23f_vs_22f.csv
    ablation = compute_can_id_ablation(evaluated_runs, ddof=1)
    (out_dir / "ablation_23f_vs_22f_summary.json").write_text(
        json.dumps(ablation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (out_dir / "ablation_23f_vs_22f.csv").open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["metric", "delta_23f_minus_22f_mean", "delta_std_ddof1"])
        for mk, stats in ablation["summary_delta_23f_minus_22f"].items():
            w.writerow(
                [
                    mk,
                    f"{stats['mean']:.6f}",
                    "" if stats["std"] is None else f"{stats['std']:.6f}",
                ]
            )

    return {"metrics": metrics_payload, "three_seed": three_seed_profiles, "ablation": ablation}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SGOD-P2-W05-A3 Metrics v1 & CAN-ID Ablation pipeline.")
    p.add_argument("--w04-a2-root", type=Path, default=_PKG_ROOT)
    p.add_argument("--w05-a2-root", type=Path, default=_PKG_ROOT)
    p.add_argument("--out-dir", type=Path, default=_PKG_ROOT / "results" / "w05_a3")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_w05_a3_pipeline(args.w04_a2_root, args.w05_a2_root, args.out_dir)
    print(f"[W05-A3 OK] {len(res['metrics']['runs'])} runs evaluated | ablation={res['ablation']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
