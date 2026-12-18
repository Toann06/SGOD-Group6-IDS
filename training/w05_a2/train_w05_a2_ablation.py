"""SGOD-P2-W05-A2: Real HCRL 3-Seed MLPBaseline Trainer for Baseline-A (23f) vs Baseline-B (22f).

Hardened against all P0/P1/P2 audit gates:
- Requires full split manifest files before assigning training_origin="REAL".
- Enforces strict zero-overlap across Train, Val, and Test by canonical (source_file, source_line).
- Builds B2-aligned strictly causal temporal features (resets on source_file change & gap > 1.0s).
- Fits StandardScaler strictly on train split only; embeds validated scaler_stats in .meta.json.
- Computes exact batch-size-invariant weighted cross-entropy loss on validation/test splits.
- Freezes and verifies the best validation checkpoint (checkpoint_frozen=True, weights_only=True)
  BEFORE evaluating the test split.
- Exports sample_ids in all 6 .npz prediction files (for A3 require_comparable=True) and full
  per-epoch val_history in w05_a2_3seeds_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from models.w05_a2.feature_profiles import (
    CLASS_ORDER_MULTICLASS,
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    apply_scaler,
    build_causal_23_and_22_features,
    fit_train_scaler,
)
from models.w05_a2.mlp_model import (
    MLPBaseline,
    MLPConfig,
    save_checkpoint,
    verify_checkpoint,
)

SEEDS_DEFAULT: tuple[int, ...] = (42, 43, 44)
REQUIRED_MANIFEST_FILES: tuple[str, ...] = (
    "summary.json",
    "train/report.json",
    "val/report.json",
    "test/report.json",
)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(y_train: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    """Inverse-frequency balanced class weights preserving raw n_k (no oversampling)."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def compute_split_manifest_sha256(export_dir: Path, *, require_all: bool = True) -> str:
    """Hash required split manifest/report files; fail closed if any are missing."""
    missing = [rel for rel in REQUIRED_MANIFEST_FILES if not (export_dir / rel).is_file()]
    if require_all and missing:
        raise FileNotFoundError(
            f"SPLIT_MANIFEST_INCOMPLETE: missing required provenance files {missing} in {export_dir}"
        )
    hasher = hashlib.sha256()
    hashed_any = False
    for rel in REQUIRED_MANIFEST_FILES:
        p = export_dir / rel
        if p.is_file():
            raw = p.read_bytes()
            if not raw:
                raise ValueError(f"Empty provenance file: {rel}")
            hasher.update(rel.encode("utf-8"))
            hasher.update(raw)
            hashed_any = True
    if not hashed_any:
        raise FileNotFoundError(f"No manifest files found in {export_dir}")
    return hasher.hexdigest()


def load_export_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load X.npy (N, 18), y.npy (N,), timestamps (N,), source_files, and canonical sample_ids."""
    x_18 = np.load(split_dir / "X.npy")
    y = np.load(split_dir / "y.npy").astype(np.int64)
    timestamps: list[float] = []
    source_files: list[str] = []
    sample_ids: list[str] = []
    with (split_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            sf = row["source_file"]
            sl = row["source_line"]
            source_files.append(sf)
            sample_ids.append(f"{sf}:{sl}")
    if len(timestamps) != len(y) or len(x_18) != len(y):
        raise ValueError(f"Row count mismatch in {split_dir}: X={len(x_18)}, y={len(y)}, meta={len(timestamps)}")
    return x_18, y, np.asarray(timestamps, dtype=np.float64), source_files, sample_ids


def validate_disjoint_splits(
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
) -> None:
    """Enforce zero duplicates within each split and zero overlap across Train/Val/Test."""
    s_tr = set(train_ids)
    s_va = set(val_ids)
    s_te = set(test_ids)
    if len(s_tr) != len(train_ids):
        raise ValueError(f"SPLIT_DUPLICATE_RECORDS: train contains {len(train_ids) - len(s_tr)} duplicate IDs.")
    if len(s_va) != len(val_ids):
        raise ValueError(f"SPLIT_DUPLICATE_RECORDS: val contains {len(val_ids) - len(s_va)} duplicate IDs.")
    if len(s_te) != len(test_ids):
        raise ValueError(f"SPLIT_DUPLICATE_RECORDS: test contains {len(test_ids) - len(s_te)} duplicate IDs.")
    if s_tr & s_va:
        raise ValueError(f"DATA_LEAKAGE: train and val overlap on {len(s_tr & s_va)} records.")
    if s_tr & s_te:
        raise ValueError(f"DATA_LEAKAGE: train and test overlap on {len(s_tr & s_te)} records.")
    if s_va & s_te:
        raise ValueError(f"DATA_LEAKAGE: val and test overlap on {len(s_va & s_te)} records.")


@torch.no_grad()
def evaluate_model(
    model: MLPBaseline,
    x: np.ndarray,
    y: np.ndarray,
    class_weights: torch.Tensor,
    *,
    batch_size: int = 1024,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate model returning batch-size-invariant weighted loss, metrics, y_pred, and y_prob."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=False,
    )
    total_weighted_loss = 0.0
    total_weight_sum = 0.0
    total_n = 0
    prob_chunks: list[np.ndarray] = []
    cw_f64 = class_weights.to(dtype=torch.float64)
    for xb, yb in loader:
        logits = model(xb)
        loss_sum = F.cross_entropy(logits, yb, weight=class_weights, reduction="sum")
        total_weighted_loss += float(loss_sum.item())
        total_weight_sum += float(cw_f64[yb].sum().item())
        total_n += xb.shape[0]
        prob_chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())

    y_prob = np.ascontiguousarray(np.concatenate(prob_chunks, axis=0), dtype=np.float32)
    y_pred = y_prob.argmax(axis=1).astype(np.int64)
    cm = confusion_matrix(y, y_pred, labels=list(range(model.num_classes)))

    normal_total = int(cm[0].sum())
    normal_fp = int(normal_total - cm[0, 0])
    benign_fpr = float(normal_fp / normal_total) if normal_total > 0 else 0.0

    per_class_recall: dict[str, float] = {}
    per_class_fnr: dict[str, float] = {}
    for idx, cname in enumerate(model.config.class_order):
        sup = int(cm[idx].sum())
        rec = float(cm[idx, idx] / sup) if sup > 0 else 0.0
        per_class_recall[cname] = rec
        per_class_fnr[cname] = float(1.0 - rec)

    metrics: dict[str, Any] = {
        "n_samples": total_n,
        "loss": float(total_weighted_loss / max(total_weight_sum, 1e-12)),
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
        "benign_fpr": benign_fpr,
        "per_class_recall": per_class_recall,
        "per_class_fnr": per_class_fnr,
        "confusion_matrix": cm.tolist(),
    }
    return metrics, y_pred, y_prob


def selection_key(val_metrics: dict[str, Any]) -> tuple[float, float]:
    """Canonical selection criterion: max val_macro_f1 (8-dp tol), tie-break min val_loss."""
    return (round(float(val_metrics["macro_f1"]), 8), -round(float(val_metrics["loss"]), 8))


@dataclass
class RunOutcome:
    feature_profile: str
    seed: int
    best_epoch: int
    val_history: list[dict[str, float | int]]
    val_metrics: dict[str, Any]
    best_state_dict: dict[str, torch.Tensor]
    test_metrics: dict[str, Any] | None = None
    test_y_pred: np.ndarray | None = None
    test_y_prob: np.ndarray | None = None


def train_and_select_val(
    config: MLPConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> tuple[RunOutcome, torch.Tensor]:
    """Train one deterministic MLPBaseline run and select best checkpoint strictly on validation."""
    set_deterministic_seed(seed)
    model = MLPBaseline(config)
    class_weights = compute_class_weights(y_train, num_classes=config.num_classes)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    best_key: tuple[float, float] | None = None
    best_epoch = 1
    best_val_metrics: dict[str, Any] = {}
    best_sd: dict[str, torch.Tensor] = {}
    val_history: list[dict[str, float | int]] = []

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_m, _, _ = evaluate_model(model, x_val, y_val, class_weights)
        val_history.append(
            {
                "epoch": ep,
                "val_macro_f1": float(val_m["macro_f1"]),
                "val_loss": float(val_m["loss"]),
                "val_accuracy": float(val_m["accuracy"]),
            }
        )
        cur_key = selection_key(val_m)
        if best_key is None or cur_key > best_key:
            best_key = cur_key
            best_epoch = ep
            best_val_metrics = val_m
            best_sd = {k: v.clone() for k, v in model.export_canonical_state_dict().items()}

    outcome = RunOutcome(
        feature_profile=config.feature_profile,
        seed=seed,
        best_epoch=best_epoch,
        val_history=val_history,
        val_metrics=best_val_metrics,
        best_state_dict=best_sd,
    )
    return outcome, class_weights


def train_single_run(
    config: MLPConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> RunOutcome:
    """Convenience single-seed train -> freeze best val state -> evaluate test."""
    outcome, class_weights = train_and_select_val(
        config,
        x_train,
        y_train,
        x_val,
        y_val,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )
    model = MLPBaseline(config)
    model.load_state_dict(outcome.best_state_dict, strict=True)
    test_m, test_pred, test_prob = evaluate_model(model, x_test, y_test, class_weights)
    outcome.test_metrics = test_m
    outcome.test_y_pred = test_pred
    outcome.test_y_prob = test_prob
    return outcome


def summarize_profile(outcomes: Sequence[RunOutcome]) -> dict[str, Any]:
    """Compute mean +/- std across 3 seeds and pick best seed by val selection_key."""
    best = max(outcomes, key=lambda o: selection_key(o.val_metrics))

    def _agg(metric: str) -> dict[str, float]:
        vals = np.asarray(
            [float(o.test_metrics[metric]) for o in outcomes if o.test_metrics is not None],
            dtype=np.float64,
        )
        return {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}

    fuzzy_recalls = np.asarray(
        [float(o.test_metrics["per_class_recall"]["fuzzy"]) for o in outcomes if o.test_metrics is not None],
        dtype=np.float64,
    )
    return {
        "feature_profile": best.feature_profile,
        "seeds": [o.seed for o in outcomes],
        "best_seed": best.seed,
        "best_epoch": best.best_epoch,
        "best_val_macro_f1": float(best.val_metrics["macro_f1"]),
        "best_val_loss": float(best.val_metrics["loss"]),
        "test_accuracy": _agg("accuracy"),
        "test_macro_f1": _agg("macro_f1"),
        "test_weighted_f1": _agg("weighted_f1"),
        "test_benign_fpr": _agg("benign_fpr"),
        "test_fuzzy_recall": {"mean": float(fuzzy_recalls.mean()), "std": float(fuzzy_recalls.std(ddof=0))},
        "per_seed_runs": [
            {
                "seed": o.seed,
                "best_epoch": o.best_epoch,
                "val_history": o.val_history,
                "val_macro_f1": float(o.val_metrics["macro_f1"]),
                "val_loss": float(o.val_metrics["loss"]),
                "test_accuracy": float(o.test_metrics["accuracy"]),
                "test_macro_f1": float(o.test_metrics["macro_f1"]),
                "test_weighted_f1": float(o.test_metrics["weighted_f1"]),
                "test_benign_fpr": float(o.test_metrics["benign_fpr"]),
                "test_fuzzy_recall": float(o.test_metrics["per_class_recall"]["fuzzy"]),
                "test_per_class_recall": o.test_metrics["per_class_recall"],
                "test_per_class_fnr": o.test_metrics["per_class_fnr"],
                "test_confusion_matrix": o.test_metrics["confusion_matrix"],
            }
            for o in outcomes
            if o.test_metrics is not None
        ],
    }


def run_ablation_pipeline(
    export_dir: Path,
    out_root: Path,
    *,
    seeds: Sequence[int] = SEEDS_DEFAULT,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
    training_origin: str = "REAL",
) -> dict[str, Any]:
    """Execute full P2-W5-A2 3-seed x 2-profile (23f vs 22f) real HCRL training & export."""
    manifest_sha = compute_split_manifest_sha256(export_dir, require_all=(training_origin == "REAL"))

    x18_tr, y_tr, ts_tr, sf_tr, ids_tr = load_export_split(export_dir / "train")
    x18_va, y_va, ts_va, sf_va, ids_va = load_export_split(export_dir / "val")
    x18_te, y_te, ts_te, sf_te, ids_te = load_export_split(export_dir / "test")
    validate_disjoint_splits(ids_tr, ids_va, ids_te)

    x23_tr_raw, x22_tr_raw = build_causal_23_and_22_features(x18_tr, ts_tr, sf_tr)
    x23_va_raw, x22_va_raw = build_causal_23_and_22_features(x18_va, ts_va, sf_va)
    x23_te_raw, x22_te_raw = build_causal_23_and_22_features(x18_te, ts_te, sf_te)

    scaler_23 = fit_train_scaler(x23_tr_raw, "b2_baseline_a_23")
    scaler_22 = fit_train_scaler(x22_tr_raw, "b2_baseline_b_22")

    datasets = {
        "b2_baseline_a_23": (
            FEATURE_ORDER_23,
            scaler_23,
            apply_scaler(x23_tr_raw, scaler_23),
            apply_scaler(x23_va_raw, scaler_23),
            apply_scaler(x23_te_raw, scaler_23),
            "23f",
        ),
        "b2_baseline_b_22": (
            FEATURE_ORDER_22,
            scaler_22,
            apply_scaler(x22_tr_raw, scaler_22),
            apply_scaler(x22_va_raw, scaler_22),
            apply_scaler(x22_te_raw, scaler_22),
            "22f",
        ),
    }

    ckpt_dir = out_root / "checkpoints" / "w05_a2"
    res_dir = out_root / "results" / "w05_a2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    sample_ids_arr = np.asarray(ids_te, dtype="<U64")
    profile_summaries: dict[str, Any] = {}
    checkpoints_info: dict[str, Any] = {}

    for profile_name, (f_order, scaler_stats, x_tr, x_va, x_te, tag) in datasets.items():
        cfg = MLPConfig(
            in_features=len(f_order),
            num_classes=len(CLASS_ORDER_MULTICLASS),
            hidden_dims=(128, 64),
            dropout=0.2,
            norm_type="layernorm",
            activation="relu",
            model_id="mlp_baseline",
            model_version="1.0.0",
            feature_profile=profile_name,
            feature_order=f_order,
            scaler_policy="train_only_standard_scaler",
            task_mode="multiclass",
            class_order=CLASS_ORDER_MULTICLASS,
        )

        # Phase 1: Train all 3 seeds and select best strictly on validation (test untouched!)
        val_outcomes: list[RunOutcome] = []
        class_weights: torch.Tensor | None = None
        for s in seeds:
            out, cw = train_and_select_val(
                cfg,
                x_tr,
                y_tr,
                x_va,
                y_va,
                seed=s,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            )
            class_weights = cw
            val_outcomes.append(out)

        assert class_weights is not None

        # Phase 2: Freeze & verify best checkpoint on disk BEFORE touching test split!
        best_out = max(val_outcomes, key=lambda o: selection_key(o.val_metrics))
        best_model = MLPBaseline(cfg)
        best_model.load_state_dict(best_out.best_state_dict, strict=True)
        pt_path = ckpt_dir / f"mlp_{profile_name}_best.pt"
        _, _, meta = save_checkpoint(
            best_model,
            pt_path,
            training_origin=training_origin,
            seed=best_out.seed,
            checkpoint_frozen=True,
            val_metrics=best_out.val_metrics,
            split_manifest_sha256=manifest_sha,
            scaler_stats=scaler_stats.to_dict(),
            extra_meta={
                "task": "SGOD-P2-W05-A2",
                "best_epoch": best_out.best_epoch,
                "selection_rule": "max_val_macro_f1_tiebreak_min_val_loss",
                "seeds_evaluated": list(seeds),
            },
        )
        frozen_best_model, _ = verify_checkpoint(pt_path, require_frozen=True, verify_sha256=True)

        # Phase 3: Evaluate test split on frozen models (using verified frozen best model for best_seed)
        for out in val_outcomes:
            if out.seed == best_out.seed:
                eval_model = frozen_best_model
            else:
                eval_model = MLPBaseline(cfg)
                eval_model.load_state_dict(out.best_state_dict, strict=True)
            test_m, test_pred, test_prob = evaluate_model(eval_model, x_te, y_te, class_weights)
            out.test_metrics = test_m
            out.test_y_pred = test_pred
            out.test_y_prob = test_prob

            npz_path = res_dir / f"predictions_{tag}_seed{out.seed}.npz"
            np.savez_compressed(
                npz_path,
                sample_ids=sample_ids_arr,
                y_true=y_te,
                y_pred=test_pred,
                y_prob=test_prob,
            )
            print(
                f"[{profile_name} | seed={out.seed}] best_ep={out.best_epoch} | "
                f"val_f1={out.val_metrics['macro_f1']:.4f} val_loss={out.val_metrics['loss']:.4f} | "
                f"test_acc={test_m['accuracy']:.4f} test_f1={test_m['macro_f1']:.4f} "
                f"fpr={test_m['benign_fpr']:.4f} fuzzy_rec={test_m['per_class_recall']['fuzzy']:.4f}"
            )

        profile_summaries[profile_name] = summarize_profile(val_outcomes)
        checkpoints_info[profile_name] = {
            "checkpoint_file": f"checkpoints/w05_a2/{pt_path.name}",
            "best_seed": best_out.seed,
            "model_signature": meta["model_signature"],
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "state_dict_sha256": meta["state_dict_sha256"],
        }

    s23 = profile_summaries["b2_baseline_a_23"]
    s22 = profile_summaries["b2_baseline_b_22"]
    ablation_delta = {
        "delta_macro_f1_mean": float(s23["test_macro_f1"]["mean"] - s22["test_macro_f1"]["mean"]),
        "delta_accuracy_mean": float(s23["test_accuracy"]["mean"] - s22["test_accuracy"]["mean"]),
        "delta_benign_fpr_mean": float(s23["test_benign_fpr"]["mean"] - s22["test_benign_fpr"]["mean"]),
        "delta_fuzzy_recall_mean": float(s23["test_fuzzy_recall"]["mean"] - s22["test_fuzzy_recall"]["mean"]),
    }

    summary: dict[str, Any] = {
        "task": "SGOD-P2-W05-A2",
        "owner": "A2 (Truong Trong Tan)",
        "training_origin": training_origin,
        "dataset_slice": "HCRL Car-Hacking 100k continuous slice (C1 purged_temporal_split)",
        "split_counts": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
        "split_manifest_sha256": manifest_sha,
        "hyperparameters": {
            "hidden_dims": [128, 64],
            "dropout": 0.2,
            "norm_type": "layernorm",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "loss": "weighted_loss_preserve_raw_nk_exact_weight_sum",
            "scaler_policy": "train_only_standard_scaler",
            "seeds": list(seeds),
        },
        "checkpoints": checkpoints_info,
        "profiles": profile_summaries,
        "ablation_can_id_delta_23f_minus_22f": ablation_delta,
    }

    (res_dir / "w05_a2_3seeds_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    csv_path = res_dir / "w05_a2_ablation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "feature_profile",
                "n_features",
                "best_seed",
                "test_accuracy_mean",
                "test_accuracy_std",
                "test_macro_f1_mean",
                "test_macro_f1_std",
                "test_weighted_f1_mean",
                "test_weighted_f1_std",
                "test_benign_fpr_mean",
                "test_benign_fpr_std",
                "test_fuzzy_recall_mean",
                "test_fuzzy_recall_std",
            ]
        )
        for pname, nf in (("b2_baseline_a_23", 23), ("b2_baseline_b_22", 22)):
            ps = profile_summaries[pname]
            writer.writerow(
                [
                    pname,
                    nf,
                    ps["best_seed"],
                    f"{ps['test_accuracy']['mean']:.6f}",
                    f"{ps['test_accuracy']['std']:.6f}",
                    f"{ps['test_macro_f1']['mean']:.6f}",
                    f"{ps['test_macro_f1']['std']:.6f}",
                    f"{ps['test_weighted_f1']['mean']:.6f}",
                    f"{ps['test_weighted_f1']['std']:.6f}",
                    f"{ps['test_benign_fpr']['mean']:.6f}",
                    f"{ps['test_benign_fpr']['std']:.6f}",
                    f"{ps['test_fuzzy_recall']['mean']:.6f}",
                    f"{ps['test_fuzzy_recall']['std']:.6f}",
                ]
            )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P2-W05-A2 3-seed 23f vs 22f MLP ablation trainer.")
    parser.add_argument("export_dir", type=Path, help="Path to C1 exported HCRL split dir (train/val/test).")
    parser.add_argument("--out-root", type=Path, default=_PKG_ROOT, help="Output root for checkpoints/ and results/.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_ablation_pipeline(args.export_dir, args.out_root, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
