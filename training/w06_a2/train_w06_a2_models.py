"""SGOD-P2-W06-A2: Real HCRL 3-Seed 1D-CNN & LSTM Trainer for 23f vs 22f (Controlled Tuning).

Directly addresses W05-A4 Weakness Catalog (W05-A4-W01..W06) and A1 W05 open item #9:
- Strictly causal sequence_3d windows (L=16) resetting on source_file, gap > 1.0s, AND source_line gap.
- Causal log1p(clip(.)) on temporal features before train-only StandardScaler (mitigates IAT 10x bursts).
- Controlled tuning: sqrt-dampened class weights (weight_power=0.5), label_smoothing=0.05,
  gradient clipping (reduces Benign FPR & high-confidence errors), and post-hoc Validation-only
  Temperature Scaling (sharply improves ECE-10, with documented trade-off on conf>=0.90 errors).
- Exports 4 frozen best checkpoints (.pt/.meta.json, model_version="2.0.0") and 12 .npz prediction files
  with exact 1-to-1 sample_ids alignment (15,002 test rows) for W06-A3 and W06-A4.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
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

from models.w06_a2.sequence_features import (
    CLASS_ORDER_MULTICLASS,
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    SCALER_POLICY_W06,
    apply_sequence_scaler,
    build_causal_23_and_22_with_segments,
    fit_sequence_scaler,
    materialize_causal_sequences,
)
from models.w06_a2.sequence_models import (
    CANSequenceModel,
    SequenceModelConfig,
    build_sequence_model,
    save_checkpoint,
    verify_checkpoint,
)

SEEDS_DEFAULT: tuple[int, ...] = (42, 43, 44)
MODEL_SPECS: tuple[tuple[str, str, int], ...] = (
    ("cnn1d_seq", "cnn1d", 2),
    ("lstm_seq", "lstm", 1),
)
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


def compute_class_weights(y_train: np.ndarray, num_classes: int = 5, *, power: float = 0.5) -> torch.Tensor:
    """Controlled inverse-frequency class weights: (N / (K * n_c))^power, normalized to mean 1."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    raw = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 1.0)
    powered = np.power(raw, power)
    powered = powered / max(float(powered.mean()), 1e-12)
    return torch.tensor(powered, dtype=torch.float32)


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


def load_export_split(
    split_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int], list[str]]:
    """Load X.npy (N, 18), y.npy (N,), timestamps, source_files, source_lines, and sample_ids."""
    x_18 = np.load(split_dir / "X.npy")
    y = np.load(split_dir / "y.npy").astype(np.int64)
    timestamps: list[float] = []
    source_files: list[str] = []
    source_lines: list[int] = []
    sample_ids: list[str] = []
    with (split_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            timestamps.append(float(row["timestamp"]))
            sf = row["source_file"]
            sl_str = row["source_line"]
            source_files.append(sf)
            source_lines.append(int(sl_str))
            sample_ids.append(f"{sf}:{sl_str}")
    if len(timestamps) != len(y) or len(x_18) != len(y):
        raise ValueError(f"Row count mismatch in {split_dir}: X={len(x_18)}, y={len(y)}, meta={len(timestamps)}")
    return x_18, y, np.asarray(timestamps, dtype=np.float64), source_files, source_lines, sample_ids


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


def compute_ece_10(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """10-bin Expected Calibration Error (ECE-10)."""
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y_true)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int = 5) -> float:
    """Multiclass Brier score: mean squared error between one-hot labels and probabilities."""
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((y_prob.astype(np.float64) - one_hot) ** 2, axis=1)))


@torch.no_grad()
def collect_logits(
    model: CANSequenceModel,
    dataset: TensorDataset,
    *,
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run deterministic forward pass over dataset returning (logits, y_true) CPU tensors."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logit_chunks: list[torch.Tensor] = []
    y_chunks: list[torch.Tensor] = []
    for xb, yb in loader:
        logit_chunks.append(model(xb).detach().cpu())
        y_chunks.append(yb.detach().cpu())
    return torch.cat(logit_chunks, dim=0), torch.cat(y_chunks, dim=0)


def fit_temperature_on_val(val_logits: torch.Tensor, val_y: torch.Tensor) -> float:
    """Fit post-hoc temperature T > 0 strictly on Validation logits minimizing NLL."""
    # Coarse-to-fine deterministic search (avoids LBFGS instability on CPU)
    coarse_grid = np.linspace(0.5, 4.0, 71)
    best_t = 1.0
    best_nll = float("inf")
    for t in coarse_grid:
        nll = float(F.cross_entropy(val_logits / float(t), val_y, reduction="mean").item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    fine_lo = max(0.25, best_t - 0.1)
    fine_hi = best_t + 0.1
    for t in np.linspace(fine_lo, fine_hi, 41):
        nll = float(F.cross_entropy(val_logits / float(t), val_y, reduction="mean").item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def compute_metrics_from_logits(
    logits: torch.Tensor,
    y_true_t: torch.Tensor,
    class_weights: torch.Tensor,
    class_order: Sequence[str],
    *,
    temperature: float = 1.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute full metrics, y_pred, and calibrated y_prob from logits."""
    scaled_logits = logits / float(temperature)
    cw_f64 = class_weights.to(dtype=torch.float64)
    loss_sum = float(F.cross_entropy(scaled_logits, y_true_t, weight=class_weights, reduction="sum").item())
    weight_sum = float(cw_f64[y_true_t].sum().item())

    y_prob = torch.softmax(scaled_logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)
    y_prob = np.ascontiguousarray(y_prob, dtype=np.float32)
    y_pred = y_prob.argmax(axis=1).astype(np.int64)
    y = y_true_t.cpu().numpy().astype(np.int64)
    num_classes = len(class_order)
    cm = confusion_matrix(y, y_pred, labels=list(range(num_classes)))

    normal_total = int(cm[0].sum())
    normal_fp = int(normal_total - cm[0, 0])
    benign_fpr = float(normal_fp / normal_total) if normal_total > 0 else 0.0

    per_class_recall: dict[str, float] = {}
    per_class_fnr: dict[str, float] = {}
    per_class_precision: dict[str, float] = {}
    for idx, cname in enumerate(class_order):
        sup = int(cm[idx].sum())
        pred_cnt = int(cm[:, idx].sum())
        rec = float(cm[idx, idx] / sup) if sup > 0 else 0.0
        prec = float(cm[idx, idx] / pred_cnt) if pred_cnt > 0 else 0.0
        per_class_recall[cname] = rec
        per_class_fnr[cname] = float(1.0 - rec)
        per_class_precision[cname] = prec

    max_conf = y_prob.max(axis=1)
    err_mask = y_pred != y
    high_conf_err = int(np.sum(err_mask & (max_conf >= 0.90)))
    fuzzy_idx = list(class_order).index("fuzzy") if "fuzzy" in class_order else 2
    high_conf_fuzzy_err = int(np.sum(err_mask & (y == fuzzy_idx) & (max_conf >= 0.90)))

    metrics: dict[str, Any] = {
        "n_samples": len(y),
        "loss": float(loss_sum / max(weight_sum, 1e-12)),
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
        "benign_fpr": benign_fpr,
        "ece_10": compute_ece_10(y, y_prob),
        "brier_score": compute_brier_score(y, y_prob, num_classes=num_classes),
        "total_errors": int(np.sum(err_mask)),
        "high_conf_errors_ge_090": high_conf_err,
        "high_conf_fuzzy_errors_ge_090": high_conf_fuzzy_err,
        "calibration_temperature": float(temperature),
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_fnr": per_class_fnr,
        "confusion_matrix": cm.tolist(),
    }
    return metrics, y_pred, y_prob


def selection_key(val_metrics: dict[str, Any]) -> tuple[float, float]:
    """Canonical selection criterion: max val_macro_f1 (8-dp tol), tie-break min val_loss."""
    return (round(float(val_metrics["macro_f1"]), 8), -round(float(val_metrics["loss"]), 8))


@dataclass
class SequenceRunOutcome:
    model_id: str
    feature_profile: str
    seed: int
    best_epoch: int
    temperature: float
    val_history: list[dict[str, float | int]]
    val_metrics: dict[str, Any]
    best_state_dict: dict[str, torch.Tensor]
    test_metrics: dict[str, Any] | None = None
    test_y_pred: np.ndarray | None = None
    test_y_prob: np.ndarray | None = None


def train_and_select_val(
    config: SequenceModelConfig,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    y_train: np.ndarray,
    *,
    seed: int,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    label_smoothing: float = 0.05,
    class_weight_power: float = 0.5,
) -> tuple[SequenceRunOutcome, torch.Tensor]:
    """Train one deterministic sequence model and select best checkpoint + temperature strictly on Val."""
    set_deterministic_seed(seed)
    model = build_sequence_model(config)
    class_weights = compute_class_weights(y_train, num_classes=config.num_classes, power=class_weight_power)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    best_key: tuple[float, float] | None = None
    best_epoch = 1
    best_sd: dict[str, torch.Tensor] = {}
    best_val_logits: torch.Tensor | None = None
    best_val_y: torch.Tensor | None = None
    val_history: list[dict[str, float | int]] = []

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        val_logits, val_y = collect_logits(model, val_ds, batch_size=512)
        val_m, _, _ = compute_metrics_from_logits(
            val_logits,
            val_y,
            class_weights,
            config.class_order,
            temperature=1.0,
        )
        val_history.append(
            {
                "epoch": ep,
                "val_macro_f1": float(val_m["macro_f1"]),
                "val_loss": float(val_m["loss"]),
                "val_accuracy": float(val_m["accuracy"]),
                "val_benign_fpr": float(val_m["benign_fpr"]),
            }
        )
        cur_key = selection_key(val_m)
        if best_key is None or cur_key > best_key:
            best_key = cur_key
            best_epoch = ep
            best_sd = {k: v.clone() for k, v in model.export_canonical_state_dict().items()}
            best_val_logits = val_logits
            best_val_y = val_y

    assert best_val_logits is not None and best_val_y is not None
    # Fit temperature scaling strictly on Validation logits of the frozen best-epoch weights
    temperature = fit_temperature_on_val(best_val_logits, best_val_y)
    calibrated_val_m, _, _ = compute_metrics_from_logits(
        best_val_logits,
        best_val_y,
        class_weights,
        config.class_order,
        temperature=temperature,
    )

    outcome = SequenceRunOutcome(
        model_id=config.model_id,
        feature_profile=config.feature_profile,
        seed=seed,
        best_epoch=best_epoch,
        temperature=temperature,
        val_history=val_history,
        val_metrics=calibrated_val_m,
        best_state_dict=best_sd,
    )
    return outcome, class_weights


def summarize_outcomes(outcomes: Sequence[SequenceRunOutcome]) -> dict[str, Any]:
    """Compute mean +/- std (both ddof=1 and ddof=0) across 3 seeds and pick best seed by Val."""
    best = max(outcomes, key=lambda o: selection_key(o.val_metrics))

    def _agg(vals_list: list[float]) -> dict[str, float]:
        arr = np.asarray(vals_list, dtype=np.float64)
        std_1 = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return {"mean": float(arr.mean()), "std_ddof1": std_1, "std_ddof0": float(arr.std(ddof=0))}

    def _metric_vals(key: str) -> list[float]:
        return [float(o.test_metrics[key]) for o in outcomes if o.test_metrics is not None]

    return {
        "model_id": best.model_id,
        "feature_profile": best.feature_profile,
        "seeds": [o.seed for o in outcomes],
        "best_seed": best.seed,
        "best_epoch": best.best_epoch,
        "best_temperature": best.temperature,
        "best_val_macro_f1": float(best.val_metrics["macro_f1"]),
        "best_val_loss": float(best.val_metrics["loss"]),
        "test_accuracy": _agg(_metric_vals("accuracy")),
        "test_macro_f1": _agg(_metric_vals("macro_f1")),
        "test_weighted_f1": _agg(_metric_vals("weighted_f1")),
        "test_benign_fpr": _agg(_metric_vals("benign_fpr")),
        "test_ece_10": _agg(_metric_vals("ece_10")),
        "test_brier_score": _agg(_metric_vals("brier_score")),
        "test_high_conf_errors_ge_090": _agg(_metric_vals("high_conf_errors_ge_090")),
        "test_fuzzy_precision": _agg(
            [float(o.test_metrics["per_class_precision"]["fuzzy"]) for o in outcomes if o.test_metrics is not None]
        ),
        "test_fuzzy_recall": _agg(
            [float(o.test_metrics["per_class_recall"]["fuzzy"]) for o in outcomes if o.test_metrics is not None]
        ),
        "test_fuzzy_fnr": _agg(
            [float(o.test_metrics["per_class_fnr"]["fuzzy"]) for o in outcomes if o.test_metrics is not None]
        ),
        "test_dos_fnr": _agg(
            [float(o.test_metrics["per_class_fnr"]["dos"]) for o in outcomes if o.test_metrics is not None]
        ),
        "per_seed_runs": [
            {
                "seed": o.seed,
                "best_epoch": o.best_epoch,
                "calibration_temperature": o.temperature,
                "val_history": o.val_history,
                "val_macro_f1": float(o.val_metrics["macro_f1"]),
                "val_loss": float(o.val_metrics["loss"]),
                "test_accuracy": float(o.test_metrics["accuracy"]),
                "test_macro_f1": float(o.test_metrics["macro_f1"]),
                "test_weighted_f1": float(o.test_metrics["weighted_f1"]),
                "test_benign_fpr": float(o.test_metrics["benign_fpr"]),
                "test_ece_10": float(o.test_metrics["ece_10"]),
                "test_brier_score": float(o.test_metrics["brier_score"]),
                "test_total_errors": int(o.test_metrics["total_errors"]),
                "test_high_conf_errors_ge_090": int(o.test_metrics["high_conf_errors_ge_090"]),
                "test_high_conf_fuzzy_errors_ge_090": int(o.test_metrics["high_conf_fuzzy_errors_ge_090"]),
                "test_per_class_precision": o.test_metrics["per_class_precision"],
                "test_per_class_recall": o.test_metrics["per_class_recall"],
                "test_per_class_fnr": o.test_metrics["per_class_fnr"],
                "test_confusion_matrix": o.test_metrics["confusion_matrix"],
            }
            for o in outcomes
            if o.test_metrics is not None
        ],
    }


def run_w06_pipeline(
    export_dir: Path,
    out_root: Path,
    *,
    seeds: Sequence[int] = SEEDS_DEFAULT,
    sequence_length: int = 16,
    hidden_dim: int = 64,
    epochs: int = 6,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    label_smoothing: float = 0.05,
    class_weight_power: float = 0.5,
    training_origin: str = "REAL",
) -> dict[str, Any]:
    """Execute full SGOD-P2-W06-A2 (1D-CNN & LSTM) x (23f & 22f) x 3 seeds real HCRL training."""
    t0 = time.perf_counter()
    manifest_sha = compute_split_manifest_sha256(export_dir, require_all=(training_origin == "REAL"))

    x18_tr, y_tr, ts_tr, sf_tr, sl_tr, ids_tr = load_export_split(export_dir / "train")
    x18_va, y_va, ts_va, sf_va, sl_va, ids_va = load_export_split(export_dir / "val")
    x18_te, y_te, ts_te, sf_te, sl_te, ids_te = load_export_split(export_dir / "test")
    validate_disjoint_splits(ids_tr, ids_va, ids_te)

    x23_tr_raw, x22_tr_raw, seg_tr = build_causal_23_and_22_with_segments(x18_tr, ts_tr, sf_tr, sl_tr)
    x23_va_raw, x22_va_raw, seg_va = build_causal_23_and_22_with_segments(x18_va, ts_va, sf_va, sl_va)
    x23_te_raw, x22_te_raw, seg_te = build_causal_23_and_22_with_segments(x18_te, ts_te, sf_te, sl_te)

    scaler_23 = fit_sequence_scaler(x23_tr_raw, "b2_baseline_a_23")
    scaler_22 = fit_sequence_scaler(x22_tr_raw, "b2_baseline_b_22")

    def _make_seq_ds(x_raw: np.ndarray, y_arr: np.ndarray, seg: np.ndarray, sc: Any) -> TensorDataset:
        x_seq = materialize_causal_sequences(apply_sequence_scaler(x_raw, sc), seg, sequence_length)
        return TensorDataset(torch.from_numpy(x_seq), torch.from_numpy(y_arr))

    profile_datasets = {
        "b2_baseline_a_23": (
            FEATURE_ORDER_23,
            scaler_23,
            _make_seq_ds(x23_tr_raw, y_tr, seg_tr, scaler_23),
            _make_seq_ds(x23_va_raw, y_va, seg_va, scaler_23),
            _make_seq_ds(x23_te_raw, y_te, seg_te, scaler_23),
            "23f",
        ),
        "b2_baseline_b_22": (
            FEATURE_ORDER_22,
            scaler_22,
            _make_seq_ds(x22_tr_raw, y_tr, seg_tr, scaler_22),
            _make_seq_ds(x22_va_raw, y_va, seg_va, scaler_22),
            _make_seq_ds(x22_te_raw, y_te, seg_te, scaler_22),
            "22f",
        ),
    }

    ckpt_dir = out_root / "checkpoints" / "w06_a2"
    res_dir = out_root / "results" / "w06_a2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    sample_ids_arr = np.asarray(ids_te, dtype="<U64")
    experiments: dict[str, Any] = {}
    checkpoints_info: dict[str, Any] = {}

    for model_id, short_tag, num_layers in MODEL_SPECS:
        for profile_name, (f_order, scaler_stats, ds_tr, ds_va, ds_te, feat_tag) in profile_datasets.items():
            exp_key = f"{short_tag}_{feat_tag}"
            cfg = SequenceModelConfig(
                in_features=len(f_order),
                num_classes=len(CLASS_ORDER_MULTICLASS),
                sequence_length=sequence_length,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                kernel_size=3,
                dropout=0.2,
                activation="gelu",
                model_id=model_id,
                model_version="2.0.0",
                input_mode="sequence_3d",
                feature_profile=profile_name,
                feature_order=f_order,
                scaler_policy=SCALER_POLICY_W06,
                task_mode="multiclass",
                class_order=CLASS_ORDER_MULTICLASS,
            )

            # Phase 1: Train 3 seeds strictly on Train + Val (Test untouched!)
            val_outcomes: list[SequenceRunOutcome] = []
            class_weights: torch.Tensor | None = None
            for s in seeds:
                out, cw = train_and_select_val(
                    cfg,
                    ds_tr,
                    ds_va,
                    y_tr,
                    seed=s,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    label_smoothing=label_smoothing,
                    class_weight_power=class_weight_power,
                )
                class_weights = cw
                val_outcomes.append(out)
            assert class_weights is not None

            # Phase 2: Freeze & verify best checkpoint BEFORE touching Test!
            best_out = max(val_outcomes, key=lambda o: selection_key(o.val_metrics))
            best_model = build_sequence_model(cfg)
            best_model.load_state_dict(best_out.best_state_dict, strict=True)
            pt_path = ckpt_dir / f"{short_tag}_{profile_name}_best.pt"
            _, _, meta = save_checkpoint(
                best_model,
                pt_path,
                training_origin=training_origin,
                seed=best_out.seed,
                checkpoint_frozen=True,
                val_metrics=best_out.val_metrics,
                split_manifest_sha256=manifest_sha,
                scaler_stats=scaler_stats.to_dict(),
                calibration_temperature=best_out.temperature,
                extra_meta={
                    "task": "SGOD-P2-W06-A2",
                    "best_epoch": best_out.best_epoch,
                    "selection_rule": "max_val_macro_f1_tiebreak_min_val_loss",
                    "seeds_evaluated": list(seeds),
                    "label_smoothing": label_smoothing,
                    "class_weight_power": class_weight_power,
                    "segment_reset_rules": ["source_file", "timestamp_gap_gt_1s", "source_line_gap_gt_1"],
                },
            )
            frozen_best_model, _ = verify_checkpoint(pt_path, require_frozen=True, verify_sha256=True)

            # Phase 3: Evaluate Test split on frozen models
            for out in val_outcomes:
                if out.seed == best_out.seed:
                    eval_model = frozen_best_model
                else:
                    eval_model = build_sequence_model(cfg)
                    eval_model.load_state_dict(out.best_state_dict, strict=True)
                test_logits, test_y_t = collect_logits(eval_model, ds_te, batch_size=512)
                test_m, test_pred, test_prob = compute_metrics_from_logits(
                    test_logits,
                    test_y_t,
                    class_weights,
                    cfg.class_order,
                    temperature=out.temperature,
                )
                out.test_metrics = test_m
                out.test_y_pred = test_pred
                out.test_y_prob = test_prob

                npz_path = res_dir / f"predictions_{short_tag}_{feat_tag}_seed{out.seed}.npz"
                np.savez_compressed(
                    npz_path,
                    sample_ids=sample_ids_arr,
                    y_true=y_te,
                    y_pred=test_pred,
                    y_prob=test_prob,
                )
                print(
                    f"[{exp_key:9s} | seed={out.seed}] ep={out.best_epoch} T={out.temperature:.2f} | "
                    f"val_f1={out.val_metrics['macro_f1']:.4f} | "
                    f"test_acc={test_m['accuracy']:.4f} test_f1={test_m['macro_f1']:.4f} "
                    f"fpr={test_m['benign_fpr']:.4f} hc_err={test_m['high_conf_errors_ge_090']:3d} "
                    f"fuz_rec={test_m['per_class_recall']['fuzzy']:.4f} dos_fnr={test_m['per_class_fnr']['dos']:.4f}",
                    flush=True,
                )

            experiments[exp_key] = summarize_outcomes(val_outcomes)
            checkpoints_info[exp_key] = {
                "checkpoint_file": f"checkpoints/w06_a2/{pt_path.name}",
                "model_id": model_id,
                "model_version": "2.0.0",
                "feature_profile": profile_name,
                "best_seed": best_out.seed,
                "calibration_temperature": best_out.temperature,
                "param_count": sum(p.numel() for p in frozen_best_model.parameters()),
                "model_signature": meta["model_signature"],
                "checkpoint_sha256": meta["checkpoint_sha256"],
                "state_dict_sha256": meta["state_dict_sha256"],
            }

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "task": "SGOD-P2-W06-A2",
        "owner": "A2 (Truong Trong Tan)",
        "training_origin": training_origin,
        "dataset_slice": "HCRL Car-Hacking 100k continuous slice (C1 purged_temporal_split)",
        "split_counts": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
        "segment_counts": {
            "train": int(seg_tr[-1] + 1),
            "val": int(seg_va[-1] + 1),
            "test": int(seg_te[-1] + 1),
        },
        "split_manifest_sha256": manifest_sha,
        "elapsed_seconds": elapsed_sec,
        "hyperparameters": {
            "sequence_length": sequence_length,
            "hidden_dim": hidden_dim,
            "dropout": 0.2,
            "activation": "gelu",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "label_smoothing": label_smoothing,
            "class_weight_power": class_weight_power,
            "calibration": "val_only_temperature_scaling",
            "scaler_policy": SCALER_POLICY_W06,
            "seeds": list(seeds),
        },
        "checkpoints": checkpoints_info,
        "experiments": experiments,
    }

    (res_dir / "w06_a2_3seeds_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    csv_path = res_dir / "w06_a2_model_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "experiment",
                "model_id",
                "feature_profile",
                "n_features",
                "best_seed",
                "best_temperature",
                "test_accuracy_mean",
                "test_accuracy_std_ddof1",
                "test_macro_f1_mean",
                "test_macro_f1_std_ddof1",
                "test_benign_fpr_mean",
                "test_benign_fpr_std_ddof1",
                "test_ece_10_mean",
                "test_high_conf_errors_mean",
                "test_fuzzy_precision_mean",
                "test_fuzzy_recall_mean",
                "test_fuzzy_fnr_mean",
                "test_dos_fnr_mean",
            ]
        )
        for exp_key, exp in experiments.items():
            nf = 23 if exp_key.endswith("23f") else 22
            writer.writerow(
                [
                    exp_key,
                    exp["model_id"],
                    exp["feature_profile"],
                    nf,
                    exp["best_seed"],
                    f"{exp['best_temperature']:.4f}",
                    f"{exp['test_accuracy']['mean']:.6f}",
                    f"{exp['test_accuracy']['std_ddof1']:.6f}",
                    f"{exp['test_macro_f1']['mean']:.6f}",
                    f"{exp['test_macro_f1']['std_ddof1']:.6f}",
                    f"{exp['test_benign_fpr']['mean']:.6f}",
                    f"{exp['test_benign_fpr']['std_ddof1']:.6f}",
                    f"{exp['test_ece_10']['mean']:.6f}",
                    f"{exp['test_high_conf_errors_ge_090']['mean']:.2f}",
                    f"{exp['test_fuzzy_precision']['mean']:.6f}",
                    f"{exp['test_fuzzy_recall']['mean']:.6f}",
                    f"{exp['test_fuzzy_fnr']['mean']:.6f}",
                    f"{exp['test_dos_fnr']['mean']:.6f}",
                ]
            )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P2-W06-A2 3-seed 1D-CNN & LSTM sequence trainer.")
    parser.add_argument("export_dir", type=Path, help="Path to C1 exported HCRL split dir (train/val/test).")
    parser.add_argument("--out-root", type=Path, default=_PKG_ROOT, help="Output root for checkpoints/ and results/.")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_w06_pipeline(
        args.export_dir,
        args.out_root,
        sequence_length=args.seq_len,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
