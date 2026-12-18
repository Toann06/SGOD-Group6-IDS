"""SGOD-P2-W04-A2: Deterministic training & smoke-test harness for MLPBaseline.

Key properties:
- Deterministic seeding (Python random, NumPy, PyTorch CPU/CUDA).
- Class-weighted CrossEntropyLoss preserving raw client sample count n_k
  (class_imbalance_policy = 'weighted_loss_preserve_raw_nk'; no SMOTE/resampling).
- Safe NPZ loading (allow_pickle=False) with strict float32/int64 & finiteness checks.
- Supports both split NPZ files (X_train/y_train, X_val/y_val, X_test/y_test)
  and single-tensor NPZ files (e.g. X_frame_18/y_binary), plus synthetic smoke datasets.
- Gracefully reports single-class validation/test splits (e.g. A2 v2.1 b2_baseline_b_22
  synthetic artifact) without fabricating macro-F1.
- Exports CPU float32 .pt checkpoint + metadata.json + smoke_run_summary.json
  with explicit is_mock_or_sample flag.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow direct CLI execution from either SGOD_P2_W04_A2/ or repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.w04_a2.mlp_baseline import (
    MLPBaseline,
    MLPConfig,
    compute_file_sha256,
    save_checkpoint,
)


@dataclass(frozen=True)
class DatasetSplit:
    """In-memory float32/int64 split arrays ready for PyTorch DataLoader."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray | None = None
    y_val: np.ndarray | None = None
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    source_name: str = "in_memory"
    split_manifest_sha256: str | None = None


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device: str = "cpu") -> torch.device:
    """Resolve requested compute device ('cpu', 'cuda', or 'auto')."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested device='cuda' but CUDA is not available.")
    return torch.device(device)


def compute_class_weights(
    y_train: np.ndarray,
    num_classes: int,
    strategy: str = "inverse_freq",
) -> torch.Tensor:
    """Compute class weights for CrossEntropyLoss while preserving raw n_k.

    For present classes c with count n_c > 0 across N_total samples and C_present
    present classes:
        w_c = N_total / (C_present * n_c)
    Absent classes receive weight 0.0 (safe no-NaN behavior).
    """
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y_train must be a non-empty 1D integer array.")
    if np.any(y_arr < 0) or np.any(y_arr >= num_classes):
        raise ValueError(
            f"y_train labels out of range [0, {num_classes - 1}]: "
            f"min={int(y_arr.min())}, max={int(y_arr.max())}"
        )

    if strategy == "uniform":
        return torch.ones(num_classes, dtype=torch.float32)
    if strategy != "inverse_freq":
        raise ValueError(f"Unsupported class weight strategy: {strategy!r}")

    counts = np.bincount(y_arr, minlength=num_classes).astype(np.float64)
    present_mask = counts > 0
    num_present = int(present_mask.sum())
    total = float(y_arr.size)

    weights = np.zeros(num_classes, dtype=np.float32)
    weights[present_mask] = (total / (num_present * counts[present_mask])).astype(np.float32)
    return torch.from_numpy(weights)


def _validate_xy(X: np.ndarray, y: np.ndarray, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    X_f32 = np.asarray(X, dtype=np.float32)
    y_i64 = np.asarray(y, dtype=np.int64)
    if X_f32.ndim != 2:
        raise ValueError(f"{split_name}: expected 2D X, got shape {X_f32.shape}")
    if y_i64.ndim != 1:
        raise ValueError(f"{split_name}: expected 1D y, got shape {y_i64.shape}")
    if X_f32.shape[0] != y_i64.shape[0]:
        raise ValueError(
            f"{split_name}: sample count mismatch X={X_f32.shape[0]} vs y={y_i64.shape[0]}"
        )
    if not np.isfinite(X_f32).all():
        raise ValueError(f"{split_name}: X contains NaN or Inf values.")
    return X_f32, y_i64


def load_npz_dataset(
    npz_path: str | Path,
    *,
    feature_key: str | None = None,
    label_key: str | None = None,
) -> DatasetSplit:
    """Safely load A2/C2 NPZ tensor artifact with allow_pickle=False."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"NPZ artifact not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if feature_key and label_key:
            X_tr, y_tr = _validate_xy(data[feature_key], data[label_key], "train")
            return DatasetSplit(X_train=X_tr, y_train=y_tr, source_name=path.name)

        if "X_train" in keys and "y_train" in keys:
            X_tr, y_tr = _validate_xy(data["X_train"], data["y_train"], "train")
            X_va = y_va = X_te = y_te = None
            if "X_val" in keys and "y_val" in keys:
                X_va, y_va = _validate_xy(data["X_val"], data["y_val"], "val")
            if "X_test" in keys and "y_test" in keys:
                X_te, y_te = _validate_xy(data["X_test"], data["y_test"], "test")
            return DatasetSplit(
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=X_te,
                y_test=y_te,
                source_name=path.name,
            )

        if "X_frame_18" in keys and "y_binary" in keys:
            X_tr, y_tr = _validate_xy(data["X_frame_18"], data["y_binary"], "train")
            return DatasetSplit(X_train=X_tr, y_train=y_tr, source_name=path.name)

        raise KeyError(
            f"Unsupported NPZ key layout in {path.name}: {sorted(keys)}. "
            "Provide explicit feature_key and label_key."
        )


def load_c1_c2_run_dir(run_dir: str | Path) -> DatasetSplit:
    """Safely load C1/C2 W3 export directory ({train,val,test}/{X.npy,y.npy,report.json})."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"C1/C2 run directory not found: {root}")

    def _load_split(split_name: str, required: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
        folder = root / split_name
        x_path = folder / "X.npy"
        y_path = folder / "y.npy"
        if not x_path.is_file() or not y_path.is_file():
            if required:
                raise FileNotFoundError(f"Missing X.npy or y.npy in required split: {folder}")
            return None, None
        report_path = folder / "report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if report.get("X_dtype") != "float32" or report.get("y_dtype") != "int64":
                raise ValueError(
                    f"{folder}: incompatible dtypes in report.json "
                    f"(X={report.get('X_dtype')}, y={report.get('y_dtype')})"
                )
        X = np.load(x_path, allow_pickle=False)
        y = np.load(y_path, allow_pickle=False)
        return _validate_xy(X, y, split_name)

    X_tr, y_tr = _load_split("train", required=True)
    assert X_tr is not None and y_tr is not None
    X_va, y_va = _load_split("val", required=False)
    X_te, y_te = _load_split("test", required=False)
    summary_file = root / "summary.json"
    manifest_sha = compute_file_sha256(summary_file) if summary_file.is_file() else None
    return DatasetSplit(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        source_name=f"c1_c2_run_dir:{root.name}",
        split_manifest_sha256=manifest_sha,
    )


def generate_synthetic_smoke_dataset(
    *,
    in_features: int = 18,
    num_classes: int = 5,
    n_train: int = 250,
    n_val: int = 50,
    n_test: int = 50,
    seed: int = 42,
) -> DatasetSplit:
    """Generate deterministic separable synthetic tensors for pre-lock smoke testing."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(loc=0.0, scale=1.5, size=(num_classes, in_features)).astype(np.float32)

    def _make_split(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        y = np.arange(n_samples, dtype=np.int64) % num_classes
        rng.shuffle(y)
        noise = rng.normal(loc=0.0, scale=0.6, size=(n_samples, in_features)).astype(np.float32)
        X = centers[y] + noise
        return X, y

    X_tr, y_tr = _make_split(n_train)
    X_va, y_va = _make_split(n_val)
    X_te, y_te = _make_split(n_test)
    return DatasetSplit(
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        source_name=f"synthetic_smoke_f{in_features}_c{num_classes}_seed{seed}",
    )


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(X, dtype=np.float32)),
        torch.from_numpy(np.asarray(y, dtype=np.int64)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def train_one_epoch(
    model: MLPBaseline,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Run one deterministic training epoch with strict 0 NaN/Inf guards."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    num_batches = 0
    t0 = time.perf_counter()

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device=device, dtype=torch.float32)
        y_batch = y_batch.to(device=device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_batch)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits encountered during training.")

        loss = criterion(logits, y_batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss encountered during training.")

        loss.backward()
        optimizer.step()

        batch_size = int(y_batch.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        num_batches += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if total_samples == 0:
        raise ValueError("Training DataLoader produced 0 samples.")

    return {
        "train_loss": total_loss / total_samples,
        "num_samples": total_samples,
        "num_batches": num_batches,
        "elapsed_ms": round(elapsed_ms, 3),
    }


@torch.no_grad()
def evaluate_model(
    model: MLPBaseline,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    num_classes: int,
    benign_class: int = 0,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Evaluate MLPBaseline and return metrics + A3-compatible prediction arrays."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    y_prob_list: list[np.ndarray] = []

    t0 = time.perf_counter()
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device=device, dtype=torch.float32)
        y_batch = y_batch.to(device=device, dtype=torch.long)

        logits = model(x_batch)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits encountered during evaluation.")
        loss = criterion(logits, y_batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss encountered during evaluation.")

        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        batch_size = int(y_batch.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        y_true_list.append(y_batch.cpu().numpy())
        y_pred_list.append(preds.cpu().numpy())
        y_prob_list.append(probs.cpu().numpy())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if total_samples == 0:
        raise ValueError("Evaluation DataLoader produced 0 samples.")

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)

    present_classes = sorted(int(c) for c in np.unique(y_true))
    missing_classes = [c for c in range(num_classes) if c not in present_classes]
    single_class_split = len(present_classes) < 2

    acc = float(accuracy_score(y_true, y_pred))
    if single_class_split:
        macro_f1: float | None = None
        weighted_f1: float | None = None
    else:
        macro_f1 = float(
            f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0)
        )
        weighted_f1 = float(
            f1_score(y_true, y_pred, labels=present_classes, average="weighted", zero_division=0)
        )

    benign_mask = y_true == benign_class
    if int(benign_mask.sum()) > 0:
        benign_fpr: float | None = float(np.mean(y_pred[benign_mask] != benign_class))
    else:
        benign_fpr = None

    metrics: dict[str, Any] = {
        "loss": total_loss / total_samples,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "benign_fpr": benign_fpr,
        "num_samples": total_samples,
        "present_classes": present_classes,
        "missing_classes": missing_classes,
        "single_class_split": single_class_split,
        "ids_inference_ms": round(elapsed_ms, 3),
        "avg_latency_ms_per_sample": round(elapsed_ms / total_samples, 6),
    }
    if return_arrays:
        metrics["y_true"] = y_true
        metrics["y_pred"] = y_pred
        metrics["y_prob"] = y_prob
    return metrics


def run_smoke_training(
    *,
    dataset: DatasetSplit,
    model_config: MLPConfig,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    predictions_out: str | Path | None = None,
    is_mock_or_sample: bool = True,
    benign_class: int = 0,
) -> dict[str, Any]:
    """Train MLPBaseline for >=1 epoch, evaluate splits, and export checkpoint + logs."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    set_seed(seed)
    torch_device = resolve_device(device)
    model = MLPBaseline(model_config).to(torch_device)

    class_weights = compute_class_weights(
        dataset.y_train,
        num_classes=model_config.num_classes,
        strategy="inverse_freq",
    ).to(torch_device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_loader = _make_loader(
        dataset.X_train,
        dataset.y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    epoch_history: list[dict[str, Any]] = []
    for epoch_idx in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, torch_device)
        record: dict[str, Any] = {"epoch": epoch_idx, **train_metrics}
        if dataset.X_val is not None and dataset.y_val is not None:
            val_loader = _make_loader(
                dataset.X_val,
                dataset.y_val,
                batch_size=batch_size,
                shuffle=False,
                seed=seed,
            )
            record["val"] = evaluate_model(
                model,
                val_loader,
                criterion,
                torch_device,
                num_classes=model_config.num_classes,
                benign_class=benign_class,
            )
        epoch_history.append(record)

    test_metrics: dict[str, Any] | None = None
    if dataset.X_test is not None and dataset.y_test is not None:
        test_loader = _make_loader(
            dataset.X_test,
            dataset.y_test,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )
        raw_test = evaluate_model(
            model,
            test_loader,
            criterion,
            torch_device,
            num_classes=model_config.num_classes,
            benign_class=benign_class,
            return_arrays=predictions_out is not None,
        )
        if predictions_out is not None:
            pred_path = Path(predictions_out)
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                pred_path,
                y_true=raw_test.pop("y_true").astype(np.int64),
                y_pred=raw_test.pop("y_pred").astype(np.int64),
                y_prob=raw_test.pop("y_prob").astype(np.float32),
            )
        test_metrics = raw_test

    training_context: dict[str, Any] = {
        "dataset_source": dataset.source_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "device": str(torch_device),
        "class_imbalance_policy": "weighted_loss_preserve_raw_nk",
        "class_weights": [round(float(w), 6) for w in class_weights.detach().cpu().tolist()],
        "raw_n_k_train": int(dataset.y_train.shape[0]),
        "final_train_loss": epoch_history[-1]["train_loss"],
    }

    checkpoint_meta: dict[str, Any] | None = None
    if checkpoint_path is not None:
        training_origin = "REAL" if not is_mock_or_sample else (
            "MOCK" if "mock" in dataset.source_name.lower() else "SYNTHETIC"
        )
        last_val = epoch_history[-1].get("val")
        val_summary = (
            {
                "macro_f1": last_val["macro_f1"],
                "val_loss": last_val["loss"],
                "benign_fpr": last_val["benign_fpr"],
            }
            if last_val is not None
            else None
        )
        checkpoint_meta = save_checkpoint(
            model,
            checkpoint_path=checkpoint_path,
            metadata_path=metadata_path,
            training_origin=training_origin,
            round_id=0,
            epoch=epochs,
            seed=seed,
            split_manifest_sha256=dataset.split_manifest_sha256,
            val_metrics=val_summary,
            checkpoint_frozen=True,
            extra_metadata=training_context,
        )

    summary: dict[str, Any] = {
        "contract_name": "SGOD-P2-W04-A2-Smoke-Training-Summary",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "is_mock_or_sample": is_mock_or_sample,
        "dataset_source": dataset.source_name,
        "model_spec": model.get_model_spec(),
        "training_context": training_context,
        "epoch_history": epoch_history,
        "test_metrics": test_metrics,
        "checkpoint_metadata": checkpoint_meta,
    }

    if summary_path is not None:
        out_path = Path(summary_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    return summary


def _build_config_from_json(
    config_path: Path,
    *,
    profile_override: str | None = None,
    label_contract_override: str | None = None,
) -> tuple[MLPConfig, dict[str, Any]]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    profile_name = profile_override or raw["active_feature_profile"]
    label_name = label_contract_override or raw["active_label_contract"]

    profile = raw["feature_profiles"][profile_name]
    label_cfg = raw["label_contracts"][label_name]
    arch = raw["architecture"]

    model_cfg = MLPConfig(
        in_features=int(profile["n_features"]),
        num_classes=int(label_cfg["num_classes"]),
        hidden_dims=tuple(int(d) for d in arch["hidden_dims"]),
        dropout=float(arch["dropout"]),
        norm_type=str(arch["norm_type"]),
        activation=str(arch["activation"]),
        model_id=str(raw["model_id"]),
        model_version=str(raw["model_version"]),
        input_mode=str(raw.get("input_mode", "frame_2d")),
        sequence_length=raw.get("sequence_length", None),
        feature_profile=profile_name,
        schema_version=str(profile["schema_version"]),
        feature_order=tuple(str(c) for c in profile.get("feature_order", ())),
        scaler_policy=str(raw.get("scaler_policy", "PENDING_MENTOR")),
        task_mode=str(label_cfg["task_mode"]),
        class_order=tuple(str(c) for c in label_cfg["class_order"]),
    )
    return model_cfg, raw


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P2-W04-A2 MLP Baseline Smoke Trainer")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "w04_a2" / "mlp_baseline_config.json",
        help="Path to mlp_baseline_config.json",
    )
    parser.add_argument("--profile", type=str, default=None, help="Feature profile override")
    parser.add_argument("--label-contract", type=str, default=None, help="Label contract override")
    parser.add_argument("--npz", type=Path, default=None, help="Optional NPZ tensor file path")
    parser.add_argument(
        "--c1-c2-dir",
        type=Path,
        default=None,
        help="Optional C1/C2 W3 export directory ({train,val,test}/{X.npy,y.npy,report.json})",
    )
    parser.add_argument("--feature-key", type=str, default=None, help="Optional NPZ feature key")
    parser.add_argument("--label-key", type=str, default=None, help="Optional NPZ label key")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs (>=1)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, help="Device: cpu|cuda|auto")
    parser.add_argument("--checkpoint-out", type=Path, default=None, help="Output .pt checkpoint path")
    parser.add_argument("--metadata-out", type=Path, default=None, help="Output metadata.json path")
    parser.add_argument("--summary-out", type=Path, default=None, help="Output summary JSON path")
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=None,
        help="Optional output .npz path for test y_true/y_pred/y_prob (A3 Phase2Evaluator handoff)",
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Set is_mock_or_sample=false ONLY when training on verified real HCRL stream.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_cfg, raw_cfg = _build_config_from_json(
        args.config,
        profile_override=args.profile,
        label_contract_override=args.label_contract,
    )
    train_cfg = raw_cfg["training"]
    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size"])
    lr = float(args.lr if args.lr is not None else train_cfg["lr"])
    seed = int(args.seed if args.seed is not None else train_cfg["default_seed"])
    device = str(args.device if args.device is not None else train_cfg["device"])

    if args.c1_c2_dir is not None:
        dataset = load_c1_c2_run_dir(args.c1_c2_dir)
    elif args.npz is not None:
        dataset = load_npz_dataset(
            args.npz,
            feature_key=args.feature_key,
            label_key=args.label_key,
        )
    else:
        dataset = generate_synthetic_smoke_dataset(
            in_features=model_cfg.in_features,
            num_classes=model_cfg.num_classes,
            seed=seed,
        )

    summary = run_smoke_training(
        dataset=dataset,
        model_config=model_cfg,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        seed=seed,
        device=device,
        checkpoint_path=args.checkpoint_out,
        metadata_path=args.metadata_out,
        summary_path=args.summary_out,
        predictions_out=args.predictions_out,
        is_mock_or_sample=not args.real_data,
    )
    print(
        f"[OK] SGOD-P2-W04-A2 trained {model_cfg.model_id} "
        f"(profile={model_cfg.feature_profile}, in={model_cfg.in_features}, "
        f"classes={model_cfg.num_classes}, epochs={epochs}, "
        f"final_train_loss={summary['training_context']['final_train_loss']:.4f}, "
        f"is_mock_or_sample={summary['is_mock_or_sample']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
