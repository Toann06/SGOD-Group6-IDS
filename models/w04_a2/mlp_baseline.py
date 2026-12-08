"""Parameterized PyTorch MLP Baseline for SGOD FL-BC-IDS (Phase 2, Week 4, A2).

100% aligned with A1 model_interface.md (v1.0.2-draft-aligned):
- Implements SGODIDSModel contract attributes: model_id, model_version, input_mode,
  n_features, num_classes, forward(x: float32 (B, F)) -> logits float32 (B, C).
- Uses layer prefixes backbone.* and classifier.* (model_interface.md §6.2).
- Uses LayerNorm (or none) instead of BatchNorm to prevent Non-IID FedAvg drift.
- Exports deterministic CPU float32 contiguous OrderedDict state_dict + Flower
  NumPyClient get_ndarrays()/set_ndarrays() hooks.
- Saves pure state_dict checkpoints (<name>.pt) paired with <name>.meta.json
  containing model_signature (SHA-256 canonical JSON), state_dict_keys,
  state_dict_shapes, state_dict_sha256, training_origin, checkpoint_frozen, and
  val_metrics, verified via 6-step verify_checkpoint() with weights_only=True.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

MODEL_INTERFACE_VERSION = "1.0.0"
WEIGHT_SERIALIZATION_FORMAT = "sgod-torch-bin-v1"
ALLOWED_TRAINING_ORIGINS = {"MOCK", "SYNTHETIC", "REAL"}


def sha256_canonical_json(obj: Any) -> str:
    """Compute SHA-256 of canonical UTF-8 JSON (sort_keys=True, compact separators)."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MLPConfig:
    """Validated architectural & interface specification for MLPBaseline."""

    in_features: int
    num_classes: int
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.2
    norm_type: str = "layernorm"
    activation: str = "relu"
    model_id: str = "mlp_baseline"
    model_version: str = "1.0.0"
    input_mode: str = "frame_2d"
    sequence_length: int | None = None
    feature_profile: str = "hcrl_frame_18"
    schema_version: str = "1.0.0"
    feature_order: tuple[str, ...] = field(default_factory=tuple)
    scaler_policy: str = "PENDING_MENTOR"
    task_mode: str = "multiclass"
    class_order: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if isinstance(self.in_features, bool) or self.in_features <= 0:
            raise ValueError(f"in_features must be a positive int, got {self.in_features!r}")
        if isinstance(self.num_classes, bool) or self.num_classes < 2:
            raise ValueError(f"num_classes must be an int >= 2, got {self.num_classes!r}")

        dims = tuple(self.hidden_dims)
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {self.hidden_dims!r}")
        object.__setattr__(self, "hidden_dims", dims)

        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}")
        object.__setattr__(self, "dropout", float(self.dropout))

        if self.norm_type not in {"none", "layernorm"}:
            raise ValueError(f"norm_type must be 'none' or 'layernorm', got {self.norm_type!r}")
        if self.activation not in {"relu", "gelu", "silu"}:
            raise ValueError(f"activation must be 'relu', 'gelu', or 'silu', got {self.activation!r}")
        if self.input_mode != "frame_2d":
            raise ValueError(f"MLPBaseline supports input_mode='frame_2d', got {self.input_mode!r}")
        if self.task_mode not in {"binary", "multiclass"}:
            raise ValueError(f"task_mode must be 'binary' or 'multiclass', got {self.task_mode!r}")

        if self.feature_order:
            f_order = tuple(self.feature_order)
            if len(f_order) != self.in_features:
                raise ValueError(
                    f"len(feature_order)={len(f_order)} does not match in_features={self.in_features}"
                )
            object.__setattr__(self, "feature_order", f_order)
        else:
            default_f = tuple(f"feature_{idx}" for idx in range(self.in_features))
            object.__setattr__(self, "feature_order", default_f)

        if self.class_order:
            c_order = tuple(self.class_order)
            if len(c_order) != self.num_classes:
                raise ValueError(
                    f"len(class_order)={len(c_order)} does not match num_classes={self.num_classes}"
                )
            object.__setattr__(self, "class_order", c_order)
        else:
            default_c = tuple(f"class_{idx}" for idx in range(self.num_classes))
            object.__setattr__(self, "class_order", default_c)

    @property
    def n_features(self) -> int:
        return self.in_features

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["n_features"] = self.in_features
        payload["hidden_dims"] = list(self.hidden_dims)
        payload["feature_order"] = list(self.feature_order)
        payload["class_order"] = list(self.class_order)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MLPConfig:
        in_feat = int(data["n_features"] if "n_features" in data else data["in_features"])
        return cls(
            in_features=in_feat,
            num_classes=int(data["num_classes"]),
            hidden_dims=tuple(int(d) for d in data.get("hidden_dims", (128, 64))),
            dropout=float(data.get("dropout", 0.2)),
            norm_type=str(data.get("norm_type", "layernorm")),
            activation=str(data.get("activation", "relu")),
            model_id=str(data.get("model_id", "mlp_baseline")),
            model_version=str(data.get("model_version", "1.0.0")),
            input_mode=str(data.get("input_mode", "frame_2d")),
            sequence_length=data.get("sequence_length", None),
            feature_profile=str(data.get("feature_profile", "hcrl_frame_18")),
            schema_version=str(data.get("schema_version", "1.0.0")),
            feature_order=tuple(str(c) for c in data.get("feature_order", ())),
            scaler_policy=str(data.get("scaler_policy", "PENDING_MENTOR")),
            task_mode=str(data.get("task_mode", "multiclass")),
            class_order=tuple(str(c) for c in data.get("class_order", ())),
        )


def _make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name!r}")


class MLPBaseline(nn.Module):
    """Lightweight tabular MLP baseline conforming to SGODIDSModel (model_interface.md §2.2)."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config
        self.model_id: str = config.model_id
        self.model_version: str = config.model_version
        self.input_mode: str = config.input_mode
        self.n_features: int = config.in_features
        self.num_classes: int = config.num_classes

        layers: list[nn.Module] = []
        prev_dim = config.in_features
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if config.norm_type == "layernorm":
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(_make_activation(config.activation))
            if config.dropout > 0.0:
                layers.append(nn.Dropout(p=config.dropout))
            prev_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, config.num_classes)

    def _validate_input(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x):
            raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")
        if x.ndim != 2:
            raise ValueError(f"Expected 2D input tensor (batch, n_features), got shape {tuple(x.shape)}")
        if x.shape[1] != self.n_features:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.n_features}, got {x.shape[1]}"
            )
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf values.")
        return x.to(dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw float32 logits of shape (batch_size, num_classes)."""
        x_clean = self._validate_input(x)
        features = self.backbone(x_clean)
        logits = self.classifier(features)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized class probabilities aligned with config.class_order."""
        was_training = self.training
        self.eval()
        try:
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted integer class indices of shape (batch_size,)."""
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=-1)

    def compute_model_signature(self) -> str:
        """Compute canonical SHA-256 model_signature per model_interface.md §8."""
        sig_payload = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "input_mode": self.input_mode,
            "sequence_length": self.config.sequence_length,
            "schema_version": self.config.schema_version,
            "feature_profile": self.config.feature_profile,
            "feature_order": list(self.config.feature_order),
            "task_mode": self.config.task_mode,
            "num_classes": self.num_classes,
            "class_order": list(self.config.class_order),
            "param_shapes": {k: list(v.shape) for k, v in self.state_dict().items()},
        }
        return sha256_canonical_json(sig_payload)

    def get_model_spec(self) -> dict[str, Any]:
        """Return full model contract metadata for A1/A3/B3/C2/C3 consumers."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        state = self.state_dict()
        spec = self.config.to_dict()
        spec.update(
            {
                "contract_version": MODEL_INTERFACE_VERSION,
                "weight_serialization_format": WEIGHT_SERIALIZATION_FORMAT,
                "model_signature": self.compute_model_signature(),
                "input_dtype": "float32",
                "output_type": "logits",
                "num_parameters": int(total_params),
                "trainable_parameters": int(trainable_params),
                "state_dict_keys": list(state.keys()),
                "state_dict_shapes": {k: list(v.shape) for k, v in state.items()},
            }
        )
        return spec

    def export_cpu_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        """Export deterministic CPU float32 contiguous state_dict for FedAvg & hashing."""
        exported: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, tensor in self.state_dict().items():
            cpu_tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            if not torch.isfinite(cpu_tensor).all():
                raise ValueError(f"Non-finite parameter detected in state_dict key {key!r}")
            exported[key] = cpu_tensor
        return exported

    def load_cpu_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Load state_dict strictly with key, shape, dtype, and finiteness validation."""
        expected_keys = list(self.state_dict().keys())
        incoming_keys = list(state_dict.keys())
        if incoming_keys != expected_keys:
            raise ValueError(
                f"ERR_STATE_DICT_KEY_MISMATCH: expected {expected_keys}, got {incoming_keys}"
            )
        checked: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key in expected_keys:
            tensor = state_dict[key]
            if tensor.dtype != torch.float32:
                raise ValueError(f"ERR_DTYPE_NOT_FLOAT32: key {key!r} has dtype {tensor.dtype}")
            if tuple(tensor.shape) != tuple(self.state_dict()[key].shape):
                raise ValueError(
                    f"ERR_SHAPE_MISMATCH: key {key!r} expected {tuple(self.state_dict()[key].shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
            cpu_t = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if not torch.isfinite(cpu_t).all():
                raise ValueError(f"ERR_NONFINITE_WEIGHTS: non-finite values in key {key!r}")
            checked[key] = cpu_t
        self.load_state_dict(checked, strict=True)

    def get_ndarrays(self) -> list[np.ndarray]:
        """Export parameters as ordered float32 NumPy arrays for Flower (B3) FedAvg."""
        return [tensor.numpy().copy() for tensor in self.export_cpu_state_dict().values()]

    def set_ndarrays(self, arrays: Sequence[np.ndarray]) -> None:
        """Load ordered float32 NumPy arrays from Flower (B3) FedAvg."""
        keys = list(self.state_dict().keys())
        if len(arrays) != len(keys):
            raise ValueError(f"Expected {len(keys)} parameter arrays, got {len(arrays)}")
        state: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, arr in zip(keys, arrays):
            np_arr = np.asarray(arr, dtype=np.float32)
            state[key] = torch.from_numpy(np_arr.copy())
        self.load_cpu_state_dict(state)


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Compute canonical SHA-256 over sorted key names, shapes, float32, and C-order bytes."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        header = f"{key}|{tensor.ndim}|{tuple(tensor.shape)}|float32|".encode()
        digest.update(header)
        digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def default_meta_path(checkpoint_path: str | Path) -> Path:
    """Return canonical sidecar path <stem>.meta.json per model_interface.md §7.1."""
    ckpt = Path(checkpoint_path)
    return ckpt.with_name(f"{ckpt.stem}.meta.json")


def save_checkpoint(
    model: MLPBaseline,
    checkpoint_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    training_origin: str = "SYNTHETIC",
    round_id: int = 0,
    epoch: int = 1,
    seed: int = 42,
    split_manifest_sha256: str | None = None,
    val_metrics: Mapping[str, Any] | None = None,
    checkpoint_frozen: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save pure CPU float32 state_dict (.pt) and <name>.meta.json per model_interface.md §7."""
    if training_origin not in ALLOWED_TRAINING_ORIGINS:
        raise ValueError(
            f"training_origin must be one of {sorted(ALLOWED_TRAINING_ORIGINS)}, got {training_origin!r}"
        )

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(metadata_path) if metadata_path is not None else default_meta_path(ckpt_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_state = model.export_cpu_state_dict()
    state_hash = compute_state_dict_sha256(cpu_state)

    # Pure state_dict OrderedDict only (model_interface.md §7.1 — zero custom objects)
    torch.save(cpu_state, ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)

    is_mock_or_sample = training_origin != "REAL"
    metadata: dict[str, Any] = {
        "contract_version": MODEL_INTERFACE_VERSION,
        "weight_serialization_format": WEIGHT_SERIALIZATION_FORMAT,
        "model_id": model.model_id,
        "model_version": model.model_version,
        "model_signature": model.compute_model_signature(),
        "input_mode": model.input_mode,
        "sequence_length": model.config.sequence_length,
        "schema_version": model.config.schema_version,
        "feature_profile": model.config.feature_profile,
        "n_features": model.n_features,
        "feature_order": list(model.config.feature_order),
        "scaler_policy": model.config.scaler_policy,
        "task_mode": model.config.task_mode,
        "num_classes": model.num_classes,
        "class_order": list(model.config.class_order),
        "hidden_dims": list(model.config.hidden_dims),
        "norm_type": model.config.norm_type,
        "activation": model.config.activation,
        "dropout": model.config.dropout,
        "training_origin": training_origin,
        "is_mock_or_sample": is_mock_or_sample,
        "round_id": round_id,
        "epoch": epoch,
        "seed": seed,
        "split_manifest_sha256": split_manifest_sha256,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha256,
        "state_dict_keys": list(cpu_state.keys()),
        "state_dict_shapes": {k: list(v.shape) for k, v in cpu_state.items()},
        "state_dict_sha256": state_hash,
        "val_metrics": dict(val_metrics) if val_metrics is not None else None,
        "checkpoint_frozen": checkpoint_frozen,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    if extra_metadata:
        metadata["training_context"] = dict(extra_metadata)

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
    return metadata


def verify_checkpoint(
    checkpoint_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    expected_signature: str | None = None,
    require_frozen: bool = False,
    verify_sha256: bool = True,
    map_location: str = "cpu",
) -> tuple[MLPBaseline, dict[str, Any]]:
    """6-step checkpoint load & verify per model_interface.md §7.3."""
    ckpt_path = Path(checkpoint_path)
    meta_path = Path(metadata_path) if metadata_path is not None else default_meta_path(ckpt_path)

    # Step 1: Existence Check
    if not ckpt_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"CHECKPOINT_INCOMPLETE: both {ckpt_path} and {meta_path} must exist."
        )

    # Step 2: Metadata Validation
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required_keys = (
        "contract_version",
        "model_id",
        "model_version",
        "model_signature",
        "schema_version",
        "feature_profile",
        "n_features",
        "feature_order",
        "num_classes",
        "class_order",
        "state_dict_keys",
        "state_dict_shapes",
        "state_dict_sha256",
    )
    missing = [k for k in required_keys if k not in meta]
    if missing:
        raise ValueError(f"CHECKPOINT_META_INVALID: missing required keys {missing}")

    if expected_signature is not None and meta["model_signature"] != expected_signature:
        raise ValueError(
            f"ERR_SIGNATURE_MISMATCH: expected {expected_signature}, got {meta['model_signature']}"
        )

    # Step 3: Origin & Freeze Gate
    if require_frozen and not bool(meta.get("checkpoint_frozen", False)):
        raise ValueError("CHECKPOINT_NOT_FROZEN: checkpoint_frozen must be True for test evaluation.")

    # Step 4: Safe Load (weights_only=True strictly)
    state_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    if not isinstance(state_dict, Mapping):
        raise TypeError("Invalid .pt payload: expected pure state_dict mapping.")

    # Reconstruct model & Step 5: Structural & Finiteness Check
    config = MLPConfig.from_dict(meta)
    model = MLPBaseline(config)
    if list(state_dict.keys()) != list(meta["state_dict_keys"]):
        raise ValueError("ERR_STATE_DICT_KEY_MISMATCH: loaded keys differ from meta state_dict_keys.")
    for key, expected_shape in meta["state_dict_shapes"].items():
        if list(state_dict[key].shape) != list(expected_shape):
            raise ValueError(
                f"ERR_SHAPE_MISMATCH: key {key!r} expected {expected_shape}, got {list(state_dict[key].shape)}"
            )
    model.load_cpu_state_dict(state_dict)

    recomputed_sig = model.compute_model_signature()
    if recomputed_sig != meta["model_signature"]:
        raise ValueError(
            f"ERR_SIGNATURE_MISMATCH: recomputed {recomputed_sig} != meta {meta['model_signature']}"
        )

    # Step 6: Integrity Check
    if verify_sha256:
        actual_state_sha = compute_state_dict_sha256(model.export_cpu_state_dict())
        if actual_state_sha != meta["state_dict_sha256"]:
            raise ValueError(
                f"CHECKPOINT_HASH_MISMATCH: state_dict_sha256 expected {meta['state_dict_sha256']}, "
                f"got {actual_state_sha}"
            )
        if meta.get("checkpoint_sha256"):
            actual_ckpt_sha = compute_file_sha256(ckpt_path)
            if actual_ckpt_sha != meta["checkpoint_sha256"]:
                raise ValueError(
                    f"CHECKPOINT_HASH_MISMATCH: file sha256 expected {meta['checkpoint_sha256']}, "
                    f"got {actual_ckpt_sha}"
                )

    return model, meta


load_checkpoint = verify_checkpoint
