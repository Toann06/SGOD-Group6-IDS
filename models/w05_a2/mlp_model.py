"""Python 3.10+ compatible Parameterized MLPBaseline & 6-step Checkpoint Contract (W05-A2).

100% state_dict, model_signature, and SHA-256 compatible with:
- A1 docs/model_interface.md (v1.0.2)
- W04-A2 models/w04_a2/mlp_baseline.py
- W04-C2 src/fl/server.py (FedAvg FLServer)
- W04-C3 src/federated/serialization.py (sgod-torch-bin-v1)
- W05-B2 Python 3.10.11 environment (uses timezone.utc instead of datetime.UTC)
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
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


def compute_state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Canonical SHA-256 matching models/w04_a2/mlp_baseline.py & C2 FLServer."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        header = f"{key}|{tensor.ndim}|{tuple(tensor.shape)}|float32|".encode()
        digest.update(header)
        digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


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
    feature_profile: str = "b2_baseline_a_23"
    schema_version: str = "1.0.0"
    feature_order: tuple[str, ...] = field(default_factory=tuple)
    scaler_policy: str = "train_only_standard_scaler"
    task_mode: str = "multiclass"
    class_order: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")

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
        if self.feature_order:
            f_order = tuple(self.feature_order)
            if len(f_order) != self.in_features:
                raise ValueError(f"len(feature_order)={len(f_order)} != in_features={self.in_features}")
            object.__setattr__(self, "feature_order", f_order)
        else:
            object.__setattr__(self, "feature_order", tuple(f"feature_{i}" for i in range(self.in_features)))
        c_order = tuple(self.class_order)
        if len(c_order) != self.num_classes:
            raise ValueError(f"len(class_order)={len(c_order)} != num_classes={self.num_classes}")
        object.__setattr__(self, "class_order", c_order)

    def model_signature_payload(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "input_mode": self.input_mode,
            "n_features": self.in_features,
            "feature_profile": self.feature_profile,
            "feature_order": list(self.feature_order),
            "task_mode": self.task_mode,
            "num_classes": self.num_classes,
            "class_order": list(self.class_order),
            "hidden_dims": list(self.hidden_dims),
            "norm_type": self.norm_type,
            "activation": self.activation,
        }

    def model_signature(self) -> str:
        return sha256_canonical_json(self.model_signature_payload())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        d["feature_order"] = list(self.feature_order)
        d["class_order"] = list(self.class_order)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MLPConfig:
        return cls(
            in_features=int(data["in_features"]),
            num_classes=int(data["num_classes"]),
            hidden_dims=tuple(int(x) for x in data.get("hidden_dims", (128, 64))),
            dropout=float(data.get("dropout", 0.2)),
            norm_type=str(data.get("norm_type", "layernorm")),
            activation=str(data.get("activation", "relu")),
            model_id=str(data.get("model_id", "mlp_baseline")),
            model_version=str(data.get("model_version", "1.0.0")),
            input_mode=str(data.get("input_mode", "frame_2d")),
            sequence_length=data.get("sequence_length"),
            feature_profile=str(data.get("feature_profile", "b2_baseline_a_23")),
            schema_version=str(data.get("schema_version", "1.0.0")),
            feature_order=tuple(str(x) for x in data.get("feature_order", ())),
            scaler_policy=str(data.get("scaler_policy", "train_only_standard_scaler")),
            task_mode=str(data.get("task_mode", "multiclass")),
            class_order=tuple(str(x) for x in data.get("class_order", ("normal", "dos", "fuzzy", "gear", "rpm"))),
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
    """Parameterized 2D frame MLP using backbone.* and classifier.* prefixes."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config
        self.model_id = config.model_id
        self.model_version = config.model_version
        self.input_mode = config.input_mode
        self.n_features = config.in_features
        self.num_classes = config.num_classes

        layers: list[nn.Module] = []
        in_dim = config.in_features
        for h_dim in config.hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if config.norm_type == "layernorm":
                layers.append(nn.LayerNorm(h_dim))
            layers.append(_make_activation(config.activation))
            if config.dropout > 0.0:
                layers.append(nn.Dropout(p=config.dropout))
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(f"Expected input shape (B, {self.n_features}), got {tuple(x.shape)}")
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf.")
        return self.classifier(self.backbone(x))

    def compute_model_signature(self) -> str:
        """Compute canonical SHA-256 model_signature matching w04_a2 & model_interface.md §8."""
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

    def export_canonical_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict(
            (k, v.detach().cpu().to(dtype=torch.float32).contiguous()) for k, v in self.state_dict().items()
        )

    def get_ndarrays(self) -> list[np.ndarray]:
        return [t.numpy().copy() for t in self.export_canonical_state_dict().values()]

    def set_ndarrays(self, arrays: Sequence[np.ndarray]) -> None:
        keys = list(self.state_dict().keys())
        if len(arrays) != len(keys):
            raise ValueError(f"Expected {len(keys)} arrays, got {len(arrays)}")
        new_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k, arr in zip(keys, arrays, strict=True):
            t = torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=torch.float32)
            expected_shape = tuple(self.state_dict()[k].shape)
            if tuple(t.shape) != expected_shape:
                raise ValueError(f"Shape mismatch for {k}: expected {expected_shape}, got {tuple(t.shape)}")
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite weights in {k}")
            new_sd[k] = t
        self.load_state_dict(new_sd, strict=True)


def save_checkpoint(
    model: MLPBaseline,
    pt_path: Path,
    *,
    training_origin: str,
    seed: int,
    checkpoint_frozen: bool,
    val_metrics: Mapping[str, Any],
    split_manifest_sha256: str,
    scaler_stats: Mapping[str, Any] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Save pure state_dict .pt paired with A1-compliant .meta.json."""
    if training_origin not in ALLOWED_TRAINING_ORIGINS:
        raise ValueError(f"Invalid training_origin: {training_origin!r}")
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = pt_path.with_suffix(".meta.json")

    sd = model.export_canonical_state_dict()
    torch.save(sd, pt_path)
    ckpt_sha256 = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    sd_sha256 = compute_state_dict_sha256(sd)

    meta: dict[str, Any] = {
        "contract_version": MODEL_INTERFACE_VERSION,
        "weight_serialization_format": WEIGHT_SERIALIZATION_FORMAT,
        "schema_version": model.config.schema_version,
        "model_interface_version": MODEL_INTERFACE_VERSION,
        "model_id": model.config.model_id,
        "model_version": model.config.model_version,
        "model_signature": model.compute_model_signature(),
        "input_mode": model.config.input_mode,
        "sequence_length": model.config.sequence_length,
        "feature_profile": model.config.feature_profile,
        "n_features": model.config.in_features,
        "feature_order": list(model.config.feature_order),
        "scaler_policy": model.config.scaler_policy,
        "scaler_stats": dict(scaler_stats) if scaler_stats is not None else None,
        "task_mode": model.config.task_mode,
        "num_classes": model.config.num_classes,
        "class_order": list(model.config.class_order),
        "hidden_dims": list(model.config.hidden_dims),
        "norm_type": model.config.norm_type,
        "activation": model.config.activation,
        "dropout": model.config.dropout,
        "architecture_config": model.config.to_dict(),
        "serialization_format": WEIGHT_SERIALIZATION_FORMAT,
        "state_dict_keys": list(sd.keys()),
        "state_dict_shapes": {k: list(v.shape) for k, v in sd.items()},
        "state_dict_sha256": sd_sha256,
        "checkpoint_file": pt_path.name,
        "checkpoint_sha256": ckpt_sha256,
        "training_origin": training_origin,
        "is_mock_or_sample": training_origin != "REAL",
        "round_id": 0,
        "epoch": int(extra_meta["best_epoch"]) if extra_meta and "best_epoch" in extra_meta else 1,
        "seed": seed,
        "split_manifest_sha256": split_manifest_sha256,
        "checkpoint_frozen": checkpoint_frozen,
        "val_metrics": dict(val_metrics),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if extra_meta:
        meta["extra"] = dict(extra_meta)

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return pt_path, meta_path, meta


def reorder_state_dict_for_model(
    state_dict: Mapping[str, torch.Tensor],
    expected_keys: Sequence[str],
) -> OrderedDict[str, torch.Tensor]:
    """Restore canonical PyTorch registration key order after C3 sorted deserialization."""
    expected = list(expected_keys)
    if set(state_dict.keys()) != set(expected) or len(state_dict) != len(expected):
        raise ValueError("STATE_DICT_KEYS_MISMATCH: cannot reorder mismatched key set.")
    return OrderedDict((k, state_dict[k].detach().cpu().to(dtype=torch.float32).contiguous()) for k in expected)


def verify_checkpoint(
    pt_path: Path,
    *,
    require_frozen: bool = False,
    verify_sha256: bool = True,
) -> tuple[MLPBaseline, dict[str, Any]]:
    """6-step checkpoint verification with weights_only=True."""
    meta_path = pt_path.with_suffix(".meta.json")
    if not pt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"CHECKPOINT_INCOMPLETE: missing {pt_path} or {meta_path}")

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = MLPConfig.from_dict(meta["architecture_config"])
    model = MLPBaseline(cfg)
    if meta.get("model_signature") != model.compute_model_signature():
        raise ValueError("SIGNATURE_MISMATCH in checkpoint metadata.")
    if meta.get("n_features") != cfg.in_features or meta.get("feature_profile") != cfg.feature_profile:
        raise ValueError("METADATA_MISMATCH: top-level n_features/feature_profile contradicts architecture_config.")
    if meta.get("feature_order") != list(cfg.feature_order) or meta.get("class_order") != list(cfg.class_order):
        raise ValueError("METADATA_MISMATCH: top-level feature_order/class_order contradicts architecture_config.")
    if meta.get("scaler_policy") != cfg.scaler_policy:
        raise ValueError("METADATA_MISMATCH: top-level scaler_policy contradicts architecture_config.")
    frozen_val = meta.get("checkpoint_frozen")
    if type(frozen_val) is not bool:
        raise TypeError(f"checkpoint_frozen must be a strict bool, got {type(frozen_val).__name__}")
    if require_frozen and not frozen_val:
        raise ValueError("CHECKPOINT_NOT_FROZEN: cannot evaluate test split on unfrozen checkpoint.")
    scaler_meta = meta.get("scaler_stats")
    if cfg.scaler_policy == "train_only_standard_scaler" and scaler_meta is None:
        raise ValueError("SCALER_STATS_INVALID: scaler_stats is required for train_only_standard_scaler.")
    if scaler_meta is not None:
        if not isinstance(scaler_meta, Mapping):
            raise TypeError("scaler_stats must be a mapping or None.")
        if scaler_meta.get("policy") != cfg.scaler_policy:
            raise ValueError("SCALER_STATS_INVALID: scaler_stats.policy contradicts scaler_policy.")
        if scaler_meta.get("feature_profile") != cfg.feature_profile:
            raise ValueError("SCALER_STATS_INVALID: scaler_stats.feature_profile contradicts feature_profile.")
        s_mean = scaler_meta.get("mean")
        s_std = scaler_meta.get("std")
        if (
            not isinstance(s_mean, list)
            or not isinstance(s_std, list)
            or len(s_mean) != cfg.in_features
            or len(s_std) != cfg.in_features
            or not np.isfinite(s_mean).all()
            or not np.isfinite(s_std).all()
            or any(float(v) <= 0.0 for v in s_std)
        ):
            raise ValueError("SCALER_STATS_INVALID: mean/std must match n_features with finite positive std.")
    if verify_sha256:
        actual_file_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        if actual_file_sha != meta.get("checkpoint_sha256"):
            raise ValueError("CHECKPOINT_SHA256_MISMATCH")

    loaded_sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded_sd, Mapping):
        raise TypeError("Checkpoint payload is not a state_dict mapping.")
    if list(loaded_sd.keys()) != meta.get("state_dict_keys"):
        raise ValueError("STATE_DICT_KEYS_MISMATCH")

    for k, tensor in loaded_sd.items():
        if not torch.is_tensor(tensor) or tensor.dtype != torch.float32:
            raise ValueError(f"Invalid tensor dtype for {k}")
        if list(tensor.shape) != meta["state_dict_shapes"][k]:
            raise ValueError(f"Shape mismatch for {k}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite weights in {k}")

    if verify_sha256 and compute_state_dict_sha256(loaded_sd) != meta.get("state_dict_sha256"):
        raise ValueError("STATE_DICT_SHA256_MISMATCH")

    model.load_state_dict(loaded_sd, strict=True)
    model.eval()
    return model, meta
