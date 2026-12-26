"""Python 3.10+ compatible 1D-CNN & Unidirectional LSTM Sequence Models (SGOD-P2-W06-A2).

100% compatible with:
- A1 docs/model_interface.md v1.0 (model_version="2.0.0" MAJOR bump for sequence_3d architectures)
- W04-C2 src/fl/server.py (FedAvg FLServer — zero BatchNorm/int64 buffers, pure float32 state_dict)
- W04-C3 src/federated/serialization.py (sgod-torch-bin-v1)
- W05-A2 hardened 6-step verify_checkpoint() contract (weights_only=True, scaler_policy/stats checks)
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

from models.w06_a2.sequence_features import CLASS_ORDER_MULTICLASS, SCALER_POLICY_W06

MODEL_INTERFACE_VERSION = "1.0.0"
WEIGHT_SERIALIZATION_FORMAT = "sgod-torch-bin-v1"
ALLOWED_TRAINING_ORIGINS = {"MOCK", "SYNTHETIC", "REAL"}
ALLOWED_MODEL_IDS = {"cnn1d_seq", "lstm_seq"}


def sha256_canonical_json(obj: Any) -> str:
    """Compute SHA-256 of canonical UTF-8 JSON (sort_keys=True, compact separators)."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Canonical SHA-256 matching W04-A2, W05-A2, and C2 FLServer."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        header = f"{key}|{tensor.ndim}|{tuple(tensor.shape)}|float32|".encode()
        digest.update(header)
        digest.update(tensor.numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class SequenceModelConfig:
    """Validated architectural & interface specification for W06-A2 sequence_3d models."""

    in_features: int
    num_classes: int = 5
    sequence_length: int = 16
    hidden_dim: int = 64
    num_layers: int = 2
    kernel_size: int = 3
    dropout: float = 0.2
    activation: str = "gelu"
    model_id: str = "cnn1d_seq"
    model_version: str = "2.0.0"
    input_mode: str = "sequence_3d"
    feature_profile: str = "b2_baseline_a_23"
    schema_version: str = "1.0.0"
    feature_order: tuple[str, ...] = field(default_factory=tuple)
    scaler_policy: str = SCALER_POLICY_W06
    task_mode: str = "multiclass"
    class_order: tuple[str, ...] = CLASS_ORDER_MULTICLASS

    def __post_init__(self) -> None:
        if self.model_id not in ALLOWED_MODEL_IDS:
            raise ValueError(f"model_id must be one of {sorted(ALLOWED_MODEL_IDS)}, got {self.model_id!r}")
        if self.input_mode != "sequence_3d":
            raise ValueError(f"W06-A2 requires input_mode='sequence_3d', got {self.input_mode!r}")
        if isinstance(self.in_features, bool) or self.in_features <= 0:
            raise ValueError(f"in_features must be a positive int, got {self.in_features!r}")
        if isinstance(self.num_classes, bool) or self.num_classes < 2:
            raise ValueError(f"num_classes must be an int >= 2, got {self.num_classes!r}")
        if isinstance(self.sequence_length, bool) or self.sequence_length < 2:
            raise ValueError(f"sequence_length must be an int >= 2, got {self.sequence_length!r}")
        if isinstance(self.hidden_dim, bool) or self.hidden_dim < 8 or self.hidden_dim % 8 != 0:
            raise ValueError(f"hidden_dim must be a positive multiple of 8, got {self.hidden_dim!r}")
        if isinstance(self.num_layers, bool) or self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers!r}")
        if isinstance(self.kernel_size, bool) or self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd int, got {self.kernel_size!r}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}")
        object.__setattr__(self, "dropout", float(self.dropout))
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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["feature_order"] = list(self.feature_order)
        d["class_order"] = list(self.class_order)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SequenceModelConfig:
        return cls(
            in_features=int(data["in_features"]),
            num_classes=int(data.get("num_classes", 5)),
            sequence_length=int(data.get("sequence_length", 16)),
            hidden_dim=int(data.get("hidden_dim", 64)),
            num_layers=int(data.get("num_layers", 2)),
            kernel_size=int(data.get("kernel_size", 3)),
            dropout=float(data.get("dropout", 0.2)),
            activation=str(data.get("activation", "gelu")),
            model_id=str(data.get("model_id", "cnn1d_seq")),
            model_version=str(data.get("model_version", "2.0.0")),
            input_mode=str(data.get("input_mode", "sequence_3d")),
            feature_profile=str(data.get("feature_profile", "b2_baseline_a_23")),
            schema_version=str(data.get("schema_version", "1.0.0")),
            feature_order=tuple(str(x) for x in data.get("feature_order", ())),
            scaler_policy=str(data.get("scaler_policy", SCALER_POLICY_W06)),
            task_mode=str(data.get("task_mode", "multiclass")),
            class_order=tuple(str(x) for x in data.get("class_order", CLASS_ORDER_MULTICLASS)),
        )


def _make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name!r}")


class CANSequenceModel(nn.Module):
    """Shared interface base class for W06-A2 sequence_3d models (FL & C2/C3 compatible)."""

    def __init__(self, config: SequenceModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model_id = config.model_id
        self.model_version = config.model_version
        self.input_mode = config.input_mode
        self.sequence_length = config.sequence_length
        self.n_features = config.in_features
        self.num_classes = config.num_classes

    def _validate_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.sequence_length or x.shape[2] != self.n_features:
            raise ValueError(
                f"Expected input shape (B, {self.sequence_length}, {self.n_features}), got {tuple(x.shape)}"
            )
        if x.dtype != torch.float32:
            x = x.to(dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf.")
        return x

    def compute_model_signature(self) -> str:
        """Compute canonical SHA-256 model_signature matching model_interface.md."""
        sig_payload = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "input_mode": self.input_mode,
            "sequence_length": self.sequence_length,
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

    def export_cpu_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        state = self.export_canonical_state_dict()
        for key, tensor in state.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite parameter detected in state_dict key {key!r}")
        return state

    def load_cpu_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        expected = self.state_dict()
        if list(state_dict) != list(expected):
            raise ValueError("ERR_STATE_DICT_KEY_MISMATCH")
        checked: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, reference in expected.items():
            tensor = state_dict[key]
            if tensor.dtype != torch.float32:
                raise ValueError(f"ERR_DTYPE_NOT_FLOAT32: key {key!r} has dtype {tensor.dtype}")
            if tuple(tensor.shape) != tuple(reference.shape):
                raise ValueError(f"ERR_SHAPE_MISMATCH: key {key!r}")
            cpu_tensor = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if not torch.isfinite(cpu_tensor).all():
                raise ValueError(f"ERR_NONFINITE_WEIGHTS: key {key!r}")
            checked[key] = cpu_tensor
        self.load_state_dict(checked, strict=True)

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


class CANConv1DNet(CANSequenceModel):
    """Causal-window 1D-CNN with GroupNorm (FedAvg-safe) + [AvgPool || LastFrame] fusion."""

    def __init__(self, config: SequenceModelConfig) -> None:
        if config.model_id != "cnn1d_seq":
            raise ValueError(f"CANConv1DNet requires model_id='cnn1d_seq', got {config.model_id!r}")
        super().__init__(config)
        pad = config.kernel_size // 2
        blocks: list[nn.Module] = []
        in_ch = config.in_features
        for _ in range(config.num_layers):
            blocks.append(nn.Conv1d(in_ch, config.hidden_dim, kernel_size=config.kernel_size, padding=pad))
            blocks.append(nn.GroupNorm(num_groups=8, num_channels=config.hidden_dim))
            blocks.append(_make_activation(config.activation))
            if config.dropout > 0.0:
                blocks.append(nn.Dropout(p=config.dropout))
            in_ch = config.hidden_dim

        self.backbone = nn.Sequential(*blocks)
        head_layers: list[nn.Module] = [
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            _make_activation(config.activation),
        ]
        if config.dropout > 0.0:
            head_layers.append(nn.Dropout(p=config.dropout))
        self.head = nn.Sequential(*head_layers)
        self.classifier = nn.Linear(config.hidden_dim, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._validate_input(x)
        # (B, L, F) -> (B, F, L)
        feat = self.backbone(x.transpose(1, 2))
        pooled = feat.mean(dim=-1)
        last_step = feat[:, :, -1]
        fused = torch.cat([pooled, last_step], dim=-1)
        return self.classifier(self.head(fused))


class CANLSTMNet(CANSequenceModel):
    """Strictly unidirectional (causal) LSTM with LayerNorm input projection + [Mean || Last] fusion."""

    def __init__(self, config: SequenceModelConfig) -> None:
        if config.model_id != "lstm_seq":
            raise ValueError(f"CANLSTMNet requires model_id='lstm_seq', got {config.model_id!r}")
        super().__init__(config)
        self.input_proj = nn.Sequential(
            nn.Linear(config.in_features, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            _make_activation(config.activation),
        )
        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        head_layers: list[nn.Module] = [
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            _make_activation(config.activation),
        ]
        if config.dropout > 0.0:
            head_layers.append(nn.Dropout(p=config.dropout))
        self.head = nn.Sequential(*head_layers)
        self.classifier = nn.Linear(config.hidden_dim, config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._validate_input(x)
        h_in = self.input_proj(x)
        seq_out, _ = self.lstm(h_in)
        pooled = seq_out.mean(dim=1)
        last_step = seq_out[:, -1, :]
        fused = torch.cat([pooled, last_step], dim=-1)
        return self.classifier(self.head(fused))


def build_sequence_model(config: SequenceModelConfig) -> CANSequenceModel:
    """Factory instantiating CANConv1DNet or CANLSTMNet from validated SequenceModelConfig."""
    if config.model_id == "cnn1d_seq":
        return CANConv1DNet(config)
    if config.model_id == "lstm_seq":
        return CANLSTMNet(config)
    raise ValueError(f"Unsupported model_id: {config.model_id!r}")


def reorder_state_dict_for_model(
    state_dict: Mapping[str, torch.Tensor],
    expected_keys: Sequence[str],
) -> OrderedDict[str, torch.Tensor]:
    """Restore canonical PyTorch registration key order after C3 sorted deserialization."""
    expected = list(expected_keys)
    if set(state_dict.keys()) != set(expected) or len(state_dict) != len(expected):
        raise ValueError("STATE_DICT_KEYS_MISMATCH: cannot reorder mismatched key set.")
    return OrderedDict((k, state_dict[k].detach().cpu().to(dtype=torch.float32).contiguous()) for k in expected)


def save_checkpoint(
    model: CANSequenceModel,
    pt_path: Path,
    *,
    training_origin: str,
    seed: int,
    checkpoint_frozen: bool,
    val_metrics: Mapping[str, Any],
    split_manifest_sha256: str,
    scaler_stats: Mapping[str, Any] | None = None,
    calibration_temperature: float = 1.0,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Save pure state_dict .pt paired with A1-compliant .meta.json."""
    if training_origin not in ALLOWED_TRAINING_ORIGINS:
        raise ValueError(f"Invalid training_origin: {training_origin!r}")
    if not np.isfinite(calibration_temperature) or calibration_temperature <= 0.0:
        raise ValueError(f"calibration_temperature must be a positive finite float, got {calibration_temperature!r}")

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
        "calibration_temperature": float(calibration_temperature),
        "task_mode": model.config.task_mode,
        "num_classes": model.config.num_classes,
        "class_order": list(model.config.class_order),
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


def verify_checkpoint(
    pt_path: Path,
    *,
    require_frozen: bool = False,
    verify_sha256: bool = True,
) -> tuple[CANSequenceModel, dict[str, Any]]:
    """Hardened 6-step checkpoint verification with weights_only=True."""
    meta_path = pt_path.with_suffix(".meta.json")
    if not pt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"CHECKPOINT_INCOMPLETE: missing {pt_path} or {meta_path}")

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = SequenceModelConfig.from_dict(meta["architecture_config"])
    model = build_sequence_model(cfg)

    if meta.get("model_signature") != model.compute_model_signature():
        raise ValueError("SIGNATURE_MISMATCH in checkpoint metadata.")
    if meta.get("n_features") != cfg.in_features or meta.get("feature_profile") != cfg.feature_profile:
        raise ValueError("METADATA_MISMATCH: top-level n_features/feature_profile contradicts architecture_config.")
    if meta.get("input_mode") != cfg.input_mode or meta.get("sequence_length") != cfg.sequence_length:
        raise ValueError("METADATA_MISMATCH: top-level input_mode/sequence_length contradicts architecture_config.")
    if meta.get("feature_order") != list(cfg.feature_order) or meta.get("class_order") != list(cfg.class_order):
        raise ValueError("METADATA_MISMATCH: top-level feature_order/class_order contradicts architecture_config.")
    if meta.get("scaler_policy") != cfg.scaler_policy:
        raise ValueError("METADATA_MISMATCH: top-level scaler_policy contradicts architecture_config.")

    temp_val = meta.get("calibration_temperature", 1.0)
    if isinstance(temp_val, bool) or not isinstance(temp_val, (int, float)) or not np.isfinite(temp_val) or temp_val <= 0:
        raise ValueError(f"METADATA_MISMATCH: invalid calibration_temperature={temp_val!r}")

    frozen_val = meta.get("checkpoint_frozen")
    if type(frozen_val) is not bool:
        raise TypeError(f"checkpoint_frozen must be a strict bool, got {type(frozen_val).__name__}")
    if require_frozen and not frozen_val:
        raise ValueError("CHECKPOINT_NOT_FROZEN: cannot evaluate test split on unfrozen checkpoint.")

    scaler_meta = meta.get("scaler_stats")
    if scaler_meta is None:
        if cfg.scaler_policy != "PENDING_MENTOR":
            raise ValueError("SCALER_STATS_INVALID: scaler_stats is required for non-PENDING_MENTOR policy.")
    else:
        if not isinstance(scaler_meta, Mapping):
            raise TypeError("SCALER_STATS_INVALID: scaler_stats must be a mapping.")
        if scaler_meta.get("feature_profile") != cfg.feature_profile:
            raise ValueError("SCALER_STATS_INVALID: scaler_stats.feature_profile mismatch.")
        if scaler_meta.get("policy") != cfg.scaler_policy:
            raise ValueError("SCALER_STATS_INVALID: scaler_stats.policy mismatch.")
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
            raise ValueError("SCALER_STATS_INVALID: malformed mean/std in scaler_stats.")

    if verify_sha256:
        actual_file_sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()
        if actual_file_sha != meta.get("checkpoint_sha256"):
            raise ValueError("CHECKPOINT_SHA256_MISMATCH: .pt file corrupted or tampered.")

    loaded = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise TypeError("Checkpoint .pt must contain a pure state_dict mapping.")
    expected_keys = list(model.state_dict().keys())
    if list(loaded.keys()) != expected_keys:
        raise ValueError("STATE_DICT_KEYS_MISMATCH: keys or order do not match model.")
    for k, v in loaded.items():
        if not isinstance(v, torch.Tensor) or not torch.isfinite(v).all():
            raise ValueError(f"Non-finite or invalid tensor for key {k!r}.")
    if verify_sha256:
        actual_sd_sha = compute_state_dict_sha256(loaded)
        if actual_sd_sha != meta.get("state_dict_sha256"):
            raise ValueError("STATE_DICT_SHA256_MISMATCH: state_dict digest mismatch.")

    model.load_state_dict(loaded, strict=True)
    model.eval()
    return model, meta
