"""Strict loader and validator for SGOD-P2-W04-A3 experiment_config.json (v1.0-locked)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

LOCKED_VERSION = "v1.0-locked"
LOCKED_STATUS = "LOCKED_PHASE2_V1_0"
REQUIRED_REGIMES = ("CFG-0", "CFG-A")
REQUIRED_LEAKAGE_COLUMNS = (
    "timestamp",
    "record_id",
    "source_node",
    "flag_raw",
    "label",
    "attack_type",
    "source_file",
    "source_line",
    "label_provenance",
    "segment_id",
    "split",
    "extra_field",
    "is_shared_tail",
)


def compute_config_sha256(path: Path) -> str:
    """Compute exact SHA-256 hex digest of an experiment_config.json file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_locked_experiment_config(config_path: str | Path) -> tuple[dict[str, Any], str]:
    """Load and validate experiment_config.json (v1.0-locked), returning (config, sha256)."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Locked experiment config not found: {path}")

    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise TypeError("experiment_config.json root must be a JSON object.")

    if cfg.get("version") != LOCKED_VERSION:
        raise ValueError(
            f"Config is not locked: expected version={LOCKED_VERSION!r}, got {cfg.get('version')!r}"
        )
    if cfg.get("status") != LOCKED_STATUS:
        raise ValueError(
            f"Config status must be {LOCKED_STATUS!r}, got {cfg.get('status')!r}"
        )
    if cfg.get("origin_real_unlocked") is not True:
        raise ValueError("Locked Phase 2 config must set origin_real_unlocked=True.")

    pending = cfg.get("pending_decisions")
    if not isinstance(pending, list) or len(pending) != 0:
        raise ValueError(f"Locked config must have pending_decisions=[], got {pending!r}")

    regimes = cfg.get("experiment_regimes", {})
    for regime in REQUIRED_REGIMES:
        if regime not in regimes:
            raise ValueError(f"Missing required experiment_regimes entry: {regime!r}")

    leakage_cols = set(cfg.get("excluded_leakage_columns", []))
    missing_leak = [c for c in REQUIRED_LEAKAGE_COLUMNS if c not in leakage_cols]
    if missing_leak:
        raise ValueError(f"excluded_leakage_columns missing required entries: {missing_leak}")

    profiles = cfg.get("feature_profiles", {})
    for name in ("hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22"):
        if name not in profiles:
            raise ValueError(f"Missing required feature profile: {name!r}")
        order = profiles[name].get("feature_order", [])
        if len(order) != int(profiles[name].get("n_features", -1)):
            raise ValueError(f"Profile {name!r} feature_order length mismatch.")
        overlap = sorted(set(order) & leakage_cols)
        if overlap:
            raise ValueError(f"Leakage columns {overlap} found inside feature_order of {name!r}")

    for temporal_profile in ("b2_baseline_a_23", "b2_baseline_b_22"):
        order = profiles[temporal_profile]["feature_order"]
        if "global_iat" not in order:
            raise ValueError(f"Profile {temporal_profile!r} must include 'global_iat' (A1/A2/B2 contract).")
        if "payload_changed_bytes" in order:
            raise ValueError(f"Profile {temporal_profile!r} contains deprecated 'payload_changed_bytes'.")
    if "can_id_int" in profiles["b2_baseline_b_22"]["feature_order"]:
        raise ValueError("b2_baseline_b_22 must exclude 'can_id_int' for shortcut ablation.")

    split_cfg = cfg.get("split", {})
    ratio_sum = float(split_cfg.get("train", 0)) + float(split_cfg.get("validation", 0)) + float(split_cfg.get("test", 0))
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")
    if split_cfg.get("shared_tail_policy") != "exclude":
        raise ValueError("Locked Phase 2 split must use shared_tail_policy='exclude'.")

    return cfg, compute_config_sha256(path)
