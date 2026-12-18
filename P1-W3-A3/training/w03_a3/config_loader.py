"""Load and validate A3 W03 dual-schema experiment configuration (Schema 1.0.0 HCRL + 0.1.0-mock)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "w03_a3" / "experiment_config.json"
)

FORBIDDEN_FEATURE_COLUMNS = frozenset({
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
    "is_shared_tail",
})

CANONICAL_FEATURE_ORDERS: dict[str, list[str]] = {
    "hcrl_frame_18": (
        ["can_id_int", "dlc"]
        + [f"data_{i}" for i in range(8)]
        + [f"payload_mask_{i}" for i in range(8)]
    ),
    "b2_baseline_a_23": (
        ["can_id_int", "dlc"]
        + [f"data_{i}" for i in range(8)]
        + [f"payload_mask_{i}" for i in range(8)]
        + [
            "inter_arrival_time",
            "can_id_freq_1s",
            "rolling_mean_iat",
            "rolling_std_iat",
            "payload_changed_bytes",
        ]
    ),
    "b2_baseline_b_22": (
        ["dlc"]
        + [f"data_{i}" for i in range(8)]
        + [f"payload_mask_{i}" for i in range(8)]
        + [
            "inter_arrival_time",
            "can_id_freq_1s",
            "rolling_mean_iat",
            "rolling_std_iat",
            "payload_changed_bytes",
        ]
    ),
    "mock_10": ["can_id", "dlc"] + [f"data_{i}" for i in range(8)],
}

CANONICAL_HCRL_MULTICLASS = {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4}
CANONICAL_HCRL_BINARY = {"normal": 0, "attack": 1}


def load_experiment_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load experiment_config.json and validate A2/B1/B2/A3 W03 contract invariants."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    active_schema = cfg.get("active_schema_version")
    if active_schema not in ("1.0.0", "0.1.0-mock"):
        raise ValueError(f"Unsupported active_schema_version: {active_schema!r}")

    profiles = cfg.get("feature_profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("feature_profiles must be a non-empty dict")

    active_profile = cfg.get("active_feature_profile")
    if active_profile not in profiles:
        raise ValueError(f"active_feature_profile {active_profile!r} not in feature_profiles")

    for prof_name, prof_spec in profiles.items():
        order = prof_spec.get("feature_order", [])
        if not isinstance(order, list) or not order or len(order) != len(set(order)):
            raise ValueError(f"Invalid or duplicate feature_order in profile {prof_name!r}")
        if prof_spec.get("n_features") != len(order):
            raise ValueError(f"n_features mismatch in profile {prof_name!r}")
        overlap = FORBIDDEN_FEATURE_COLUMNS.intersection(order)
        if overlap:
            raise ValueError(f"Forbidden leakage/target columns in {prof_name!r}: {sorted(overlap)}")
        if prof_name in CANONICAL_FEATURE_ORDERS and order != CANONICAL_FEATURE_ORDERS[prof_name]:
            raise ValueError(f"Feature order drift vs A2 canonical spec for {prof_name!r}")

    excluded = set(cfg.get("excluded_leakage_columns", []))
    if not FORBIDDEN_FEATURE_COLUMNS.issubset(excluded):
        missing = sorted(FORBIDDEN_FEATURE_COLUMNS - excluded)
        raise ValueError(f"excluded_leakage_columns missing required entries: {missing}")

    # Validate label contracts
    contracts = cfg.get("label_contracts", {})
    for cname in ("hcrl_multiclass_5", "hcrl_binary_2", "mock_multiclass_6"):
        if cname not in contracts:
            raise ValueError(f"Missing required label contract: {cname}")
        c = contracts[cname]
        n = c.get("num_classes")
        mapping = c.get("mapping", {})
        if (
            type(n) is not int
            or n < 2
            or not isinstance(mapping, dict)
            or len(mapping) != n
            or any(type(v) is not int for v in mapping.values())
            or set(mapping.values()) != set(range(n))
        ):
            raise ValueError(f"Invalid label contract: {cname}")
        if c.get("benign_class") != 0:
            raise ValueError(f"benign_class must be 0 in {cname}")

    if contracts["hcrl_multiclass_5"]["mapping"] != CANONICAL_HCRL_MULTICLASS:
        raise ValueError("hcrl_multiclass_5 mapping drifts from A2/B1 canonical spec")
    if contracts["hcrl_binary_2"]["mapping"] != CANONICAL_HCRL_BINARY:
        raise ValueError("hcrl_binary_2 mapping drifts from A2/B1 canonical spec")

    # Validate split spec including purge gap & shared tail policy
    split = cfg.get("split", {})
    for key in ("train", "validation", "test"):
        val = split.get(key)
        if type(val) not in (int, float) or not math.isfinite(val) or not 0 < val < 1:
            raise ValueError(f"Invalid split ratio for {key}: {val!r}")
    ratio_sum = split["train"] + split["validation"] + split["test"]
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")

    gap = split.get("purge_gap_frac")
    if type(gap) not in (int, float) or not math.isfinite(gap) or not 0.0 <= gap < 0.25:
        raise ValueError(f"Invalid purge_gap_frac: {gap!r}")

    if split.get("shared_tail_policy") not in ("exclude", "isolate", "keep"):
        raise ValueError(f"Invalid shared_tail_policy: {split.get('shared_tail_policy')!r}")

    # Validate FL / Non-IID / Seeds
    if type(cfg.get("clients")) is not int or cfg["clients"] < 2:
        raise ValueError("clients must be integer >= 2")
    fl = cfg.get("fl_training", {})
    for k in ("rounds", "local_epochs", "early_stopping_patience"):
        if type(fl.get(k)) is not int or fl[k] < 1:
            raise ValueError(f"Invalid fl_training.{k}")
    alpha = cfg.get("non_iid", {}).get("dirichlet_alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid non_iid.dirichlet_alpha")
    minimum = cfg.get("non_iid", {}).get("min_samples_per_client")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Invalid non_iid.min_samples_per_client")
    seeds = cfg.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(x) is not int for x in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Invalid seeds")

    return cfg


def reconcile_label_value(
    attack_type: str | None = None,
    raw_label: int | None = None,
    task_mode: str = "multiclass",
    schema_version: str = "1.0.0",
) -> int:
    """Strictly map HCRL attack_type / binary label without silent coercion or dropping."""
    if schema_version != "1.0.0":
        raise ValueError(f"reconcile_label_value supports schema 1.0.0, got {schema_version!r}")

    if task_mode == "multiclass":
        if attack_type is None:
            raise ValueError("attack_type is required for HCRL multiclass mapping")
        key = str(attack_type).strip().lower()
        if key not in CANONICAL_HCRL_MULTICLASS:
            raise ValueError(f"Unknown HCRL attack_type: {attack_type!r}")
        mapped = CANONICAL_HCRL_MULTICLASS[key]
        if raw_label is not None:
            if type(raw_label) is not int or raw_label not in (0, 1):
                raise ValueError(f"Invalid binary raw_label: {raw_label!r}")
            expected_bin = 0 if mapped == 0 else 1
            if raw_label != expected_bin:
                raise ValueError(f"Label mismatch: attack_type={key!r} conflicts with raw_label={raw_label}")
        return mapped

    if task_mode == "binary":
        if raw_label is not None:
            if type(raw_label) is not int or raw_label not in (0, 1):
                raise ValueError(f"Invalid binary raw_label: {raw_label!r}")
            if attack_type is not None:
                key = str(attack_type).strip().lower()
                if key not in CANONICAL_HCRL_MULTICLASS:
                    raise ValueError(f"Unknown HCRL attack_type: {attack_type!r}")
                expected_bin = 0 if key == "normal" else 1
                if raw_label != expected_bin:
                    raise ValueError(f"Label mismatch: attack_type={key!r} conflicts with raw_label={raw_label}")
            return raw_label
        if attack_type is not None:
            key = str(attack_type).strip().lower()
            if key not in CANONICAL_HCRL_MULTICLASS:
                raise ValueError(f"Unknown HCRL attack_type: {attack_type!r}")
            return 0 if key == "normal" else 1
        raise ValueError("Either raw_label or attack_type must be provided for binary mode")

    raise ValueError(f"Unsupported task_mode: {task_mode!r}")
