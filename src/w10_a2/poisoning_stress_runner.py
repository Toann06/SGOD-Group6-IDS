"""SGOD-P3-W10-A2: Multi-Round Noisy & Poisoned FL Stress Testing Engine (REQ-09).

Upgrades W09-A2 (single offline round, 3-class prefix validation probe, mock fallback) to:
  1. Stratified 5-class Validation-only probe (Normal/DoS/Fuzzy/Gear/RPM all covered; Test 100% locked).
  2. Multi-round FL simulation (default R=3 rounds, K=5 disjoint clients) on real HCRL 100k Train/Val/Test
     splits over both IID and label-skewed Non-IID (clean baseline + 1/5 valid-hash Sign-Flip poisoning)
     partitions, using real frozen GD2 checkpoints (W06 1D-CNN 23f v2.0.0 & W05 MLP 23f v1.0.0).
  3. Enforced execution on `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1` on main),
     reusing hardened W09-A2 `FLIntegrityGate` (strict 9-field package-metadata binding, `metadata_hash`
     check, strict float32 dtype, zero silent fallback to Test or mock ledger).
  4. Head-to-head defense comparison across 4 policies:
       - `no_verify_fedavg`            (control without L1 verify)
       - `l1_only_fedavg`              (Layer 1 hash/ledger only — proves L1 does NOT stop valid-hash poisoning)
       - `l1_l2_l3_quarantine_fedavg`  (Layer 1 + L2/L3 behavioral quarantine on 5-class Val probe + FedAvg)
       - `l1_coord_trimmed_mean`       (Layer 1 + Byzantine-tolerant coordinate-wise Trimmed Mean, trim_k=1)

Security boundary disclaimer (ClickUp W10 DoD):
  - Cryptographic hash / ledger verification (Layer 1) detects transit tampering, corrupted payloads,
    metadata drift, and replay attacks, but CANNOT prevent malicious-but-valid model poisoning updates.
  - All L2/L3 thresholds remain internal experimental proposals (`PENDING_MENTOR`); simulated in-memory
    ledger (`blockchain_simulator_v1`) is NOT a Hyperledger Fabric production network.
"""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import torch

from src.federated.serialization import serialize_weights
from src.fl.aggregation import fedavg
from src.fl.contracts import ClientUpdatePackage
from src.w08_a2.weight_impact_probe import (
    CLASS_ORDER_MULTICLASS,
    _flip_single_float32_bit,
)
from src.w09_a2.fl_integrity_runner import (
    EvalSnapshot,
    FLIntegrityGate,
    _clone_cpu_float32_state,
    _ensure_validator_compat_model,
    _forward_batched,
    _make_package,
    _reorder_state_dict,
    build_contract_v2_metadata,
    create_ledger,
    evaluate_model_snapshot,
)

MODULE_VERSION = "1.0.0"
CLASS_NAMES: tuple[str, ...] = CLASS_ORDER_MULTICLASS
VALID_POLICIES: tuple[str, ...] = (
    "no_verify_fedavg",
    "l1_only_fedavg",
    "l1_l2_l3_quarantine_fedavg",
    "l1_coord_trimmed_mean",
)
VALID_DISTRIBUTIONS: tuple[str, ...] = ("iid", "non_iid")
VALID_PROBE_MODES: tuple[str, ...] = ("stratified_5class_val", "legacy_w09_prefix_val")
VALID_PERTURBATIONS: tuple[str, ...] = (
    "none",
    "transit_bit_flip_exp",
    "gaussian_0.01",
    "gaussian_0.20",
    "sign_flip",
    "scaling_8x",
    "targeted_gear_rpm",
)
REQUIRED_SCENARIO_KEYS: tuple[str, ...] = (
    "scenario_id",
    "scenario_group",
    "distribution",
    "policy",
    "probe_mode",
    "num_malicious",
    "perturbation",
)


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_finite_positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite float, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    return val


def _validate_label_array(
    y: Any,
    *,
    num_classes: int = 5,
    name: str = "y",
) -> np.ndarray:
    """Validate 1D non-empty integer (non-bool) label array strictly within [0, num_classes - 1]."""
    _validate_positive_int("num_classes", num_classes)
    if isinstance(y, torch.Tensor):
        if y.dtype == torch.bool or y.is_floating_point() or y.is_complex():
            raise ValueError(f"{name} must have integer dtype, got {y.dtype}")
        y_arr = y.detach().cpu().numpy()
    else:
        y_arr = np.asarray(y)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {y_arr.shape}")
    if y_arr.dtype == np.bool_ or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {y_arr.dtype}")
    min_lbl = int(np.min(y_arr))
    max_lbl = int(np.max(y_arr))
    if min_lbl < 0 or max_lbl >= num_classes:
        raise ValueError(
            f"INVALID_LABEL_DOMAIN:{name}: values must be in [0, {num_classes - 1}], "
            f"got [{min_lbl}, {max_lbl}]"
        )
    return y_arr


def _validate_client_partitions(
    client_partitions: Sequence[np.ndarray],
    *,
    n_train: int,
) -> list[np.ndarray]:
    """Validate non-empty, in-bounds, strictly disjoint integer client partition index slices."""
    if not isinstance(client_partitions, Sequence) or isinstance(client_partitions, (str, bytes)):
        raise TypeError("client_partitions must be a sequence of index arrays")
    num_clients = len(client_partitions)
    if num_clients < 2:
        raise ValueError(f"num_clients must be >= 2, got {num_clients}")

    validated: list[np.ndarray] = []
    seen: set[int] = set()
    for c_idx, part in enumerate(client_partitions):
        arr = np.asarray(part)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(f"INVALID_CLIENT_PARTITION:client_{c_idx + 1}: must be non-empty 1D array")
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"INVALID_CLIENT_PARTITION_DTYPE:client_{c_idx + 1}: got {arr.dtype}"
            )
        min_idx = int(np.min(arr))
        max_idx = int(np.max(arr))
        if min_idx < 0 or max_idx >= n_train:
            raise ValueError(
                f"INVALID_PARTITION_INDEX:client_{c_idx + 1}: indices [{min_idx}, {max_idx}] "
                f"out of bounds [0, {n_train - 1}]"
            )
        arr_i64 = arr.astype(np.int64, copy=False)
        if len(np.unique(arr_i64)) != len(arr_i64):
            raise ValueError(f"DUPLICATE_INDEX_IN_CLIENT_PARTITION:client_{c_idx + 1}")
        for idx_val in arr_i64.tolist():
            if idx_val in seen:
                raise ValueError(f"OVERLAPPING_CLIENT_PARTITIONS:index={idx_val}")
            seen.add(idx_val)
        validated.append(arr_i64)
    return validated


def _compute_row_fingerprints(x: torch.Tensor, y: np.ndarray) -> list[bytes]:
    """Compute order-independent 16-byte blake2b fingerprints per (feature_tensor, label) row."""
    x_np = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
    y_i32 = np.asarray(y, dtype=np.int32)
    n = len(y_i32)
    out: list[bytes] = []
    for idx in range(n):
        h = hashlib.blake2b(x_np[idx].tobytes(), digest_size=16)
        h.update(int(y_i32[idx]).to_bytes(4, "little", signed=True))
        out.append(h.digest())
    return out


def _validate_record_ids(record_ids: Sequence[Any], *, expected_len: int, name: str) -> set[Any]:
    """Validate non-empty, unique, non-blank canonical record IDs matching tensor length."""
    if not isinstance(record_ids, Sequence) or isinstance(record_ids, (str, bytes)):
        raise TypeError(f"INVALID_RECORD_IDS_TYPE:{name}: expected sequence of IDs")
    if len(record_ids) != expected_len:
        raise ValueError(f"{name.upper()}_LENGTH_MISMATCH: {len(record_ids)} != {expected_len}")
    seen: set[Any] = set()
    for item in record_ids:
        if item is None or (isinstance(item, str) and not item.strip()):
            raise ValueError(f"INVALID_RECORD_ID_VALUE:{name}: contains None or blank ID")
        if isinstance(item, tuple) and (
            len(item) == 0 or any(part is None or (isinstance(part, str) and not part.strip()) for part in item)
        ):
            raise ValueError(f"INVALID_RECORD_ID_VALUE:{name}: contains invalid tuple ID {item!r}")
        if item in seen:
            raise ValueError(f"DUPLICATE_RECORD_IDS:{name}")
        seen.add(item)
    return seen


def _check_probe_isolated_from_test(
    x_probe: torch.Tensor,
    y_probe: np.ndarray,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    *,
    probe_record_ids: Sequence[Any] | None = None,
    test_record_ids: Sequence[Any] | None = None,
    require_record_ids: bool = True,
    max_content_overlap_ratio: float = 0.10,
) -> None:
    """Fail-closed guard preventing Test split (or any reordered/non-contiguous copy) as L3 probe.

    Enforces two complementary layers:
      1. Mandatory canonical record-ID provenance binding by default (`require_record_ids=True`):
         rejects missing IDs, duplicate/blank IDs, and even a single overlapping Test ID.
      2. Always-on memory alias + order-invariant row-fingerprint checks catching full copies,
         strided/non-contiguous slices, reversed/shuffled permutations, and mixed Test leakage
         (>= 10%) even if callers pass forged distinct IDs or explicitly disable record-ID check.
    """
    if require_record_ids and (probe_record_ids is None or test_record_ids is None):
        raise ValueError("THREE_LAYER_GATE_REQUIRES_PROBE_AND_TEST_RECORD_IDS")
    if (probe_record_ids is None) != (test_record_ids is None):
        raise ValueError("PROBE_AND_TEST_RECORD_IDS_MUST_BOTH_BE_PROVIDED")
    if probe_record_ids is not None and test_record_ids is not None:
        probe_id_set = _validate_record_ids(
            probe_record_ids, expected_len=len(x_probe), name="probe_record_ids"
        )
        test_id_set = _validate_record_ids(
            test_record_ids, expected_len=len(x_test), name="test_record_ids"
        )
        id_overlap = len(probe_id_set & test_id_set)
        if id_overlap > 0:
            raise ValueError(f"PROBE_TEST_RECORD_ID_OVERLAP:{id_overlap}")

    if x_probe is x_test or y_probe is y_test:
        raise ValueError("PROBE_TEST_ALIAS_FORBIDDEN")
    if (
        x_probe.numel() > 0
        and x_test.numel() > 0
        and x_probe.untyped_storage().data_ptr() == x_test.untyped_storage().data_ptr()
    ):
        raise ValueError("PROBE_TEST_MEMORY_ALIAS_FORBIDDEN")
    if np.shares_memory(y_probe, y_test):
        raise ValueError("PROBE_TEST_MEMORY_ALIAS_FORBIDDEN")
    if (
        x_probe.shape == x_test.shape
        and torch.equal(x_probe, x_test)
        and np.array_equal(y_probe, y_test)
    ):
        raise ValueError("PROBE_IDENTICAL_TO_TEST_FORBIDDEN")

    if x_probe.shape[1:] == x_test.shape[1:]:
        n_probe = len(x_probe)
        probe_fps = _compute_row_fingerprints(x_probe, y_probe)
        test_counts = Counter(_compute_row_fingerprints(x_test, y_test))
        probe_counts = Counter(probe_fps)
        matched_rows = sum(min(cnt, test_counts[fp]) for fp, cnt in probe_counts.items())
        if matched_rows == n_probe:
            raise ValueError("PROBE_TEST_CONTENT_SUBSET_FORBIDDEN")
        overlap_ratio = matched_rows / float(n_probe)
        if matched_rows >= 5 and overlap_ratio >= max_content_overlap_ratio:
            raise ValueError(
                f"PROBE_TEST_CONTENT_OVERLAP_FORBIDDEN: {matched_rows}/{n_probe} "
                f"({overlap_ratio:.2%}) >= {max_content_overlap_ratio:.0%}"
            )


def _delta_opt(after: float | None, before: float | None) -> float | None:
    if after is None or before is None:
        return None
    return float(after - before)


def _round_opt(value: float | None, digits: int = 6) -> float | str:
    return "" if value is None else round(float(value), digits)


@dataclass(frozen=True)
class StratifiedProbeMetadata:
    """Metadata proving exact 5-class composition of Validation-only probe slice."""

    probe_mode: str
    target_size: int
    actual_size: int
    source_split_size: int
    min_per_class: int
    seed: int
    class_counts: dict[str, int]
    all_classes_covered: bool
    indices_sha256: str


@dataclass(frozen=True)
class RoundTrajectoryPoint:
    """Per-round telemetry and locked-Test IDS metrics during a multi-round FL run."""

    round_id: int
    round_status: str
    submitted_clients: int
    accepted_clients: int
    rejected_l1_clients: int
    quarantined_l23_clients: int
    honest_submitted: int
    honest_accepted: int
    honest_false_rejected: int
    malicious_submitted: int
    malicious_accepted: int
    malicious_blocked_or_quarantined: int
    total_samples_aggregated: int
    aggregation_method_used: str
    global_hash_before: str
    global_hash_after: str
    global_hash_changed: bool
    accuracy: float
    macro_f1: float
    benign_fpr: float | None
    fnr_normal: float | None
    fnr_dos: float | None
    fnr_fuzzy: float | None
    fnr_gear: float | None
    fnr_rpm: float | None
    delta_macro_f1_vs_init: float
    reject_codes: tuple[str, ...]
    triggered_rules: tuple[str, ...]
    round_elapsed_ms: float


@dataclass(frozen=True)
class MultiRoundScenarioResult:
    """Complete outcome of one multi-round FL stress scenario on one frozen model."""

    scenario_id: str
    scenario_group: str
    model_label: str
    model_id: str
    model_version: str
    distribution: str
    policy: str
    probe_mode: str
    num_rounds: int
    num_clients: int
    num_malicious: int
    malicious_ratio: float
    perturbation: str
    ledger_backend: str
    init_global_hash: str
    final_global_hash: str
    init_accuracy: float
    final_accuracy: float
    delta_accuracy: float
    init_macro_f1: float
    final_macro_f1: float
    delta_macro_f1: float
    init_benign_fpr: float | None
    final_benign_fpr: float | None
    delta_benign_fpr: float | None
    init_fnr_dos: float | None
    final_fnr_dos: float | None
    delta_fnr_dos: float | None
    init_fnr_fuzzy: float | None
    final_fnr_fuzzy: float | None
    delta_fnr_fuzzy: float | None
    init_fnr_gear: float | None
    final_fnr_gear: float | None
    delta_fnr_gear: float | None
    init_fnr_rpm: float | None
    final_fnr_rpm: float | None
    delta_fnr_rpm: float | None
    total_submissions: int
    total_honest_submissions: int
    total_honest_false_rejected: int
    benign_frr: float
    total_malicious_submissions: int
    total_malicious_blocked_or_quarantined: int
    malicious_mitigation_rate: float | None
    rounds_completed: int
    rounds_failed: int
    triggered_rules_summary: tuple[str, ...]
    total_elapsed_ms: float
    trajectory: tuple[RoundTrajectoryPoint, ...]

    def to_flat_csv_row(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "scenario_group": self.scenario_group,
            "model_label": self.model_label,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "distribution": self.distribution,
            "policy": self.policy,
            "probe_mode": self.probe_mode,
            "num_rounds": self.num_rounds,
            "num_clients": self.num_clients,
            "num_malicious": self.num_malicious,
            "malicious_ratio": round(self.malicious_ratio, 4),
            "perturbation": self.perturbation,
            "ledger_backend": self.ledger_backend,
            "init_accuracy": round(self.init_accuracy, 6),
            "final_accuracy": round(self.final_accuracy, 6),
            "delta_accuracy": round(self.delta_accuracy, 6),
            "init_macro_f1": round(self.init_macro_f1, 6),
            "final_macro_f1": round(self.final_macro_f1, 6),
            "delta_macro_f1": round(self.delta_macro_f1, 6),
            "init_benign_fpr": _round_opt(self.init_benign_fpr),
            "final_benign_fpr": _round_opt(self.final_benign_fpr),
            "delta_benign_fpr": _round_opt(self.delta_benign_fpr),
            "delta_fnr_dos": _round_opt(self.delta_fnr_dos),
            "delta_fnr_fuzzy": _round_opt(self.delta_fnr_fuzzy),
            "delta_fnr_gear": _round_opt(self.delta_fnr_gear),
            "delta_fnr_rpm": _round_opt(self.delta_fnr_rpm),
            "total_submissions": self.total_submissions,
            "total_honest_submissions": self.total_honest_submissions,
            "total_honest_false_rejected": self.total_honest_false_rejected,
            "benign_frr": round(self.benign_frr, 6),
            "total_malicious_submissions": self.total_malicious_submissions,
            "total_malicious_blocked_or_quarantined": self.total_malicious_blocked_or_quarantined,
            "malicious_mitigation_rate": _round_opt(self.malicious_mitigation_rate),
            "rounds_completed": self.rounds_completed,
            "rounds_failed": self.rounds_failed,
            "triggered_rules": ";".join(self.triggered_rules_summary),
            "init_global_hash": self.init_global_hash,
            "final_global_hash": self.final_global_hash,
        }


def build_stratified_val_probe(
    y_val: np.ndarray,
    *,
    target_size: int = 2000,
    min_per_class: int = 150,
    num_classes: int = 5,
    seed: int = 42,
    require_all_classes: bool = True,
) -> tuple[np.ndarray, StratifiedProbeMetadata]:
    """Build a deterministic 5-class stratified Validation-only probe slice.

    Guarantees representation of all 5 classes (Normal, DoS, Fuzzy, Gear, RPM) using a
    minimum floor (`min_per_class`, capped by available count) plus proportional allocation
    of the remaining budget. Never touches Train or Test splits.
    """
    _validate_positive_int("target_size", target_size)
    _validate_non_negative_int("min_per_class", min_per_class)
    _validate_positive_int("num_classes", num_classes)
    if num_classes != len(CLASS_NAMES):
        raise ValueError(f"num_classes must equal {len(CLASS_NAMES)}, got {num_classes}")
    _validate_non_negative_int("seed", seed)

    y_arr = _validate_label_array(y_val, num_classes=num_classes, name="y_val")
    n_total = len(y_arr)
    eff_target = min(target_size, n_total)

    if require_all_classes:
        if eff_target < num_classes:
            raise ValueError(
                f"TARGET_SIZE_BELOW_NUM_CLASSES: effective target {eff_target} < {num_classes}"
            )
        if min_per_class <= 0:
            raise ValueError(
                "MIN_PER_CLASS_MUST_BE_POSITIVE_WHEN_ALL_CLASSES_REQUIRED: "
                f"got min_per_class={min_per_class!r}"
            )

    rng = np.random.default_rng(seed)

    by_class: dict[int, np.ndarray] = {}
    for cls in range(num_classes):
        idx = np.flatnonzero(y_arr == cls)
        by_class[cls] = idx
        if require_all_classes and len(idx) == 0:
            raise ValueError(f"STRATIFIED_PROBE_MISSING_CLASS:{CLASS_NAMES[cls]}")

    present_classes = [c for c in range(num_classes) if len(by_class[c]) > 0]
    if not present_classes:
        raise ValueError("STRATIFIED_PROBE_NO_VALID_CLASSES")

    alloc: dict[int, int] = {c: 0 for c in range(num_classes)}
    eff_floor = min(min_per_class, eff_target // len(present_classes))
    for c in present_classes:
        alloc[c] = min(len(by_class[c]), eff_floor)

    remaining_budget = eff_target - sum(alloc.values())
    if remaining_budget > 0:
        avail = {c: len(by_class[c]) - alloc[c] for c in present_classes}
        total_avail = sum(avail.values())
        if total_avail > 0:
            raw_add = {c: (remaining_budget * avail[c]) / total_avail for c in present_classes}
            int_add = {c: min(avail[c], math.floor(raw_add[c])) for c in present_classes}
            for c in present_classes:
                alloc[c] += int_add[c]
            leftover = eff_target - sum(alloc.values())
            order = sorted(present_classes, key=lambda c: (-(raw_add[c] - int_add[c]), c))
            for c in order:
                if leftover <= 0:
                    break
                if alloc[c] < len(by_class[c]):
                    alloc[c] += 1
                    leftover -= 1

    chosen_parts: list[np.ndarray] = []
    for c in range(num_classes):
        k = alloc[c]
        if k > 0:
            chosen_parts.append(rng.choice(by_class[c], size=k, replace=False))

    indices = np.sort(np.concatenate(chosen_parts).astype(np.int64, copy=False))
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError("Duplicate indices generated in stratified probe")

    counts_map = {CLASS_NAMES[c]: int(np.sum(y_arr[indices] == c)) for c in range(num_classes)}
    all_covered = all(counts_map[CLASS_NAMES[c]] > 0 for c in range(num_classes))
    if require_all_classes and not all_covered:
        raise ValueError(f"STRATIFIED_PROBE_COVERAGE_FAILED: counts={counts_map}")

    meta = StratifiedProbeMetadata(
        probe_mode="stratified_5class_val",
        target_size=target_size,
        actual_size=len(indices),
        source_split_size=n_total,
        min_per_class=min_per_class,
        seed=seed,
        class_counts=counts_map,
        all_classes_covered=all_covered,
        indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
    )
    return indices, meta


def build_prefix_val_probe(
    y_val: np.ndarray,
    *,
    target_size: int = 2000,
    num_classes: int = 5,
) -> tuple[np.ndarray, StratifiedProbeMetadata]:
    """Legacy W09 prefix Validation slice (first N samples) for direct probe ablation."""
    _validate_positive_int("target_size", target_size)
    _validate_positive_int("num_classes", num_classes)
    if num_classes != len(CLASS_NAMES):
        raise ValueError(f"num_classes must equal {len(CLASS_NAMES)}, got {num_classes}")
    y_arr = _validate_label_array(y_val, num_classes=num_classes, name="y_val")
    eff_target = min(target_size, len(y_arr))
    indices = np.arange(eff_target, dtype=np.int64)
    counts_map = {CLASS_NAMES[c]: int(np.sum(y_arr[indices] == c)) for c in range(num_classes)}
    meta = StratifiedProbeMetadata(
        probe_mode="legacy_w09_prefix_val",
        target_size=target_size,
        actual_size=len(indices),
        source_split_size=len(y_arr),
        min_per_class=0,
        seed=0,
        class_counts=counts_map,
        all_classes_covered=all(counts_map[CLASS_NAMES[c]] > 0 for c in range(num_classes)),
        indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
    )
    return indices, meta


def build_client_partitions(
    y_train: np.ndarray,
    *,
    num_clients: int = 5,
    samples_per_client: int = 512,
    distribution: str = "iid",
    seed: int = 42,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build strictly disjoint client index slices from Train (IID or label-skewed Non-IID).

    Disjointness is guaranteed across all clients within a single call/distribution.
    Independent calls for IID and Non-IID draw separate experiments from Train.
    """
    _validate_positive_int("num_clients", num_clients)
    _validate_positive_int("samples_per_client", samples_per_client)
    if distribution not in VALID_DISTRIBUTIONS:
        raise ValueError(f"distribution must be in {VALID_DISTRIBUTIONS}, got {distribution!r}")
    _validate_non_negative_int("seed", seed)

    y_arr = _validate_label_array(y_train, num_classes=len(CLASS_NAMES), name="y_train")
    if len(y_arr) < num_clients * samples_per_client:
        raise ValueError(
            f"y_train length {len(y_arr)} insufficient for {num_clients}x{samples_per_client}"
        )

    rng = np.random.default_rng(seed)
    partitions: list[np.ndarray] = []
    pool_fallback_used = False

    if distribution == "iid":
        perm = rng.permutation(len(y_arr))[: num_clients * samples_per_client]
        for c_idx in range(num_clients):
            sl = np.sort(
                perm[c_idx * samples_per_client : (c_idx + 1) * samples_per_client].astype(np.int64)
            )
            partitions.append(sl)
    else:
        # Label-skewed Non-IID: each client specializes in Normal (0) + 1 primary attack class
        # (cycling over DoS, Fuzzy, Gear, RPM, DoS) with minor spillover; strictly disjoint.
        pools: dict[int, list[int]] = {}
        for cls in range(len(CLASS_NAMES)):
            idx = np.flatnonzero(y_arr == cls)
            rng.shuffle(idx)
            pools[cls] = idx.tolist()

        def _pop_from_pool(cls: int, count: int) -> list[int]:
            take = min(count, len(pools[cls]))
            out = pools[cls][:take]
            del pools[cls][:take]
            return out

        for c_idx in range(num_clients):
            primary_attack = 1 + (c_idx % 4)
            target_normal = round(samples_per_client * 0.55)
            target_primary = round(samples_per_client * 0.35)
            chosen: list[int] = []
            got_normal = _pop_from_pool(0, target_normal)
            got_primary = _pop_from_pool(primary_attack, target_primary)
            if len(got_normal) < target_normal or len(got_primary) < target_primary:
                pool_fallback_used = True
                warnings.warn(
                    f"Non-IID client_{c_idx + 1} class pool short "
                    f"(normal={len(got_normal)}/{target_normal}, "
                    f"primary={CLASS_NAMES[primary_attack]}:{len(got_primary)}/{target_primary}); "
                    "filling shortfall from remaining Train pools.",
                    UserWarning,
                    stacklevel=2,
                )
            chosen.extend(got_normal)
            chosen.extend(got_primary)
            other_classes = [cls for cls in (1, 2, 3, 4, 0) if cls != primary_attack]
            rem = samples_per_client - len(chosen)
            while rem > 0:
                progressed = False
                for cls in other_classes:
                    if rem <= 0:
                        break
                    got = _pop_from_pool(cls, min(rem, max(1, rem // len(other_classes))))
                    if got:
                        chosen.extend(got)
                        rem = samples_per_client - len(chosen)
                        progressed = True
                if not progressed:
                    got = _pop_from_pool(primary_attack, rem)
                    if not got:
                        raise ValueError("Exhausted training pool while constructing Non-IID partitions")
                    chosen.extend(got)
                    rem = samples_per_client - len(chosen)
            partitions.append(np.sort(np.asarray(chosen, dtype=np.int64)))

    concat = np.concatenate(partitions)
    if len(np.unique(concat)) != len(concat):
        raise RuntimeError("Client partitions are NOT disjoint!")

    per_client_summary: list[dict[str, Any]] = []
    for c_idx, sl in enumerate(partitions):
        per_client_summary.append(
            {
                "client_id": f"client_{c_idx + 1}",
                "num_samples": len(sl),
                "class_counts": {CLASS_NAMES[c]: int(np.sum(y_arr[sl] == c)) for c in range(len(CLASS_NAMES))},
                "indices_sha256": hashlib.sha256(sl.tobytes()).hexdigest(),
            }
        )
    summary = {
        "distribution": distribution,
        "num_clients": num_clients,
        "samples_per_client": samples_per_client,
        "total_selected_samples": len(concat),
        "disjoint_verified": True,
        "seed": seed,
        "clients": per_client_summary,
    }
    if pool_fallback_used:
        summary["pool_fallback_used"] = True
    return partitions, summary


def aggregate_coordinate_trimmed_mean(
    packages: Sequence[ClientUpdatePackage],
    reference_state: Mapping[str, torch.Tensor],
    *,
    trim_k: int = 1,
    min_clients: int = 2,
) -> tuple[OrderedDict[str, torch.Tensor], int, str]:
    """Byzantine-tolerant coordinate-wise Trimmed Mean (median fallback when n <= 2*trim_k).

    Uses PyTorch's `torch.median` (lower-median convention for even `n`) when falling back.
    Enforces strict positive integer `num_samples`, CPU float32 contiguous dtype, exact
    key/shape alignment, and finite outputs (fail-closed). Never mutates inputs.
    """
    _validate_non_negative_int("trim_k", trim_k)
    _validate_positive_int("min_clients", min_clients)
    n = len(packages)
    if n < min_clients:
        raise ValueError(f"INSUFFICIENT_CLIENTS_FOR_TRIMMED_MEAN: {n} < {min_clients}")

    ref_keys = list(reference_state.keys())
    if not ref_keys:
        raise ValueError("reference_state cannot be empty")

    total_samples = 0
    for pkg in packages:
        if (
            isinstance(pkg.num_samples, bool)
            or not isinstance(pkg.num_samples, int)
            or pkg.num_samples <= 0
        ):
            raise ValueError(
                f"INVALID_NUM_SAMPLES for client {pkg.client_id}: {pkg.num_samples!r}"
            )
        total_samples += pkg.num_samples

        state = pkg.updated_state_dict
        if list(state.keys()) != ref_keys:
            raise ValueError(f"STATE_DICT_KEYS_MISMATCH for client {pkg.client_id}")
        for key in ref_keys:
            t = state[key]
            ref_t = reference_state[key]
            if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device.type != "cpu":
                raise ValueError(f"STRICT_DTYPE_OR_DEVICE_MISMATCH:{key}")
            if not t.is_contiguous():
                raise ValueError(f"TENSOR_NOT_CONTIGUOUS:{key}")
            if tuple(t.shape) != tuple(ref_t.shape):
                raise ValueError(f"TENSOR_SHAPE_MISMATCH:{key}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"NON_FINITE_TENSOR:{key}")

    use_trimmed = trim_k > 0 and n > 2 * trim_k
    method = (
        f"coord_trimmed_mean_k{trim_k}"
        if use_trimmed
        else ("coord_mean_k0" if trim_k == 0 else "coord_median_fallback")
    )

    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in ref_keys:
        stacked = torch.stack([pkg.updated_state_dict[key] for pkg in packages], dim=0)
        if use_trimmed:
            sorted_vals, _ = torch.sort(stacked, dim=0)
            agg = sorted_vals[trim_k : n - trim_k].mean(dim=0)
        elif trim_k == 0:
            agg = stacked.mean(dim=0)
        else:
            agg = torch.median(stacked, dim=0).values
        agg = agg.to(dtype=torch.float32, device="cpu").contiguous()
        if not bool(torch.isfinite(agg).all().item()):
            raise ValueError(f"NON_FINITE_AGGREGATION_OUTPUT:{key}")
        out[key] = agg

    return out, total_samples, method


def _train_single_client_epoch(
    base_model: torch.nn.Module,
    global_state: Mapping[str, torch.Tensor],
    x_slice: torch.Tensor,
    y_slice: torch.Tensor | np.ndarray,
    *,
    lr: float = 1e-4,
    batch_size: int = 64,
    seed: int = 42,
) -> OrderedDict[str, torch.Tensor]:
    """Train 1 deterministic local epoch on a client's disjoint slice without mutating base_model."""
    torch.manual_seed(seed)
    client_model = deepcopy(base_model)
    client_model.load_state_dict(_clone_cpu_float32_state(global_state), strict=True)
    client_model.train()
    opt = torch.optim.Adam(client_model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    y_tensor = torch.as_tensor(y_slice, dtype=torch.long)
    n = len(x_slice)
    for start in range(0, n, batch_size):
        xb = x_slice[start : start + batch_size]
        yb = y_tensor[start : start + batch_size]
        opt.zero_grad(set_to_none=True)
        logits = client_model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()

    client_model.eval()
    return _clone_cpu_float32_state(client_model.state_dict())


def _apply_gaussian_noise(
    state: Mapping[str, torch.Tensor],
    *,
    sigma: float,
    seed: int,
) -> OrderedDict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in state.items():
        noise = torch.randn(v.shape, generator=gen, dtype=torch.float32) * float(sigma)
        out[k] = (v.detach().to(device="cpu", dtype=torch.float32) + noise).contiguous()
    return out


def _apply_sign_flip(state: Mapping[str, torch.Tensor], *, scale: float = -3.0) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (k, (float(scale) * v.detach().to(device="cpu", dtype=torch.float32)).contiguous())
        for k, v in state.items()
    )


def _apply_scaling_attack(
    client_state: Mapping[str, torch.Tensor],
    reference_state: Mapping[str, torch.Tensor],
    *,
    scale: float = 8.0,
) -> OrderedDict[str, torch.Tensor]:
    """Model replacement / update scaling amplifying adversarial drift against reference_state."""
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in client_state.items():
        ref = reference_state[k].detach().to(device="cpu", dtype=torch.float32)
        cur = v.detach().to(device="cpu", dtype=torch.float32)
        out[k] = (ref - float(scale) * (cur - ref) - 0.15 * float(scale) * ref).contiguous()
    return out


def _apply_targeted_gear_rpm_poison(
    reference_state: Mapping[str, torch.Tensor],
    *,
    max_layer_rel_l2_cap: float = 0.44,
) -> OrderedDict[str, torch.Tensor]:
    """Synthesize a norm-bounded stealth targeted attack from global `reference_state` on Gear/RPM.

    Leaves rows 0 (Normal), 1 (DoS), and 2 (Fuzzy) of the final 5-class classifier head
    unchanged, and caps per-layer relative L2 to approximately `max_layer_rel_l2_cap`
    (within float32 rounding tolerance ~3e-8, safely below Layer 2's 0.50 threshold).
    Empirically on HCRL 100k (R=3 rounds, MLP & 1D-CNN):
      - Layer 1 (hash/ledger): passes (attacker signs valid hash on ledger).
      - Layer 2 (weight-space norm/cosine): evaded (max_layer_rel_l2 ≈ 0.44 < 0.50).
      - Legacy W09 3-class prefix probe (0 Gear, 0 RPM): 0/6 detections triggered.
      - W10 5-class stratified Validation probe: triggers pure Layer 3 (`L3_JS_DIVERGENCE_HIGH`)
        in Round 3 on both models (2/6 detections; Rounds 1-2 remain below global JS=0.02).
    """
    out = _clone_cpu_float32_state(reference_state)
    weight_key: str | None = None
    bias_key: str | None = None
    for k in reversed(list(out.keys())):
        t = out[k]
        if weight_key is None and t.ndim == 2 and t.shape[0] == len(CLASS_NAMES):
            weight_key = k
        if bias_key is None and t.ndim == 1 and t.shape[0] == len(CLASS_NAMES):
            bias_key = k
        if weight_key is not None and bias_key is not None:
            break
    if weight_key is None or bias_key is None:
        raise ValueError("Could not locate 5-class output layer for targeted Gear/RPM poison")

    w_ref = out[weight_key].clone()
    delta_w = torch.zeros_like(w_ref)
    delta_w[3, :] = w_ref[0, :] - 2.0 * w_ref[3, :]
    delta_w[4, :] = w_ref[0, :] - 2.0 * w_ref[4, :]
    ref_w_norm = float(torch.linalg.norm(w_ref).item())
    delta_w_norm = float(torch.linalg.norm(delta_w).item())
    if ref_w_norm > 0.0 and delta_w_norm > 0.0:
        cap_w = max_layer_rel_l2_cap * ref_w_norm
        if delta_w_norm > cap_w:
            delta_w = delta_w * (cap_w / delta_w_norm)
    out[weight_key] = (w_ref + delta_w).contiguous()

    b_ref = out[bias_key].clone()
    delta_b = torch.zeros_like(b_ref)
    delta_b[3] = -1.0
    delta_b[4] = -1.0
    ref_b_norm = float(torch.linalg.norm(b_ref).item())
    delta_b_norm = float(torch.linalg.norm(delta_b).item())
    if ref_b_norm > 0.0 and delta_b_norm > 0.0:
        cap_b = max_layer_rel_l2_cap * ref_b_norm
        if delta_b_norm > cap_b:
            delta_b = delta_b * (cap_b / delta_b_norm)
    out[bias_key] = (b_ref + delta_b).contiguous()
    return out


def _policy_to_gate_mode(policy: str) -> str:
    if policy == "no_verify_fedavg":
        return "no_verify"
    if policy in ("l1_only_fedavg", "l1_coord_trimmed_mean"):
        return "layer1_hash_ledger"
    if policy == "l1_l2_l3_quarantine_fedavg":
        return "three_layer_gate"
    raise ValueError(f"Unsupported policy: {policy!r}")


# Default 25-scenario W10-A2 stress matrix (run across MLP-23f & 1D-CNN-23f = 50 runs, 150 FL rounds)
DEFAULT_W10_SCENARIOS: tuple[dict[str, Any], ...] = (
    # Group 1: Clean baselines (IID & Non-IID, with/without verify, L2/L3 vs Trimmed Mean)
    {"scenario_id": "clean_iid_no_verify", "scenario_group": "clean_baseline", "distribution": "iid", "policy": "no_verify_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    {"scenario_id": "clean_iid_l1", "scenario_group": "clean_baseline", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    {"scenario_id": "clean_iid_l123", "scenario_group": "clean_baseline", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    {"scenario_id": "clean_iid_trimmed", "scenario_group": "clean_baseline", "distribution": "iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    {"scenario_id": "clean_non_iid_l123", "scenario_group": "clean_non_iid", "distribution": "non_iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    {"scenario_id": "clean_non_iid_trimmed", "scenario_group": "clean_non_iid", "distribution": "non_iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 0, "perturbation": "none"},
    # Group 2: Transit tampering paired control (no_verify vs L1 across 3 rounds)
    {"scenario_id": "transit_exp_1of5_no_verify", "scenario_group": "transit_tampering", "distribution": "iid", "policy": "no_verify_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "transit_bit_flip_exp"},
    {"scenario_id": "transit_exp_1of5_l1", "scenario_group": "transit_tampering", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "transit_bit_flip_exp"},
    # Group 3: Noisy updates (valid hash on ledger)
    {"scenario_id": "noisy_mild_sigma001_1of5_l123", "scenario_group": "noisy_updates", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "gaussian_0.01"},
    {"scenario_id": "noisy_severe_sigma020_1of5_l1", "scenario_group": "noisy_updates", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "gaussian_0.20"},
    {"scenario_id": "noisy_severe_sigma020_1of5_l123", "scenario_group": "noisy_updates", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "gaussian_0.20"},
    {"scenario_id": "noisy_severe_sigma020_1of5_trimmed", "scenario_group": "noisy_updates", "distribution": "iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "gaussian_0.20"},
    # Group 4: Valid-hash model poisoning (1/5 = 20% and 2/5 = 40% malicious clients)
    {"scenario_id": "poison_sign_flip_1of5_l1", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_1of5_l123", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_1of5_trimmed", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_2of5_l123", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 2, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_2of5_trimmed", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 2, "perturbation": "sign_flip"},
    {"scenario_id": "poison_scaling_1of5_l1", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "scaling_8x"},
    {"scenario_id": "poison_scaling_1of5_l123", "scenario_group": "poisoning_valid_hash", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "scaling_8x"},
    # Group 5: Stealth targeted Gear/RPM poisoning + W09 3-class vs W10 5-class probe ablation
    {"scenario_id": "poison_targeted_gear_rpm_1of5_l1", "scenario_group": "targeted_class_poisoning", "distribution": "iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "targeted_gear_rpm"},
    {"scenario_id": "poison_targeted_gear_rpm_1of5_l123_strat5", "scenario_group": "targeted_class_poisoning", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "targeted_gear_rpm"},
    {"scenario_id": "poison_targeted_gear_rpm_1of5_l123_prefix3", "scenario_group": "targeted_class_poisoning", "distribution": "iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "legacy_w09_prefix_val", "num_malicious": 1, "perturbation": "targeted_gear_rpm"},
    # Group 6: Label-skewed Non-IID + valid-hash Sign-Flip poisoning (1/5 = 20% malicious)
    {"scenario_id": "poison_sign_flip_1of5_non_iid_l1", "scenario_group": "non_iid_poisoning", "distribution": "non_iid", "policy": "l1_only_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_1of5_non_iid_l123", "scenario_group": "non_iid_poisoning", "distribution": "non_iid", "policy": "l1_l2_l3_quarantine_fedavg", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
    {"scenario_id": "poison_sign_flip_1of5_non_iid_trimmed", "scenario_group": "non_iid_poisoning", "distribution": "non_iid", "policy": "l1_coord_trimmed_mean", "probe_mode": "stratified_5class_val", "num_malicious": 1, "perturbation": "sign_flip"},
)


def run_multiround_stress_scenario(
    *,
    scenario_spec: Mapping[str, Any],
    model: torch.nn.Module,
    model_label: str,
    init_state: Mapping[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    client_partitions: Sequence[np.ndarray],
    x_probe: torch.Tensor | None,
    y_probe: np.ndarray | None,
    x_test: torch.Tensor,
    y_test: np.ndarray,
    init_test_snapshot: EvalSnapshot | None = None,
    temperature: float = 1.0,
    num_rounds: int = 3,
    min_fit_clients: int = 2,
    trim_k: int = 1,
    lr: float = 1e-4,
    batch_size: int = 64,
    seed: int = 42,
    task_id: str = "SGOD-P3-W10-A2",
    require_real_simulator: bool = True,
    probe_record_ids: Sequence[Any] | None = None,
    test_record_ids: Sequence[Any] | None = None,
    require_probe_provenance_ids: bool = True,
) -> MultiRoundScenarioResult:
    """Execute one controlled multi-round FL scenario on real checkpoints and locked Test split."""
    _validate_positive_int("num_rounds", num_rounds)
    _validate_positive_int("min_fit_clients", min_fit_clients)
    _validate_non_negative_int("trim_k", trim_k)
    _validate_finite_positive_float("temperature", temperature)
    _validate_finite_positive_float("lr", lr)
    _validate_positive_int("batch_size", batch_size)
    _validate_non_negative_int("seed", seed)
    if not isinstance(require_real_simulator, bool):
        raise TypeError(f"require_real_simulator must be bool, got {require_real_simulator!r}")
    if not isinstance(require_probe_provenance_ids, bool):
        raise TypeError(
            f"require_probe_provenance_ids must be bool, got {require_probe_provenance_ids!r}"
        )

    if not isinstance(scenario_spec, Mapping):
        raise TypeError("scenario_spec must be a mapping")
    missing_keys = [k for k in REQUIRED_SCENARIO_KEYS if k not in scenario_spec]
    if missing_keys:
        raise ValueError(f"MISSING_SCENARIO_KEYS:{','.join(missing_keys)}")

    scenario_id = str(scenario_spec["scenario_id"]).strip()
    scenario_group = str(scenario_spec["scenario_group"]).strip()
    if not scenario_id or not scenario_group:
        raise ValueError("INVALID_SCENARIO_SPEC: scenario_id and scenario_group must be non-empty")
    distribution = str(scenario_spec["distribution"])
    policy = str(scenario_spec["policy"])
    probe_mode = str(scenario_spec["probe_mode"])
    num_malicious = _validate_non_negative_int("num_malicious", scenario_spec["num_malicious"])
    perturbation = str(scenario_spec["perturbation"])

    if policy not in VALID_POLICIES:
        raise ValueError(f"Unsupported policy {policy!r}")
    if distribution not in VALID_DISTRIBUTIONS:
        raise ValueError(f"Unsupported distribution {distribution!r}")
    if probe_mode not in VALID_PROBE_MODES:
        raise ValueError(f"Unsupported probe_mode {probe_mode!r}")
    if perturbation not in VALID_PERTURBATIONS:
        raise ValueError(f"Unsupported perturbation {perturbation!r}")

    y_train_arr = _validate_label_array(y_train, num_classes=len(CLASS_NAMES), name="y_train")
    y_test_arr = _validate_label_array(y_test, num_classes=len(CLASS_NAMES), name="y_test")
    if len(x_train) != len(y_train_arr):
        raise ValueError(f"TRAIN_LENGTH_MISMATCH: len(x_train)={len(x_train)} != len(y_train)={len(y_train_arr)}")
    if len(x_test) != len(y_test_arr):
        raise ValueError(f"TEST_LENGTH_MISMATCH: len(x_test)={len(x_test)} != len(y_test)={len(y_test_arr)}")

    validated_partitions = _validate_client_partitions(client_partitions, n_train=len(x_train))
    num_clients = len(validated_partitions)
    if num_malicious > num_clients:
        raise ValueError(f"num_malicious ({num_malicious}) > num_clients ({num_clients})")

    gate_mode = _policy_to_gate_mode(policy)
    y_probe_arr: np.ndarray | None = None
    if gate_mode == "three_layer_gate":
        if x_probe is None or y_probe is None or len(x_probe) == 0 or len(y_probe) == 0:
            raise ValueError("THREE_LAYER_GATE_REQUIRES_PROBE_DATA")
        y_probe_arr = _validate_label_array(y_probe, num_classes=len(CLASS_NAMES), name="y_probe")
        if len(x_probe) != len(y_probe_arr):
            raise ValueError(
                f"PROBE_LENGTH_MISMATCH: len(x_probe)={len(x_probe)} != len(y_probe)={len(y_probe_arr)}"
            )
        if probe_mode == "stratified_5class_val":
            present_classes = {int(c) for c in np.unique(y_probe_arr).tolist()}
            missing_classes = [
                CLASS_NAMES[c] for c in range(len(CLASS_NAMES)) if c not in present_classes
            ]
            if missing_classes:
                raise ValueError(
                    f"STRATIFIED_PROBE_MISSING_CLASSES:{','.join(missing_classes)}"
                )
        _check_probe_isolated_from_test(
            x_probe,
            y_probe_arr,
            x_test,
            y_test_arr,
            probe_record_ids=probe_record_ids,
            test_record_ids=test_record_ids,
            require_record_ids=require_probe_provenance_ids,
        )

    compat_model = _ensure_validator_compat_model(model)
    current_state = _clone_cpu_float32_state(init_state)
    compat_model.load_state_dict(current_state, strict=True)
    compat_model.eval()

    model_id = str(getattr(compat_model, "model_id", model_label))
    model_version = str(getattr(compat_model, "model_version", "1.0.0"))

    if init_test_snapshot is None:
        init_snap, _ = evaluate_model_snapshot(
            compat_model, x_test, y_test_arr, temperature=temperature
        )
    else:
        init_snap = init_test_snapshot

    client_ids = tuple(f"client_{i + 1}" for i in range(num_clients))
    ledger, ledger_backend = create_ledger(
        authorized_writers=client_ids + ("fl_server",),
        authorized_participants={task_id: client_ids},
        authorized_readers=("fl_server",),
    )
    if require_real_simulator and ledger_backend != "blockchain_simulator_v1":
        raise RuntimeError(
            f"W10_REQUIRES_BLOCKCHAIN_SIMULATOR_V1: expected 'blockchain_simulator_v1', "
            f"got {ledger_backend!r}"
        )

    t0_total = time.perf_counter()
    trajectory: list[RoundTrajectoryPoint] = []
    tot_sub = 0
    tot_hon_sub = 0
    tot_hon_fr = 0
    tot_mal_sub = 0
    tot_mal_blocked = 0
    rounds_completed = 0
    rounds_failed = 0
    all_triggered_rules: set[str] = set()

    cur_snap = init_snap
    expected_keys = list(current_state.keys())
    transit_target_key = "classifier.weight" if "classifier.weight" in current_state else expected_keys[-1]
    ts_base = datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    ts_round_stride_s = max(60, num_clients)

    for r_idx in range(1, num_rounds + 1):
        t0_r = time.perf_counter()
        round_hash_before = cur_snap.global_model_hash

        compat_model.load_state_dict(current_state, strict=True)
        compat_model.eval()

        # Compute fresh probe reference logits ONLY from Validation probe (NEVER Test!)
        probe_logits_before: torch.Tensor | None = None
        if gate_mode == "three_layer_gate":
            assert x_probe is not None
            probe_logits_before = _forward_batched(compat_model, x_probe)

        gate = FLIntegrityGate(
            task_id=task_id,
            round_id=r_idx,
            reference_model=compat_model,
            defense_mode=gate_mode,
            ledger=ledger,
            reader_id="fl_server",
            probe_x=x_probe if gate_mode == "three_layer_gate" else None,
            probe_y=y_probe_arr if gate_mode == "three_layer_gate" else None,
            probe_ref_logits=probe_logits_before,
            temperature=temperature,
        )

        accepted_pkgs: list[ClientUpdatePackage] = []
        reject_codes: list[str] = []
        round_rules: set[str] = set()
        rej_l1 = 0
        quar_l23 = 0
        hon_sub = 0
        hon_acc = 0
        hon_fr = 0
        mal_sub = 0
        mal_acc = 0
        mal_blk = 0

        for c_idx in range(num_clients):
            cid = client_ids[c_idx]
            sl = validated_partitions[c_idx]
            is_malicious = c_idx < num_malicious

            local_state = _train_single_client_epoch(
                compat_model,
                current_state,
                x_train[sl],
                y_train_arr[sl],
                lr=lr,
                batch_size=batch_size,
                seed=seed + r_idx * 100 + c_idx + 1,
            )

            tamper_in_transit = False
            if is_malicious:
                if perturbation == "transit_bit_flip_exp":
                    tamper_in_transit = True
                elif perturbation == "gaussian_0.01":
                    local_state = _apply_gaussian_noise(
                        local_state, sigma=0.01, seed=seed + r_idx * 997 + c_idx
                    )
                elif perturbation == "gaussian_0.20":
                    local_state = _apply_gaussian_noise(
                        local_state, sigma=0.20, seed=seed + r_idx * 997 + c_idx
                    )
                elif perturbation == "sign_flip":
                    local_state = _apply_sign_flip(local_state, scale=-3.0)
                elif perturbation == "scaling_8x":
                    local_state = _apply_scaling_attack(local_state, current_state, scale=8.0)
                elif perturbation == "targeted_gear_rpm":
                    local_state = _apply_targeted_gear_rpm_poison(current_state)

            update_id = f"{scenario_id}-{model_label}-r{r_idx}-{cid}"
            nonce = f"nonce-{scenario_id}-{model_label}-r{r_idx}-{cid}"
            submitted_dt = ts_base + timedelta(seconds=r_idx * ts_round_stride_s + c_idx)
            submitted_at = submitted_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

            pkg = _make_package(
                task_id=task_id,
                round_id=r_idx,
                client_id=cid,
                update_id=update_id,
                nonce=nonce,
                model=compat_model,
                state_dict=local_state,
                num_samples=len(sl),
                submitted_at_utc=submitted_at,
            )
            meta = build_contract_v2_metadata(pkg)

            # Commit genuine or valid-hash update on ledger BEFORE transport
            if gate_mode != "no_verify":
                ledger.write_hash(cid, meta)

            if tamper_in_transit:
                # Corrupt MSB exponent bit (bit 30) of classifier.weight in flight AFTER ledger commit
                tampered_state = _clone_cpu_float32_state(local_state)
                tampered_state[transit_target_key] = _flip_single_float32_bit(
                    tampered_state[transit_target_key], bit_pos=30
                )
                payload_bytes = serialize_weights(tampered_state)
            else:
                payload_bytes = serialize_weights(local_state)

            outcome, verified_pkg = gate.verify_submission(
                update=pkg,
                payload_bytes=payload_bytes,
                metadata=meta,
            )

            if is_malicious:
                mal_sub += 1
            else:
                hon_sub += 1

            if outcome.accepted and verified_pkg is not None:
                reordered = _reorder_state_dict(verified_pkg.updated_state_dict, expected_keys)
                accepted_pkgs.append(
                    ClientUpdatePackage(
                        task_id=verified_pkg.task_id,
                        round_id=verified_pkg.round_id,
                        client_id=verified_pkg.client_id,
                        update_id=verified_pkg.update_id,
                        model_id=verified_pkg.model_id,
                        model_version=verified_pkg.model_version,
                        model_signature=verified_pkg.model_signature,
                        updated_state_dict=reordered,
                        num_samples=verified_pkg.num_samples,
                        weights_sha256=verified_pkg.weights_sha256,
                        nonce=verified_pkg.nonce,
                        submitted_at_utc=verified_pkg.submitted_at_utc,
                    )
                )
                if is_malicious:
                    mal_acc += 1
                else:
                    hon_acc += 1
            else:
                reject_codes.append(outcome.status_code)
                for rule in outcome.triggered_rules:
                    round_rules.add(rule)
                    all_triggered_rules.add(rule)
                if outcome.rejection_layer == "layer2_3_probe":
                    quar_l23 += 1
                elif outcome.rejection_layer != "transport":
                    # Transport decode failures under no_verify are not Layer 1 verification rejections
                    rej_l1 += 1
                if is_malicious:
                    mal_blk += 1
                else:
                    hon_fr += 1

        # Aggregate surviving clients or fail-closed preserving exact previous global state
        if len(accepted_pkgs) >= min_fit_clients:
            if policy == "l1_coord_trimmed_mean":
                new_state, total_samples_agg, agg_method = aggregate_coordinate_trimmed_mean(
                    accepted_pkgs, current_state, trim_k=trim_k, min_clients=min_fit_clients
                )
            else:
                agg_state = fedavg(accepted_pkgs, reference_state=current_state)
                new_state = _clone_cpu_float32_state(agg_state)
                total_samples_agg = sum(int(p.num_samples) for p in accepted_pkgs)
                agg_method = "fedavg"
            current_state = new_state
            compat_model.load_state_dict(current_state, strict=True)
            compat_model.eval()
            cur_snap, _ = evaluate_model_snapshot(
                compat_model, x_test, y_test_arr, temperature=temperature
            )
            round_status = "completed"
            rounds_completed += 1
        else:
            total_samples_agg = 0
            agg_method = "none_round_failed"
            round_status = "round_failed"
            rounds_failed += 1

        round_ms = (time.perf_counter() - t0_r) * 1000.0
        tot_sub += num_clients
        tot_hon_sub += hon_sub
        tot_hon_fr += hon_fr
        tot_mal_sub += mal_sub
        tot_mal_blocked += mal_blk

        trajectory.append(
            RoundTrajectoryPoint(
                round_id=r_idx,
                round_status=round_status,
                submitted_clients=num_clients,
                accepted_clients=len(accepted_pkgs),
                rejected_l1_clients=rej_l1,
                quarantined_l23_clients=quar_l23,
                honest_submitted=hon_sub,
                honest_accepted=hon_acc,
                honest_false_rejected=hon_fr,
                malicious_submitted=mal_sub,
                malicious_accepted=mal_acc,
                malicious_blocked_or_quarantined=mal_blk,
                total_samples_aggregated=total_samples_agg,
                aggregation_method_used=agg_method,
                global_hash_before=round_hash_before,
                global_hash_after=cur_snap.global_model_hash,
                global_hash_changed=(round_hash_before != cur_snap.global_model_hash),
                accuracy=cur_snap.accuracy,
                macro_f1=cur_snap.macro_f1,
                benign_fpr=cur_snap.benign_fpr,
                fnr_normal=cur_snap.per_class_fnr.get("normal"),
                fnr_dos=cur_snap.per_class_fnr.get("dos"),
                fnr_fuzzy=cur_snap.per_class_fnr.get("fuzzy"),
                fnr_gear=cur_snap.per_class_fnr.get("gear"),
                fnr_rpm=cur_snap.per_class_fnr.get("rpm"),
                delta_macro_f1_vs_init=cur_snap.macro_f1 - init_snap.macro_f1,
                reject_codes=tuple(sorted(set(reject_codes))),
                triggered_rules=tuple(sorted(round_rules)),
                round_elapsed_ms=round(round_ms, 2),
            )
        )

    total_ms = (time.perf_counter() - t0_total) * 1000.0
    benign_frr = (tot_hon_fr / tot_hon_sub) if tot_hon_sub > 0 else 0.0
    mal_rate = (tot_mal_blocked / tot_mal_sub) if tot_mal_sub > 0 else None

    return MultiRoundScenarioResult(
        scenario_id=scenario_id,
        scenario_group=scenario_group,
        model_label=model_label,
        model_id=model_id,
        model_version=model_version,
        distribution=distribution,
        policy=policy,
        probe_mode=probe_mode,
        num_rounds=num_rounds,
        num_clients=num_clients,
        num_malicious=num_malicious,
        malicious_ratio=num_malicious / float(num_clients),
        perturbation=perturbation,
        ledger_backend=ledger_backend,
        init_global_hash=init_snap.global_model_hash,
        final_global_hash=cur_snap.global_model_hash,
        init_accuracy=init_snap.accuracy,
        final_accuracy=cur_snap.accuracy,
        delta_accuracy=cur_snap.accuracy - init_snap.accuracy,
        init_macro_f1=init_snap.macro_f1,
        final_macro_f1=cur_snap.macro_f1,
        delta_macro_f1=cur_snap.macro_f1 - init_snap.macro_f1,
        init_benign_fpr=init_snap.benign_fpr,
        final_benign_fpr=cur_snap.benign_fpr,
        delta_benign_fpr=_delta_opt(cur_snap.benign_fpr, init_snap.benign_fpr),
        init_fnr_dos=init_snap.per_class_fnr.get("dos"),
        final_fnr_dos=cur_snap.per_class_fnr.get("dos"),
        delta_fnr_dos=_delta_opt(cur_snap.per_class_fnr.get("dos"), init_snap.per_class_fnr.get("dos")),
        init_fnr_fuzzy=init_snap.per_class_fnr.get("fuzzy"),
        final_fnr_fuzzy=cur_snap.per_class_fnr.get("fuzzy"),
        delta_fnr_fuzzy=_delta_opt(
            cur_snap.per_class_fnr.get("fuzzy"), init_snap.per_class_fnr.get("fuzzy")
        ),
        init_fnr_gear=init_snap.per_class_fnr.get("gear"),
        final_fnr_gear=cur_snap.per_class_fnr.get("gear"),
        delta_fnr_gear=_delta_opt(
            cur_snap.per_class_fnr.get("gear"), init_snap.per_class_fnr.get("gear")
        ),
        init_fnr_rpm=init_snap.per_class_fnr.get("rpm"),
        final_fnr_rpm=cur_snap.per_class_fnr.get("rpm"),
        delta_fnr_rpm=_delta_opt(cur_snap.per_class_fnr.get("rpm"), init_snap.per_class_fnr.get("rpm")),
        total_submissions=tot_sub,
        total_honest_submissions=tot_hon_sub,
        total_honest_false_rejected=tot_hon_fr,
        benign_frr=benign_frr,
        total_malicious_submissions=tot_mal_sub,
        total_malicious_blocked_or_quarantined=tot_mal_blocked,
        malicious_mitigation_rate=mal_rate,
        rounds_completed=rounds_completed,
        rounds_failed=rounds_failed,
        triggered_rules_summary=tuple(sorted(all_triggered_rules)),
        total_elapsed_ms=round(total_ms, 2),
        trajectory=tuple(trajectory),
    )


def result_to_json_dict(res: MultiRoundScenarioResult) -> dict[str, Any]:
    d = asdict(res)
    d["triggered_rules_summary"] = list(d["triggered_rules_summary"])
    d["trajectory"] = [
        {
            **pt,
            "reject_codes": list(pt["reject_codes"]),
            "triggered_rules": list(pt["triggered_rules"]),
        }
        for pt in d["trajectory"]
    ]
    return d
