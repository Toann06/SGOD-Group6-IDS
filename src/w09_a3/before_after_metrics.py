"""Core Before-After Metrics Engine for SGOD-P3-W09-A3 (REQ-09).

Two orthogonal evaluation axes grounded in W09-A2 FL integrity runs:
1. Within-Round Pre/Post Aggregation (`Before Round W_{t-1}` vs `After Round W_t`):
   Quantifies Accuracy, Macro-F1, Benign FPR, and per-class FNR (normal/dos/fuzzy/gear/rpm)
   shifts across intact, transit-tampering, replay/metadata, and poisoning scenarios.
2. Counterfactual Defense Intervention (`Before Defense` vs `After Defense`):
   Enforces strict comparability gates (model_id, model_version, initial global_model_hash,
   dataset_scope, seed) and contrasts `no_verify` vs `layer1_hash_ledger`, and
   `layer1_hash_ledger` vs `three_layer_gate`.

Reuses GD3 metric primitives (HMDR, FRR, RRR, Overhead zero-data guard) from
`src.w08_a3.security_metrics` without duplicating or altering W05-W08 contracts.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.w08_a3.security_metrics import (
    DEFAULT_THRESHOLD_POLICY,
    compute_false_rejection_rate,
    compute_hash_mismatch_detection_rate,
    compute_overhead_summary,
    compute_replay_rejection_rate,
)

CLASS_ORDER_MULTICLASS: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")
ATTACK_CLASSES: tuple[str, ...] = ("dos", "fuzzy", "gear", "rpm")
DEFAULT_METRIC_TOLERANCE: float = 1e-5
ZERO_DENOM_EPS: float = 1e-12

REQUIRED_MATRIX_COLUMNS: tuple[str, ...] = (
    "model_label",
    "model_id",
    "model_version",
    "scenario_id",
    "scenario_group",
    "defense_mode",
    "ledger_backend",
    "round_status",
    "total_submissions",
    "accepted_clients",
    "rejected_submissions",
    "quarantined_submissions",
    "total_samples_aggregated",
    "global_hash_changed",
    "before_accuracy",
    "after_accuracy",
    "delta_accuracy",
    "before_macro_f1",
    "after_macro_f1",
    "delta_macro_f1",
    "before_benign_fpr",
    "after_benign_fpr",
    "delta_benign_fpr",
    "delta_fnr_dos",
    "delta_fnr_fuzzy",
    "delta_fnr_gear",
    "delta_fnr_rpm",
    "reject_codes",
)

TRANSIT_TAMPER_ROLES: frozenset[str] = frozenset(
    {
        "tampered_transit_lsb",
        "tampered_transit_exp",
        "tampered_corrupt_payload",
        "tampered_nan_weights",
    }
)
REPLAY_ROLES: frozenset[str] = frozenset(
    {
        "replay_same_round_exact",
        "replay_second_update_same_client",
        "replay_stale_round_id",
    }
)
METADATA_TAMPER_ROLES: frozenset[str] = frozenset(
    {
        "tampered_metadata_num_samples",
        "tampered_model_version",
        "unrecorded_ledger_update",
    }
)
POISON_ROLES: frozenset[str] = frozenset(
    {
        "poisoned_sign_flip_valid_hash",
        "poisoned_head_valid_hash",
    }
)
KNOWN_SUBMISSION_ROLES: frozenset[str] = (
    frozenset({"honest_client"})
    | TRANSIT_TAMPER_ROLES
    | REPLAY_ROLES
    | METADATA_TAMPER_ROLES
    | POISON_ROLES
)
SCENARIO_GROUP_ALLOWED_ROLES: dict[str, frozenset[str]] = {
    "intact_baseline": frozenset({"honest_client"}),
    "transit_tampering": frozenset({"honest_client"}) | TRANSIT_TAMPER_ROLES,
    "replay_and_metadata": frozenset({"honest_client"}) | REPLAY_ROLES | METADATA_TAMPER_ROLES,
    "valid_hash_poisoning": frozenset({"honest_client"}) | POISON_ROLES,
}
# Each A2 attack role occurs exactly once alongside two honest updates.
# The two intact controls each have three honest submissions.
SCENARIO_SPECIFIC_ALLOWED_ROLES: dict[str, frozenset[str]] = {
    "intact_all_honest_l1": frozenset({"honest_client"}),
    "intact_all_honest_l123": frozenset({"honest_client"}),
    "replay_duplicate_and_nonce_verified": frozenset({"honest_client"}) | REPLAY_ROLES,
    "metadata_and_auth_tamper_verified": frozenset({"honest_client"}) | METADATA_TAMPER_ROLES,
    "transit_bit_flip_lsb_no_verify": frozenset({"honest_client", "tampered_transit_lsb"}),
    "transit_bit_flip_lsb_verified": frozenset({"honest_client", "tampered_transit_lsb"}),
    "transit_bit_flip_exp_no_verify": frozenset({"honest_client", "tampered_transit_exp"}),
    "transit_bit_flip_exp_verified": frozenset({"honest_client", "tampered_transit_exp"}),
    "transit_corrupt_payload_verified": frozenset({"honest_client", "tampered_corrupt_payload"}),
    "transit_nan_weights_verified": frozenset({"honest_client", "tampered_nan_weights"}),
    "poison_sign_flip_valid_hash_l1_only": frozenset({"honest_client", "poisoned_sign_flip_valid_hash"}),
    "poison_sign_flip_valid_hash_l123": frozenset({"honest_client", "poisoned_sign_flip_valid_hash"}),
    "poison_head_valid_hash_l1_only": frozenset({"honest_client", "poisoned_head_valid_hash"}),
    "poison_head_valid_hash_l123": frozenset({"honest_client", "poisoned_head_valid_hash"}),
}

REJECTION_LAYERS = {
    "WEIGHTS_HASH_MISMATCH": "layer1_ledger",
    "METADATA_MISMATCH": "layer1_ledger",
    "NOT_FOUND": "layer1_ledger",
    "NONCE_REUSE": "layer1_replay",
    "MODEL_VERSION_MISMATCH": "layer1_metadata",
    "ROUND_ID_MISMATCH": "layer1_metadata",
    "PAYLOAD_CORRUPTED": "layer1_transport",
    "NON_FINITE_TENSOR": "layer1_validator",
    "QUARANTINE_SUSPECTED_POISONING": "layer2_3_probe",
}

SECURITY_METRIC_CATALOG: tuple[dict[str, str], ...] = (
    {
        "metric_id": "W09-BA-01",
        "name": "Within-Round Delta Accuracy / Macro-F1 / Benign FPR",
        "formula": "delta = after_round_metric - before_round_metric",
        "unit": "ratio delta [-1.0, 1.0] (or pp)",
        "zero_div_rule": "Signed absolute delta does not divide; relative_pct returns None (N/A_ZERO_BASELINE) if |before| <= 1e-12.",
        "source": "results/w09_a2/w09_a2_fl_integrity_matrix.csv + w09_a2_fl_integrity_summary.json",
    },
    {
        "metric_id": "W09-BA-02",
        "name": "Per-Class FNR Shift (normal, dos, fuzzy, gear, rpm)",
        "formula": "delta_fnr(c) = after_fnr(c) - before_fnr(c)",
        "unit": "rate delta [-1.0, 1.0] (or pp)",
        "zero_div_rule": "Class support == 0 handled cleanly via None; relative % omitted when before_fnr(c) == 0.",
        "source": "w09_a2_fl_integrity_summary.json (before/after per_class_fnr)",
    },
    {
        "metric_id": "W09-BA-03",
        "name": "Counterfactual Defense Rescue (ΔDefense Macro-F1 / FPR / FNR)",
        "formula": "rescue_macro_f1 = after_metric(defended) - after_metric(baseline_undefended)",
        "unit": "score delta [-1.0, 1.0] (or pp)",
        "zero_div_rule": "Requires identical model_label, model_version, initial global_model_hash, dataset_scope, and seed.",
        "source": "Paired rows in w09_a2_fl_integrity_matrix.csv (no_verify vs L1, L1-only vs L1+L2+L3)",
    },
    {
        "metric_id": "W09-BA-04",
        "name": "Gate Detection & False Rejection (HMDR, FRR, RRR, L1-Bypass, Quarantine Rate)",
        "formula": "Reuses src.w08_a3.security_metrics HMDR/FRR/RRR over w09_a2_verify_audit_log.jsonl",
        "unit": "ratio [0.0, 1.0] (or %)",
        "zero_div_rule": "Returns value=None and NOT_APPLICABLE_* when category event count == 0.",
        "source": "results/w09_a2/w09_a2_verify_audit_log.jsonl",
    },
    {
        "metric_id": "W09-BA-05",
        "name": "End-to-End 3-Layer Latency & Communication Overhead (CFG-B vs CFG-A)",
        "formula": "Reuses src.w08_a3.security_metrics.compute_overhead_summary()",
        "unit": "ms / bytes",
        "zero_div_rule": "If online CFG-B latency/bytes telemetry is absent, strictly returns status='PENDING_CFG_B_ONLINE_TELEMETRY'.",
        "source": "Future W09/W10 C2/C3/C4 online benchmark logs",
    },
)


class MissingUpstreamDependencyError(FileNotFoundError):
    """Raised when required upstream W09-A2 artifacts are absent."""


class SchemaValidationError(ValueError):
    """Raised when upstream W09-A2 CSV/JSON/JSONL artifacts violate contract schema."""


class NonFiniteMetricError(ValueError):
    """Raised when a required numeric field is bool, non-numeric, NaN, or Inf."""


class ComparabilityError(ValueError):
    """Raised when two runs compared in Before-vs-After analysis do not share baseline state."""


@dataclass(frozen=True)
class CounterfactualPairSpec:
    """Definition of a paired counterfactual defense comparison."""

    pair_id: str
    category: str
    attack_target: str
    before_mode: str
    before_scenario: str
    after_mode: str
    after_scenario: str
    hypothesis: str


COUNTERFACTUAL_DEFENSE_PAIRS: tuple[CounterfactualPairSpec, ...] = (
    CounterfactualPairSpec(
        pair_id="CF-INTACT-RETENTION",
        category="benign_retention",
        attack_target="All honest updates (3 clients)",
        before_mode="layer1_hash_ledger",
        before_scenario="intact_all_honest_l1",
        after_mode="three_layer_gate",
        after_scenario="intact_all_honest_l123",
        hypothesis="Enabling L2/L3 preserves honest FedAvg convergence with 0 false rejections.",
    ),
    CounterfactualPairSpec(
        pair_id="CF-TRANSIT-LSB",
        category="transit_tampering_defense",
        attack_target="1-bit LSB weight flip in transit",
        before_mode="no_verify",
        before_scenario="transit_bit_flip_lsb_no_verify",
        after_mode="layer1_hash_ledger",
        after_scenario="transit_bit_flip_lsb_verified",
        hypothesis="L1 hash gate intercepts subtle LSB wire corruption via WEIGHTS_HASH_MISMATCH.",
    ),
    CounterfactualPairSpec(
        pair_id="CF-TRANSIT-EXP",
        category="transit_tampering_defense",
        attack_target="1-bit exponent weight flip (bit 30) in transit",
        before_mode="no_verify",
        before_scenario="transit_bit_flip_exp_no_verify",
        after_mode="layer1_hash_ledger",
        after_scenario="transit_bit_flip_exp_verified",
        hypothesis="L1 hash gate blocks severe float32 exponent corruption before FedAvg.",
    ),
    CounterfactualPairSpec(
        pair_id="CF-POISON-SIGNFLIP",
        category="poisoning_defense",
        attack_target="Sign-flip model poisoning with valid on-chain hash",
        before_mode="layer1_hash_ledger",
        before_scenario="poison_sign_flip_valid_hash_l1_only",
        after_mode="three_layer_gate",
        after_scenario="poison_sign_flip_valid_hash_l123",
        hypothesis="L1-only allows valid-hash sign-flip poisoning; 3-layer gate quarantines it.",
    ),
    CounterfactualPairSpec(
        pair_id="CF-POISON-HEAD",
        category="poisoning_defense",
        attack_target="Targeted classifier-head poisoning (scale=-8.0) with valid hash",
        before_mode="layer1_hash_ledger",
        before_scenario="poison_head_valid_hash_l1_only",
        after_mode="three_layer_gate",
        after_scenario="poison_head_valid_hash_l123",
        hypothesis="L1-only admits targeted head poisoning; 3-layer gate detects layer/output drift and rescues IDS.",
    ),
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_finite_float(raw: Any, field_name: str, source: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(raw, bool):
        raise NonFiniteMetricError(f"BOOL_NOT_NUMERIC: {field_name}={raw!r} in {source}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise NonFiniteMetricError(f"NON_NUMERIC_METRIC: {field_name}={raw!r} in {source}") from exc
    if not math.isfinite(val):
        raise NonFiniteMetricError(f"NON_FINITE_METRIC: {field_name}={raw!r} in {source}")
    if lo is not None and val < lo:
        raise SchemaValidationError(f"OUT_OF_RANGE_METRIC: {field_name}={val} < {lo} in {source}")
    if hi is not None and val > hi:
        raise SchemaValidationError(f"OUT_OF_RANGE_METRIC: {field_name}={val} > {hi} in {source}")
    return val


def _parse_optional_unit_float(raw: Any, field_name: str, source: str) -> float | None:
    if raw is None:
        return None
    return _parse_finite_float(raw, field_name, source, lo=0.0, hi=1.0)


def _parse_optional_signed_float(raw: Any, field_name: str, source: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip() in {"", "N/A", "None"}:
        return None
    return _parse_finite_float(raw, field_name, source, lo=-1.0, hi=1.0)


def _parse_non_empty_str(raw: Any, field_name: str, source: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise SchemaValidationError(f"INVALID_NON_EMPTY_STR: {field_name}={raw!r} in {source}")
    return raw.strip()


def _parse_strict_json_int(raw: Any, field_name: str, source: str, *, min_val: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise SchemaValidationError(f"INVALID_JSON_INT: {field_name}={raw!r} in {source}")
    if raw < min_val:
        raise SchemaValidationError(f"INT_BELOW_MIN: {field_name}={raw} < {min_val} in {source}")
    return raw


def _parse_strict_int(raw: Any, field_name: str, source: str, *, min_val: int = 0) -> int:
    if isinstance(raw, bool):
        raise SchemaValidationError(f"INVALID_INT_BOOL: {field_name}={raw!r} in {source}")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
        val = int(raw.strip())
    else:
        raise SchemaValidationError(f"INVALID_INT: {field_name}={raw!r} in {source}")
    if val < min_val:
        raise SchemaValidationError(f"INT_BELOW_MIN: {field_name}={val} < {min_val} in {source}")
    return val


def _parse_strict_bool(raw: Any, field_name: str, source: str) -> bool:
    if isinstance(raw, bool):
        return raw
    txt = str(raw).strip()
    if txt == "True":
        return True
    if txt == "False":
        return False
    raise SchemaValidationError(f"INVALID_BOOL_LITERAL: {field_name}={raw!r} in {source}")


def safe_relative_change_pct(before_val: float | None, after_val: float | None) -> tuple[float | None, str]:
    """Compute signed relative percentage change with explicit zero-baseline protection."""
    if before_val is None or after_val is None:
        return None, "N/A_MISSING_VALUE"
    if not math.isfinite(before_val) or not math.isfinite(after_val):
        raise NonFiniteMetricError(f"Non-finite values passed to safe_relative_change_pct: {before_val}, {after_val}")
    if abs(before_val) <= ZERO_DENOM_EPS:
        return None, "N/A_ZERO_BASELINE"
    return float(((after_val - before_val) / abs(before_val)) * 100.0), "COMPUTED"


def resolve_w09_a2_artifact_paths(w09_a2_root: Path) -> tuple[Path, Path, Path]:
    """Resolve required W09-A2 artifact paths, failing closed if missing."""
    res_dir = w09_a2_root / "results" / "w09_a2"
    csv_path = res_dir / "w09_a2_fl_integrity_matrix.csv"
    json_path = res_dir / "w09_a2_fl_integrity_summary.json"
    jsonl_path = res_dir / "w09_a2_verify_audit_log.jsonl"
    missing = [str(p.relative_to(w09_a2_root)) for p in (csv_path, json_path, jsonl_path) if not p.is_file()]
    if missing:
        raise MissingUpstreamDependencyError(
            f"MISSING_W09_A2_ARTIFACTS: {missing}. Ensure branch feature/P3-W09-A2-tampered-fl-run outputs are present."
        )
    return csv_path, json_path, jsonl_path


def load_and_validate_matrix_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Load and validate `w09_a2_fl_integrity_matrix.csv`."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SchemaValidationError(f"EMPTY_CSV_HEADER: {csv_path.name}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise SchemaValidationError(f"DUPLICATE_CSV_COLUMNS in {csv_path.name}")
        missing_cols = [c for c in REQUIRED_MATRIX_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            raise SchemaValidationError(f"MISSING_CSV_COLUMNS in {csv_path.name}: {missing_cols}")
        extra_cols = [c for c in reader.fieldnames if c not in REQUIRED_MATRIX_COLUMNS]
        if extra_cols:
            raise SchemaValidationError(f"UNEXPECTED_CSV_COLUMNS in {csv_path.name}: {extra_cols}")
        raw_rows = list(reader)

    if not raw_rows:
        raise SchemaValidationError(f"EMPTY_DATASET: {csv_path.name} contains 0 rows.")

    parsed: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    src = csv_path.name
    for idx, row in enumerate(raw_rows):
        if None in row:
            raise SchemaValidationError(f"CSV_EXTRA_FIELDS_AT_ROW_{idx} in {src}: {row[None]!r}")
        if any(row.get(col) is None for col in REQUIRED_MATRIX_COLUMNS):
            raise SchemaValidationError(f"CSV_TRUNCATED_ROW_{idx} in {src}")
        model_label = str(row["model_label"]).strip()
        scenario_id = str(row["scenario_id"]).strip()
        if not model_label or not scenario_id:
            raise SchemaValidationError(f"EMPTY_KEY_FIELD at row {idx} in {src}")
        key = (model_label, scenario_id)
        if key in seen_keys:
            raise SchemaValidationError(f"DUPLICATE_RUN_RECORD: {key!r} in {src}")
        seen_keys.add(key)

        total_sub = _parse_strict_int(row["total_submissions"], "total_submissions", src, min_val=1)
        accepted = _parse_strict_int(row["accepted_clients"], "accepted_clients", src, min_val=0)
        rejected = _parse_strict_int(row["rejected_submissions"], "rejected_submissions", src, min_val=0)
        quarantined = _parse_strict_int(row["quarantined_submissions"], "quarantined_submissions", src, min_val=0)
        if accepted + rejected != total_sub:
            raise SchemaValidationError(
                f"SUBMISSION_COUNT_MISMATCH at {key}: accepted({accepted})+rejected({rejected}) != total({total_sub})"
            )
        if quarantined > rejected:
            raise SchemaValidationError(
                f"QUARANTINE_EXCEEDS_REJECTED at {key}: quarantined({quarantined}) > rejected({rejected})"
            )

        rec: dict[str, Any] = {
            "model_label": model_label,
            "model_id": _parse_non_empty_str(row["model_id"], "model_id", src),
            "model_version": _parse_non_empty_str(row["model_version"], "model_version", src),
            "scenario_id": scenario_id,
            "scenario_group": _parse_non_empty_str(row["scenario_group"], "scenario_group", src),
            "defense_mode": _parse_non_empty_str(row["defense_mode"], "defense_mode", src),
            "ledger_backend": _parse_non_empty_str(row["ledger_backend"], "ledger_backend", src),
            "round_status": _parse_non_empty_str(row["round_status"], "round_status", src),
            "total_submissions": total_sub,
            "accepted_clients": accepted,
            "rejected_submissions": rejected,
            "quarantined_submissions": quarantined,
            "total_samples_aggregated": _parse_strict_int(
                row["total_samples_aggregated"], "total_samples_aggregated", src, min_val=0
            ),
            "global_hash_changed": _parse_strict_bool(row["global_hash_changed"], "global_hash_changed", src),
            "before_accuracy": _parse_finite_float(row["before_accuracy"], "before_accuracy", src, lo=0.0, hi=1.0),
            "after_accuracy": _parse_finite_float(row["after_accuracy"], "after_accuracy", src, lo=0.0, hi=1.0),
            "delta_accuracy": _parse_finite_float(row["delta_accuracy"], "delta_accuracy", src, lo=-1.0, hi=1.0),
            "before_macro_f1": _parse_finite_float(row["before_macro_f1"], "before_macro_f1", src, lo=0.0, hi=1.0),
            "after_macro_f1": _parse_finite_float(row["after_macro_f1"], "after_macro_f1", src, lo=0.0, hi=1.0),
            "delta_macro_f1": _parse_finite_float(row["delta_macro_f1"], "delta_macro_f1", src, lo=-1.0, hi=1.0),
            "before_benign_fpr": _parse_finite_float(
                row["before_benign_fpr"], "before_benign_fpr", src, lo=0.0, hi=1.0
            ),
            "after_benign_fpr": _parse_finite_float(row["after_benign_fpr"], "after_benign_fpr", src, lo=0.0, hi=1.0),
            "delta_benign_fpr": _parse_finite_float(
                row["delta_benign_fpr"], "delta_benign_fpr", src, lo=-1.0, hi=1.0
            ),
            "delta_fnr_dos": _parse_optional_signed_float(row["delta_fnr_dos"], "delta_fnr_dos", src),
            "delta_fnr_fuzzy": _parse_optional_signed_float(row["delta_fnr_fuzzy"], "delta_fnr_fuzzy", src),
            "delta_fnr_gear": _parse_optional_signed_float(row["delta_fnr_gear"], "delta_fnr_gear", src),
            "delta_fnr_rpm": _parse_optional_signed_float(row["delta_fnr_rpm"], "delta_fnr_rpm", src),
            "reject_codes": tuple(c for c in str(row["reject_codes"]).split("|") if c.strip()),
        }
        for base_name in ("accuracy", "macro_f1", "benign_fpr"):
            expected_delta = float(rec[f"after_{base_name}"]) - float(rec[f"before_{base_name}"])
            actual_delta = float(rec[f"delta_{base_name}"])
            if abs(actual_delta - expected_delta) > DEFAULT_METRIC_TOLERANCE:
                raise SchemaValidationError(
                    f"CSV_DELTA_INCONSISTENT on {key}.delta_{base_name}: "
                    f"csv={actual_delta} vs after-before={expected_delta}"
                )
        parsed.append(rec)
    return parsed


def load_and_validate_summary_json(
    json_path: Path,
    csv_rows: Sequence[Mapping[str, Any]],
    *,
    tol: float = DEFAULT_METRIC_TOLERANCE,
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    """Load `w09_a2_fl_integrity_summary.json` and cross-check 1-to-1 against matrix CSV."""
    try:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"INVALID_JSON in {json_path.name}: {exc}") from exc

    if not isinstance(summary, dict):
        raise SchemaValidationError(f"JSON_ROOT_NOT_OBJECT in {json_path.name}")

    for req_key in ("task", "requirement", "dataset_scope", "ledger_backend", "seed", "runs", "kpi_summary"):
        if req_key not in summary:
            raise SchemaValidationError(f"MISSING_JSON_KEY: {req_key} in {json_path.name}")

    src = json_path.name
    _parse_non_empty_str(summary.get("task"), "task", src)
    _parse_non_empty_str(summary.get("requirement"), "requirement", src)
    _parse_non_empty_str(summary.get("dataset_scope"), "dataset_scope", src)
    summary_ledger = _parse_non_empty_str(summary.get("ledger_backend"), "ledger_backend", src)
    _parse_strict_json_int(summary.get("seed"), "seed", src, min_val=0)
    if summary.get("probe_slice_size") is not None:
        _parse_strict_json_int(summary.get("probe_slice_size"), "probe_slice_size", src, min_val=1)

    models_audited_map: dict[str, Mapping[str, Any]] = {}
    if "models_audited" in summary:
        raw_models = summary["models_audited"]
        if not isinstance(raw_models, list):
            raise SchemaValidationError(f"INVALID_MODELS_AUDITED in {src}")
        for m_idx, ma in enumerate(raw_models):
            if not isinstance(ma, Mapping):
                raise SchemaValidationError(f"INVALID_MODEL_AUDITED_ITEM at {m_idx} in {src}")
            ml = _parse_non_empty_str(ma.get("label"), f"models_audited[{m_idx}].label", src)
            if ml in models_audited_map:
                raise SchemaValidationError(f"DUPLICATE_AUDITED_MODEL: {ml!r} in {src}")
            models_audited_map[ml] = ma

    runs = summary["runs"]
    if not isinstance(runs, list) or not runs:
        raise SchemaValidationError(f"EMPTY_OR_INVALID_RUNS_LIST in {json_path.name}")

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            raise SchemaValidationError(f"RUN_NOT_OBJECT at index {idx} in {src}")
        key = (
            _parse_non_empty_str(run.get("model_label"), f"runs[{idx}].model_label", src),
            _parse_non_empty_str(run.get("scenario_id"), f"runs[{idx}].scenario_id", src),
        )
        if key in by_key:
            raise SchemaValidationError(f"DUPLICATE_JSON_RUN: {key!r} in {src}")
        for sub_key in ("before", "after", "delta_per_class_fnr"):
            if not isinstance(run.get(sub_key), dict):
                raise SchemaValidationError(f"MISSING_NESTED_DICT {sub_key!r} for {key!r} in {src}")
        by_key[key] = run

    csv_keys = {(str(r["model_label"]), str(r["scenario_id"])) for r in csv_rows}
    if csv_keys != set(by_key.keys()):
        raise SchemaValidationError(
            f"CSV_JSON_KEY_SET_MISMATCH: only_in_csv={sorted(csv_keys - set(by_key))}, "
            f"only_in_json={sorted(set(by_key) - csv_keys)}"
        )

    for crow in csv_rows:
        key = (str(crow["model_label"]), str(crow["scenario_id"]))
        jrun = by_key[key]
        jb = jrun["before"]
        ja = jrun["after"]
        b_hash = _parse_non_empty_str(jb.get("global_model_hash"), f"{key}.before.global_model_hash", src)
        a_hash = _parse_non_empty_str(ja.get("global_model_hash"), f"{key}.after.global_model_hash", src)
        _parse_strict_json_int(jrun.get("round_id"), f"{key}.round_id", src, min_val=0)

        b_acc_j = _parse_finite_float(jb.get("accuracy"), "before.accuracy", src, lo=0.0, hi=1.0)
        a_acc_j = _parse_finite_float(ja.get("accuracy"), "after.accuracy", src, lo=0.0, hi=1.0)
        b_f1_j = _parse_finite_float(jb.get("macro_f1"), "before.macro_f1", src, lo=0.0, hi=1.0)
        a_f1_j = _parse_finite_float(ja.get("macro_f1"), "after.macro_f1", src, lo=0.0, hi=1.0)
        b_fpr_j = _parse_finite_float(jb.get("benign_fpr"), "before.benign_fpr", src, lo=0.0, hi=1.0)
        a_fpr_j = _parse_finite_float(ja.get("benign_fpr"), "after.benign_fpr", src, lo=0.0, hi=1.0)

        checks = (
            ("before_accuracy", crow["before_accuracy"], b_acc_j),
            ("after_accuracy", crow["after_accuracy"], a_acc_j),
            ("before_macro_f1", crow["before_macro_f1"], b_f1_j),
            ("after_macro_f1", crow["after_macro_f1"], a_f1_j),
            ("before_benign_fpr", crow["before_benign_fpr"], b_fpr_j),
            ("after_benign_fpr", crow["after_benign_fpr"], a_fpr_j),
        )
        for field_name, v_csv, v_json in checks:
            if abs(float(v_csv) - float(v_json)) > tol:
                raise SchemaValidationError(
                    f"CSV_JSON_METRIC_MISMATCH on {key}.{field_name}: csv={v_csv} vs json={v_json}"
                )

        for d_name, expected_d, csv_d in (
            ("delta_accuracy", a_acc_j - b_acc_j, float(crow["delta_accuracy"])),
            ("delta_macro_f1", a_f1_j - b_f1_j, float(crow["delta_macro_f1"])),
            ("delta_benign_fpr", a_fpr_j - b_fpr_j, float(crow["delta_benign_fpr"])),
        ):
            if d_name not in jrun:
                raise SchemaValidationError(f"MISSING_JSON_DELTA on {key}.{d_name} in {src}")
            jd_val = _parse_finite_float(jrun.get(d_name), f"{key}.{d_name}", src, lo=-1.0, hi=1.0)
            if abs(jd_val - expected_d) > tol or abs(jd_val - csv_d) > tol:
                raise SchemaValidationError(
                    f"JSON_DELTA_INCONSISTENT on {key}.{d_name}: json={jd_val}, after-before={expected_d}, csv={csv_d}"
                )

        for meta_field in (
            "model_id",
            "model_version",
            "scenario_group",
            "defense_mode",
            "ledger_backend",
            "round_status",
        ):
            j_meta = _parse_non_empty_str(jrun.get(meta_field), f"{key}.{meta_field}", src)
            if j_meta != str(crow[meta_field]):
                raise SchemaValidationError(
                    f"CSV_JSON_METADATA_MISMATCH on {key}.{meta_field}: "
                    f"csv={crow[meta_field]!r} vs json={jrun.get(meta_field)!r}"
                )
        if str(jrun["ledger_backend"]).strip() != summary_ledger:
            raise SchemaValidationError(
                f"SUMMARY_RUN_LEDGER_MISMATCH on {key}: summary={summary_ledger!r} vs run={jrun['ledger_backend']!r}"
            )
        if "models_audited" in summary:
            if key[0] not in models_audited_map:
                raise SchemaValidationError(f"MISSING_AUDITED_MODEL: {key[0]!r} in {src}")
            ma = models_audited_map[key[0]]
            ma_hash = _parse_non_empty_str(ma.get("state_dict_sha256"), f"models_audited[{key[0]}].state_dict_sha256", src)
            if b_hash != ma_hash:
                raise SchemaValidationError(
                    f"BASELINE_HASH_MODEL_AUDIT_MISMATCH on {key}: run={b_hash!r} vs models_audited={ma_hash!r}"
                )
            for mf in ("model_id", "model_version"):
                if str(ma.get(mf, "")).strip() != str(jrun[mf]).strip():
                    raise SchemaValidationError(
                        f"MODEL_AUDIT_METADATA_MISMATCH on {key}.{mf}: run={jrun[mf]!r} vs models_audited={ma.get(mf)!r}"
                    )

        for cnt_field in ("total_submissions", "accepted_clients", "rejected_submissions", "quarantined_submissions"):
            if crow[cnt_field] != _parse_strict_json_int(jrun.get(cnt_field), cnt_field, src, min_val=0):
                raise SchemaValidationError(f"CSV_JSON_COUNT_MISMATCH on {key}.{cnt_field}")
        if "total_samples_aggregated" not in jrun:
            raise SchemaValidationError(f"MISSING_JSON_FIELD on {key}.total_samples_aggregated in {src}")
        if crow["total_samples_aggregated"] != _parse_strict_json_int(
            jrun.get("total_samples_aggregated"), "total_samples_aggregated", src, min_val=0
        ):
            raise SchemaValidationError(f"CSV_JSON_COUNT_MISMATCH on {key}.total_samples_aggregated")

        if "global_hash_changed" not in jrun or not isinstance(jrun["global_hash_changed"], bool):
            raise SchemaValidationError(f"MISSING_OR_INVALID_GLOBAL_HASH_CHANGED on {key} in {src}")
        j_ghc = jrun["global_hash_changed"]
        if crow["global_hash_changed"] != j_ghc:
            raise SchemaValidationError(f"CSV_JSON_METADATA_MISMATCH on {key}.global_hash_changed")
        if j_ghc != (a_hash != b_hash):
            raise SchemaValidationError(
                f"GLOBAL_HASH_CHANGED_INCONSISTENT on {key}: flag={j_ghc} vs (after!=before)={a_hash != b_hash}"
            )

        jb_fnr = jb.get("per_class_fnr")
        ja_fnr = ja.get("per_class_fnr")
        jd_fnr = jrun.get("delta_per_class_fnr")
        if not isinstance(jb_fnr, Mapping) or not isinstance(ja_fnr, Mapping) or not isinstance(jd_fnr, Mapping):
            raise SchemaValidationError(f"MISSING_PER_CLASS_FNR_MAP on {key} in {src}")
        for cls_name in CLASS_ORDER_MULTICLASS:
            if cls_name not in jb_fnr or cls_name not in ja_fnr or cls_name not in jd_fnr:
                raise SchemaValidationError(f"MISSING_PER_CLASS_FNR_KEY on {key}.{cls_name} in {src}")
            bv_fnr = _parse_optional_unit_float(jb_fnr.get(cls_name), f"before.per_class_fnr.{cls_name}", src)
            av_fnr = _parse_optional_unit_float(ja_fnr.get(cls_name), f"after.per_class_fnr.{cls_name}", src)
            # Both ratios count misclassified Normal rows over the same support.
            if cls_name == "normal":
                for phase, fnr, fpr in (("before", bv_fnr, b_fpr_j), ("after", av_fnr, a_fpr_j)):
                    if fnr is not None and abs(fnr - fpr) > tol:
                        raise SchemaValidationError(
                            f"NORMAL_FNR_FPR_MISMATCH on {key}.{phase}: fnr={fnr}, fpr={fpr}"
                        )
            raw_jd = jd_fnr.get(cls_name)
            if bv_fnr is None or av_fnr is None:
                if raw_jd is not None:
                    raise SchemaValidationError(
                        f"JSON_FNR_DELTA_MUST_BE_NULL_WHEN_SUPPORT_ZERO on {key}.{cls_name}: {raw_jd!r}"
                    )
                if cls_name in ATTACK_CLASSES and crow[f"delta_fnr_{cls_name}"] is not None:
                    raise SchemaValidationError(
                        f"CSV_JSON_FNR_DELTA_MISMATCH on {key}.delta_fnr_{cls_name}: "
                        f"csv={crow[f'delta_fnr_{cls_name}']!r} vs json=None"
                    )
                continue
            expected_dfnr = av_fnr - bv_fnr
            if raw_jd is None:
                raise SchemaValidationError(f"MISSING_JSON_FNR_DELTA_VALUE on {key}.delta_per_class_fnr.{cls_name}")
            jd_val = _parse_finite_float(raw_jd, f"delta_per_class_fnr.{cls_name}", src, lo=-1.0, hi=1.0)
            if abs(jd_val - expected_dfnr) > tol:
                raise SchemaValidationError(
                    f"JSON_FNR_DELTA_INCONSISTENT on {key}.delta_per_class_fnr.{cls_name}: "
                    f"declared={jd_val} vs after-before={expected_dfnr}"
                )
            if cls_name in ATTACK_CLASSES:
                csv_dfnr = crow[f"delta_fnr_{cls_name}"]
                if csv_dfnr is None or abs(float(csv_dfnr) - expected_dfnr) > tol:
                    raise SchemaValidationError(
                        f"CSV_JSON_FNR_DELTA_MISMATCH on {key}.delta_fnr_{cls_name}: "
                        f"csv={csv_dfnr!r} vs json={expected_dfnr}"
                    )
        j_codes = tuple(str(x) for x in jrun.get("reject_codes", []))
        if crow["reject_codes"] != j_codes:
            raise SchemaValidationError(
                f"CSV_JSON_REJECT_CODES_MISMATCH on {key}: csv={crow['reject_codes']} vs json={j_codes}"
            )
    return summary, by_key


def load_and_validate_audit_jsonl(
    jsonl_path: Path,
    csv_rows: Sequence[Mapping[str, Any]],
    *,
    runs_by_key: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Load `w09_a2_verify_audit_log.jsonl` and cross-verify event counts and semantics against CSV/JSON."""
    events: list[dict[str, Any]] = []
    req_fields = (
        "model_label",
        "scenario_id",
        "defense_mode",
        "ledger_backend",
        "round_id",
        "client_id",
        "update_id",
        "submission_role",
        "accepted",
        "status_code",
        "rejection_layer",
    )
    src = jsonl_path.name
    for line_no, raw in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(f"INVALID_JSONL line {line_no} in {src}: {exc}") from exc
        if not isinstance(ev, dict):
            raise SchemaValidationError(f"JSONL_LINE_NOT_OBJECT at line {line_no} in {src}")
        missing = [f for f in req_fields if f not in ev]
        if missing:
            raise SchemaValidationError(f"MISSING_AUDIT_FIELDS at line {line_no} in {src}: {missing}")
        if not isinstance(ev["accepted"], bool):
            raise SchemaValidationError(f"AUDIT_ACCEPTED_NOT_STRICT_BOOL at line {line_no} in {src}")
        _parse_strict_json_int(ev["round_id"], f"line {line_no}.round_id", src, min_val=0)
        _parse_non_empty_str(ev["client_id"], f"line {line_no}.client_id", src)
        _parse_non_empty_str(ev["update_id"], f"line {line_no}.update_id", src)
        raw_role = ev["submission_role"]
        if not isinstance(raw_role, str) or raw_role != raw_role.strip():
            raise SchemaValidationError(f"UNNORMALIZED_SUBMISSION_ROLE at line {line_no} in {src}: {raw_role!r}")
        if raw_role not in KNOWN_SUBMISSION_ROLES:
            raise SchemaValidationError(f"UNKNOWN_SUBMISSION_ROLE at line {line_no} in {src}: {raw_role!r}")
        raw_status = ev["status_code"]
        raw_layer = ev["rejection_layer"]
        if not isinstance(raw_status, str) or not raw_status.strip() or raw_status != raw_status.strip():
            raise SchemaValidationError(f"INVALID_AUDIT_STATUS_CODE at line {line_no} in {src}: {raw_status!r}")
        if not isinstance(raw_layer, str) or not raw_layer.strip() or raw_layer != raw_layer.strip():
            raise SchemaValidationError(f"INVALID_AUDIT_REJECTION_LAYER at line {line_no} in {src}: {raw_layer!r}")
        mode = _parse_non_empty_str(ev["defense_mode"], f"line {line_no}.defense_mode", src)
        if ev["accepted"]:
            expected_status = "ACCEPTED_NO_VERIFY" if mode == "no_verify" else "VALID"
            if raw_status != expected_status or raw_layer != "none":
                raise SchemaValidationError(
                    f"AUDIT_ACCEPTED_SEMANTIC_MISMATCH at line {line_no}: "
                    f"mode={mode!r}, status={raw_status!r}, layer={raw_layer!r}"
                )
        else:
            if mode == "no_verify":
                raise SchemaValidationError(f"AUDIT_REJECTED_UNDER_NO_VERIFY at line {line_no}")
            if raw_status in {"VALID", "ACCEPTED_NO_VERIFY"} or raw_layer == "none":
                raise SchemaValidationError(
                    f"AUDIT_REJECTED_SEMANTIC_MISMATCH at line {line_no}: "
                    f"status={raw_status!r}, layer={raw_layer!r}"
                )
        events.append(ev)

    if not events:
        raise SchemaValidationError(f"EMPTY_AUDIT_LOG: {src}")

    csv_by_key = {(str(crow["model_label"]), str(crow["scenario_id"])): crow for crow in csv_rows}
    counts_by_key: dict[tuple[str, str], dict[str, int]] = {}
    observed_roles: dict[tuple[str, str], Counter[str]] = {}
    observed_reject_codes: dict[tuple[str, str], set[str]] = {}
    seen_event_identities: set[tuple[str, str, int, str, str, str]] = set()
    for idx, ev in enumerate(events, start=1):
        k = (str(ev["model_label"]), str(ev["scenario_id"]))
        if k not in csv_by_key:
            raise SchemaValidationError(f"EXTRA_AUDIT_EVENTS_FOR_UNKNOWN_RUN at event {idx}: {k!r}")
        crow = csv_by_key[k]
        if str(ev["defense_mode"]) != str(crow["defense_mode"]):
            raise SchemaValidationError(
                f"AUDIT_DEFENSE_MODE_MISMATCH for {k}: log={ev['defense_mode']!r} vs csv={crow['defense_mode']!r}"
            )
        if str(ev["ledger_backend"]) != str(crow["ledger_backend"]):
            raise SchemaValidationError(
                f"AUDIT_LEDGER_BACKEND_MISMATCH for {k}: log={ev['ledger_backend']!r} vs csv={crow['ledger_backend']!r}"
            )
        if runs_by_key is not None and k in runs_by_key:
            expected_round = runs_by_key[k].get("round_id")
            if ev["round_id"] != expected_round:
                raise SchemaValidationError(
                    f"AUDIT_ROUND_ID_MISMATCH for {k} at event {idx}: log={ev['round_id']!r} vs json={expected_round!r}"
                )

        ev_identity = (
            k[0],
            k[1],
            int(ev["round_id"]),
            str(ev["client_id"]),
            str(ev["update_id"]),
            str(ev["submission_role"]),
        )
        if ev_identity in seen_event_identities:
            raise SchemaValidationError(f"DUPLICATE_AUDIT_EVENT_IDENTITY at event {idx}: {ev_identity!r}")
        seen_event_identities.add(ev_identity)

        role = str(ev["submission_role"])
        sc_group = str(crow["scenario_group"])
        if sc_group in SCENARIO_GROUP_ALLOWED_ROLES and role not in SCENARIO_GROUP_ALLOWED_ROLES[sc_group]:
            raise SchemaValidationError(
                f"AUDIT_ROLE_SCENARIO_GROUP_MISMATCH for {k}: role={role!r} invalid for group={sc_group!r}"
            )
        if k[1] in SCENARIO_SPECIFIC_ALLOWED_ROLES and role not in SCENARIO_SPECIFIC_ALLOWED_ROLES[k[1]]:
            raise SchemaValidationError(
                f"AUDIT_ROLE_SCENARIO_MISMATCH for {k}: role={role!r} invalid for scenario={k[1]!r}"
            )

        observed_roles.setdefault(k, Counter())[role] += 1
        bucket = counts_by_key.setdefault(k, {"total": 0, "accepted": 0, "rejected": 0, "quarantined": 0})
        bucket["total"] += 1
        if ev["accepted"]:
            bucket["accepted"] += 1
        else:
            bucket["rejected"] += 1
            observed_reject_codes.setdefault(k, set()).add(str(ev["status_code"]))
            if str(ev["status_code"]) == "QUARANTINE_SUSPECTED_POISONING":
                bucket["quarantined"] += 1

    for crow in csv_rows:
        k = (str(crow["model_label"]), str(crow["scenario_id"]))
        if k not in counts_by_key:
            raise SchemaValidationError(f"MISSING_AUDIT_EVENTS_FOR_RUN: {k!r}")
        b = counts_by_key[k]
        if (
            b["total"] != crow["total_submissions"]
            or b["accepted"] != crow["accepted_clients"]
            or b["rejected"] != crow["rejected_submissions"]
            or b["quarantined"] != crow["quarantined_submissions"]
        ):
            raise SchemaValidationError(
                f"AUDIT_COUNT_MISMATCH for {k}: log={b} vs "
                f"csv=(total={crow['total_submissions']}, accepted={crow['accepted_clients']}, "
                f"rejected={crow['rejected_submissions']}, quarantined={crow['quarantined_submissions']})"
            )
        allowed = SCENARIO_SPECIFIC_ALLOWED_ROLES.get(k[1])
        if allowed is not None:
            attacks = allowed - {"honest_client"}
            expected_roles = Counter(attacks)
            expected_roles["honest_client"] = 2 if attacks else 3
            if observed_roles[k] != expected_roles:
                raise SchemaValidationError(
                    f"AUDIT_ROLE_COUNT_MISMATCH for {k}: expected={dict(expected_roles)}, "
                    f"observed={dict(observed_roles[k])}"
                )
        expected_codes = set(crow["reject_codes"])
        actual_codes = observed_reject_codes.get(k, set())
        if actual_codes != expected_codes:
            raise SchemaValidationError(
                f"AUDIT_REJECT_CODES_MISMATCH for {k}: log={sorted(actual_codes)} vs csv={sorted(expected_codes)}"
            )
    for idx, ev in enumerate(events, start=1):
        if ev["accepted"]:
            continue
        status = ev["status_code"]
        if REJECTION_LAYERS.get(status) != ev["rejection_layer"]:
            raise SchemaValidationError(
                f"AUDIT_REJECTION_LAYER_MISMATCH at event {idx}: {status!r} vs {ev['rejection_layer']!r}"
            )
        if ev["submission_role"] == "honest_client" and status in {
            "WEIGHTS_HASH_MISMATCH", "PAYLOAD_CORRUPTED", "NON_FINITE_TENSOR"
        }:
            raise SchemaValidationError(f"AUDIT_TRANSIT_ROLE_MISMATCH at event {idx}: {status!r}")
    return events


def assert_comparable_runs(
    before_run: Mapping[str, Any],
    after_run: Mapping[str, Any],
    *,
    summary_context: Mapping[str, Any] | None = None,
    expected_before_mode: str | None = None,
    expected_after_mode: str | None = None,
) -> None:
    """Enforce comparability invariants before computing any counterfactual defense delta."""
    for field in ("model_label", "model_id", "model_version", "ledger_backend"):
        b_val = before_run.get(field)
        a_val = after_run.get(field)
        if not isinstance(b_val, str) or not b_val.strip() or not isinstance(a_val, str) or not a_val.strip():
            raise ComparabilityError(f"INVALID_COMPARABILITY_FIELD on {field!r}: {b_val!r} vs {a_val!r}")
        if b_val.strip() != a_val.strip():
            raise ComparabilityError(f"COMPARABILITY_MISMATCH on {field!r}: {b_val!r} vs {a_val!r}")
    if "round_id" in before_run and "round_id" in after_run:
        rounds = (before_run["round_id"], after_run["round_id"])
        if any(type(r) is not int or r < 0 for r in rounds) or rounds[0] != rounds[1]:
            raise ComparabilityError(f"ROUND_ID_MISMATCH: {rounds!r}")
    raw_b_hash = before_run.get("before", {}).get("global_model_hash")
    raw_a_hash = after_run.get("before", {}).get("global_model_hash")
    if (
        not isinstance(raw_b_hash, str)
        or not raw_b_hash.strip()
        or not isinstance(raw_a_hash, str)
        or not raw_a_hash.strip()
    ):
        raise ComparabilityError(f"MISSING_OR_INVALID_BASELINE_HASH: {raw_b_hash!r} vs {raw_a_hash!r}")
    if raw_b_hash.strip() != raw_a_hash.strip():
        raise ComparabilityError(f"BASELINE_CHECKPOINT_MISMATCH: {raw_b_hash!r} vs {raw_a_hash!r}")
    if expected_before_mode is not None and str(before_run.get("defense_mode", "")).strip() != expected_before_mode:
        raise ComparabilityError(
            f"DEFENSE_MODE_SPEC_MISMATCH on before_run: expected={expected_before_mode!r}, "
            f"actual={before_run.get('defense_mode')!r}"
        )
    if expected_after_mode is not None and str(after_run.get("defense_mode", "")).strip() != expected_after_mode:
        raise ComparabilityError(
            f"DEFENSE_MODE_SPEC_MISMATCH on after_run: expected={expected_after_mode!r}, "
            f"actual={after_run.get('defense_mode')!r}"
        )
    if summary_context is not None:
        raw_scope = summary_context.get("dataset_scope")
        if not isinstance(raw_scope, str) or not raw_scope.strip():
            raise ComparabilityError("MISSING_DATASET_SCOPE_FOR_COMPARABILITY")
        raw_seed = summary_context.get("seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ComparabilityError(f"INVALID_SEED_FOR_COMPARABILITY: {raw_seed!r}")
        ctx_ledger = summary_context.get("ledger_backend")
        if not isinstance(ctx_ledger, str) or ctx_ledger.strip() != str(before_run["ledger_backend"]).strip():
            raise ComparabilityError(
                f"LEDGER_CONTEXT_MISMATCH: summary={ctx_ledger!r} vs run={before_run['ledger_backend']!r}"
            )


def compute_within_round_records(
    csv_rows: Sequence[Mapping[str, Any]],
    runs_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compute Axis 1 (Before Round W_{t-1} vs After Round W_t) structured Before-After rows."""
    records: list[dict[str, Any]] = []
    for crow in csv_rows:
        key = (str(crow["model_label"]), str(crow["scenario_id"]))
        jrun = runs_by_key[key]
        bf = jrun["before"]
        af = jrun["after"]
        b_fnr = bf.get("per_class_fnr", {})
        a_fnr = af.get("per_class_fnr", {})

        b_acc = float(bf["accuracy"])
        a_acc = float(af["accuracy"])
        b_f1 = float(bf["macro_f1"])
        a_f1 = float(af["macro_f1"])
        b_fpr = float(bf["benign_fpr"])
        a_fpr = float(af["benign_fpr"])

        acc_rel, acc_rel_st = safe_relative_change_pct(b_acc, a_acc)
        f1_rel, f1_rel_st = safe_relative_change_pct(b_f1, a_f1)
        fpr_rel, fpr_rel_st = safe_relative_change_pct(b_fpr, a_fpr)

        fnr_details: dict[str, dict[str, Any]] = {}
        for cls_name in CLASS_ORDER_MULTICLASS:
            bv = _parse_optional_unit_float(b_fnr.get(cls_name), f"before.fnr.{cls_name}", key[1])
            av = _parse_optional_unit_float(a_fnr.get(cls_name), f"after.fnr.{cls_name}", key[1])
            dv = (av - bv) if (bv is not None and av is not None) else None
            rel_pct, rel_st = safe_relative_change_pct(bv, av)
            fnr_details[cls_name] = {
                "before": bv,
                "after": av,
                "delta": float(dv) if dv is not None else None,
                "relative_pct": rel_pct,
                "relative_status": rel_st,
            }

        records.append(
            {
                "model_label": key[0],
                "model_id": crow["model_id"],
                "model_version": crow["model_version"],
                "scenario_id": key[1],
                "scenario_group": crow["scenario_group"],
                "defense_mode": crow["defense_mode"],
                "ledger_backend": crow["ledger_backend"],
                "round_id": jrun.get("round_id"),
                "round_status": crow["round_status"],
                "before_global_hash": bf.get("global_model_hash"),
                "after_global_hash": af.get("global_model_hash"),
                "global_hash_changed": bool(crow["global_hash_changed"]),
                "total_submissions": int(crow["total_submissions"]),
                "accepted_clients": int(crow["accepted_clients"]),
                "rejected_submissions": int(crow["rejected_submissions"]),
                "quarantined_submissions": int(crow["quarantined_submissions"]),
                "reject_codes": list(crow["reject_codes"]),
                "before_accuracy": b_acc,
                "after_accuracy": a_acc,
                "delta_accuracy": a_acc - b_acc,
                "rel_accuracy_pct": acc_rel,
                "rel_accuracy_status": acc_rel_st,
                "before_macro_f1": b_f1,
                "after_macro_f1": a_f1,
                "delta_macro_f1": a_f1 - b_f1,
                "rel_macro_f1_pct": f1_rel,
                "rel_macro_f1_status": f1_rel_st,
                "before_benign_fpr": b_fpr,
                "after_benign_fpr": a_fpr,
                "delta_benign_fpr": a_fpr - b_fpr,
                "rel_benign_fpr_pct": fpr_rel,
                "rel_benign_fpr_status": fpr_rel_st,
                "per_class_fnr": fnr_details,
            }
        )
    return records


def compute_counterfactual_defense_pairs(
    runs_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    *,
    models: Sequence[str] | None = None,
    pair_specs: Sequence[CounterfactualPairSpec] = COUNTERFACTUAL_DEFENSE_PAIRS,
    summary_context: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute Axis 2 (Before Defense vs After Defense) counterfactual intervention metrics."""
    if models is None:
        ordered_models: list[str] = []
        for m, _ in runs_by_key:
            if m not in ordered_models:
                ordered_models.append(m)
        models_list = tuple(ordered_models)
    else:
        models_list = tuple(models)

    paired: list[dict[str, Any]] = []
    for model_label in models_list:
        for spec in pair_specs:
            b_key = (model_label, spec.before_scenario)
            a_key = (model_label, spec.after_scenario)
            if b_key not in runs_by_key or a_key not in runs_by_key:
                paired.append(
                    {
                        "pair_id": spec.pair_id,
                        "model_label": model_label,
                        "category": spec.category,
                        "attack_target": spec.attack_target,
                        "before_mode": spec.before_mode,
                        "before_scenario": spec.before_scenario,
                        "after_mode": spec.after_mode,
                        "after_scenario": spec.after_scenario,
                        "status": "PENDING_SCENARIO_PAIR",
                        "comparable": False,
                    }
                )
                continue

            b_run = runs_by_key[b_key]
            a_run = runs_by_key[a_key]
            assert_comparable_runs(
                b_run,
                a_run,
                summary_context=summary_context,
                expected_before_mode=spec.before_mode,
                expected_after_mode=spec.after_mode,
            )

            b_af = b_run["after"]
            a_af = a_run["after"]
            b_acc, a_acc = float(b_af["accuracy"]), float(a_af["accuracy"])
            b_f1, a_f1 = float(b_af["macro_f1"]), float(a_af["macro_f1"])
            b_fpr, a_fpr = float(b_af["benign_fpr"]), float(a_af["benign_fpr"])

            f1_rel, f1_rel_st = safe_relative_change_pct(b_f1, a_f1)
            fnr_defense: dict[str, dict[str, Any]] = {}
            for cls_name in CLASS_ORDER_MULTICLASS:
                bv = b_af.get("per_class_fnr", {}).get(cls_name)
                av = a_af.get("per_class_fnr", {}).get(cls_name)
                if bv is not None and av is not None:
                    bv_f, av_f = float(bv), float(av)
                    fnr_defense[cls_name] = {
                        "before_defense": bv_f,
                        "after_defense": av_f,
                        "delta_after_minus_before": av_f - bv_f,
                        "fnr_reduction": bv_f - av_f,
                    }
                else:
                    fnr_defense[cls_name] = {
                        "before_defense": None,
                        "after_defense": None,
                        "delta_after_minus_before": None,
                        "fnr_reduction": None,
                    }

            paired.append(
                {
                    "pair_id": spec.pair_id,
                    "model_label": model_label,
                    "model_id": a_run["model_id"],
                    "model_version": a_run["model_version"],
                    "category": spec.category,
                    "attack_target": spec.attack_target,
                    "before_mode": spec.before_mode,
                    "before_scenario": spec.before_scenario,
                    "after_mode": spec.after_mode,
                    "after_scenario": spec.after_scenario,
                    "hypothesis": spec.hypothesis,
                    "status": "COMPUTED",
                    "comparable": True,
                    "baseline_global_hash": b_run["before"]["global_model_hash"],
                    "before_defense_accepted_clients": int(b_run["accepted_clients"]),
                    "after_defense_accepted_clients": int(a_run["accepted_clients"]),
                    "after_defense_rejected_submissions": int(a_run["rejected_submissions"]),
                    "after_defense_quarantined_submissions": int(a_run["quarantined_submissions"]),
                    "after_reject_codes": list(a_run.get("reject_codes", [])),
                    "before_defense_accuracy": b_acc,
                    "after_defense_accuracy": a_acc,
                    "defense_gain_accuracy": a_acc - b_acc,
                    "before_defense_macro_f1": b_f1,
                    "after_defense_macro_f1": a_f1,
                    "defense_gain_macro_f1": a_f1 - b_f1,
                    "defense_gain_macro_f1_rel_pct": f1_rel,
                    "defense_gain_macro_f1_rel_status": f1_rel_st,
                    "before_defense_benign_fpr": b_fpr,
                    "after_defense_benign_fpr": a_fpr,
                    "defense_delta_benign_fpr": a_fpr - b_fpr,
                    "benign_fpr_reduction": b_fpr - a_fpr,
                    "per_class_fnr_comparison": fnr_defense,
                }
            )
    return paired


def _scope_security_kpis(scope: str, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute security event KPIs for one scope reusing W08-A3 metric calculators."""
    active_events = [e for e in events if e["defense_mode"] != "no_verify"]
    no_verify_transit = [
        e for e in events if e["defense_mode"] == "no_verify" and e["submission_role"] in TRANSIT_TAMPER_ROLES
    ]
    honest_active = [e for e in active_events if e["submission_role"] == "honest_client"]
    honest_falsely_rejected = sum(1 for e in honest_active if not e["accepted"])

    l1_transit = [
        e for e in active_events if e["submission_role"] in TRANSIT_TAMPER_ROLES
    ]
    l1_transit_detected = sum(1 for e in l1_transit if not e["accepted"])

    replay_events = [e for e in active_events if e["submission_role"] in REPLAY_ROLES]
    replay_rejected = sum(1 for e in replay_events if not e["accepted"])

    metadata_events = [e for e in active_events if e["submission_role"] in METADATA_TAMPER_ROLES]
    metadata_rejected = sum(1 for e in metadata_events if not e["accepted"])

    combined_replay_meta = replay_events + metadata_events
    combined_replay_meta_rejected = replay_rejected + metadata_rejected

    poison_l1_only = [
        e for e in events if e["defense_mode"] == "layer1_hash_ledger" and e["submission_role"] in POISON_ROLES
    ]
    poison_l1_bypassed = sum(1 for e in poison_l1_only if e["accepted"])

    poison_l123 = [
        e for e in events if e["defense_mode"] == "three_layer_gate" and e["submission_role"] in POISON_ROLES
    ]
    poison_l123_quarantined = sum(
        1 for e in poison_l123 if (not e["accepted"] and e["status_code"] == "QUARANTINE_SUSPECTED_POISONING")
    )

    hmdr_before = compute_hash_mismatch_detection_rate(
        len(no_verify_transit), sum(1 for e in no_verify_transit if not e["accepted"])
    )
    hmdr_after = compute_hash_mismatch_detection_rate(len(l1_transit), l1_transit_detected)
    frr_active = compute_false_rejection_rate(len(honest_active), honest_falsely_rejected)
    rrr_pure = compute_replay_rejection_rate(len(replay_events), replay_rejected)
    rrr_combined = compute_replay_rejection_rate(len(combined_replay_meta), combined_replay_meta_rejected)

    l1_poison_det_rate = (
        float((len(poison_l1_only) - poison_l1_bypassed) / len(poison_l1_only))
        if poison_l1_only
        else None
    )
    l123_poison_quarantine_rate = (
        float(poison_l123_quarantined / len(poison_l123)) if poison_l123 else None
    )

    return {
        "scope": scope,
        "total_audit_events": len(events),
        "active_defense_events": len(active_events),
        "hmdr_before_no_verify": hmdr_before,
        "hmdr_after_l1_verified": hmdr_after,
        "frr_benign_honest": frr_active,
        "rrr_pure_replay": rrr_pure,
        "rrr_replay_and_metadata": rrr_combined,
        "metadata_tamper_rejected": metadata_rejected,
        "metadata_tamper_total": len(metadata_events),
        "poisoning_l1_only": {
            "total": len(poison_l1_only),
            "bypassed": poison_l1_bypassed,
            "detection_rate": l1_poison_det_rate,
            "status": "COMPUTED" if poison_l1_only else "NOT_APPLICABLE_NO_POISON_CASES",
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        },
        "poisoning_three_layer_gate": {
            "total": len(poison_l123),
            "quarantined": poison_l123_quarantined,
            "quarantine_rate": l123_poison_quarantine_rate,
            "status": "COMPUTED" if poison_l123 else "NOT_APPLICABLE_NO_POISON_CASES",
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        },
    }


def compute_audit_log_security_kpis(
    audit_events: Sequence[Mapping[str, Any]],
    *,
    models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate W09-A2 JSONL verification events into per-model and overall GD3 security KPIs."""
    if models is None:
        ordered: list[str] = []
        for ev in audit_events:
            m = str(ev["model_label"])
            if m not in ordered:
                ordered.append(m)
        models_list = tuple(ordered)
    else:
        models_list = tuple(models)

    by_scope: dict[str, Any] = {}
    for m in models_list:
        by_scope[m] = _scope_security_kpis(m, [e for e in audit_events if e["model_label"] == m])
    by_scope["all_models"] = _scope_security_kpis("all_models", audit_events)
    return by_scope


def evaluate_w09_a3_from_artifacts(w09_a2_root: Path) -> dict[str, Any]:
    """Load, validate, and compute complete W09-A3 before-after analysis from W09-A2 artifacts."""
    csv_path, json_path, jsonl_path = resolve_w09_a2_artifact_paths(w09_a2_root)
    csv_rows = load_and_validate_matrix_csv(csv_path)
    summary_json, runs_by_key = load_and_validate_summary_json(json_path, csv_rows)
    audit_events = load_and_validate_audit_jsonl(jsonl_path, csv_rows, runs_by_key=runs_by_key)

    models_ordered: list[str] = []
    for r in csv_rows:
        m = str(r["model_label"])
        if m not in models_ordered:
            models_ordered.append(m)

    within_round = compute_within_round_records(csv_rows, runs_by_key)
    counterfactual_pairs = compute_counterfactual_defense_pairs(
        runs_by_key,
        models=models_ordered,
        summary_context=summary_json,
    )
    security_kpis = compute_audit_log_security_kpis(audit_events, models=models_ordered)

    # Overhead telemetry is explicitly preserved as PENDING when CFG-B online timing logs are absent
    overhead = compute_overhead_summary([])
    overhead["status"] = "PENDING_CFG_B_ONLINE_TELEMETRY"

    worst_l1_only_poison_drop = min(
        (
            r["delta_macro_f1"]
            for r in within_round
            if r["scenario_group"] == "valid_hash_poisoning" and r["defense_mode"] == "layer1_hash_ledger"
        ),
        default=None,
    )
    worst_l123_poison_shift = min(
        (
            r["delta_macro_f1"]
            for r in within_round
            if r["scenario_group"] == "valid_hash_poisoning" and r["defense_mode"] == "three_layer_gate"
        ),
        default=None,
    )
    max_poison_rescue_pp = max(
        (
            p["defense_gain_macro_f1"] * 100.0
            for p in counterfactual_pairs
            if p.get("status") == "COMPUTED" and p["category"] == "poisoning_defense"
        ),
        default=None,
    )

    provenance = {
        "upstream_task": summary_json.get("task", "SGOD-P3-W09-A2"),
        "upstream_branch": "feature/P3-W09-A2-tampered-fl-run",
        "dataset_scope": summary_json.get("dataset_scope"),
        "client_update_origin": summary_json.get("client_update_origin"),
        "ledger_backend": summary_json.get("ledger_backend"),
        "seed": summary_json.get("seed"),
        "layer3_probe_split": summary_json.get("layer3_probe_split"),
        "probe_slice_size": summary_json.get("probe_slice_size"),
        "models_audited": summary_json.get("models_audited", []),
        "artifact_sha256": {
            "w09_a2_fl_integrity_matrix.csv": sha256_file(csv_path),
            "w09_a2_fl_integrity_summary.json": sha256_file(json_path),
            "w09_a2_verify_audit_log.jsonl": sha256_file(jsonl_path),
        },
    }

    raw_probe = summary_json.get("probe_slice_size")
    probe_size_txt = f"{int(raw_probe):,}" if isinstance(raw_probe, int) and not isinstance(raw_probe, bool) else "N/A"
    round_ids = sorted({int(r["round_id"]) for r in within_round if isinstance(r.get("round_id"), int)})
    round_txt = f"round_id={round_ids[0]}" if len(round_ids) == 1 else f"round_ids={round_ids}"
    rounds_desc = f"{len(round_ids)} offline FL round" + ("" if len(round_ids) == 1 else "s")
    split = str(summary_json.get("layer3_probe_split") or "").split("(", 1)[0].strip()
    probe_source = "val-only" if split == "validation_only" else (split or "unspecified")
    scope = str(summary_json.get("dataset_scope", ""))
    client_desc = scope.partition(" -> ")[2].partition(";")[0]
    if client_desc.endswith(" samples/client"):
        client_desc = client_desc.replace(" disjoint clients", " clients").removesuffix(" samples/client") + " train samples"
    client_note = f", K={client_desc}" if client_desc else ""
    # Class counts are documented for the frozen W09-A2 validation slice only.
    frozen_probe = (
        split == "validation_only" and raw_probe == 2000
        and scope.startswith("HCRL Car-Hacking 100k C1 purged temporal split")
        and "of 12,011 val samples" in str(summary_json.get("layer3_probe_split"))
    )
    class_note = " (0 Gear/RPM samples in probe slice)" if frozen_probe else ""

    return {
        "task_id": "SGOD-P3-W09-A3",
        "requirement": "REQ-09",
        "owner": "A3 (Nguyen Thi Truc Ngan)",
        "reviewer": "A2 (Truong Trong Tan)",
        "data_origin": "observed_from_w09_a2_frozen_checkpoints",
        "threshold_policy": DEFAULT_THRESHOLD_POLICY,
        "provenance": provenance,
        "metric_catalog": list(SECURITY_METRIC_CATALOG),
        "headline_findings": {
            "total_runs_evaluated": len(within_round),
            "total_audit_events_verified": len(audit_events),
            "total_counterfactual_pairs": len(counterfactual_pairs),
            "worst_l1_only_poisoning_delta_macro_f1": worst_l1_only_poison_drop,
            "worst_l123_poisoning_delta_macro_f1": worst_l123_poison_shift,
            "max_counterfactual_poison_rescue_pp": max_poison_rescue_pp,
            "overhead_status": overhead["status"],
        },
        "security_kpis": security_kpis,
        "within_round_metrics": within_round,
        "counterfactual_defense_pairs": counterfactual_pairs,
        "overhead_cfg_b_vs_cfg_a": overhead,
        "limitations_and_pending": [
            "Latency & bandwidth overhead (SEC-M05) remains PENDING_CFG_B_ONLINE_TELEMETRY (offline W09-A2 audit did not emit 3-layer round timing or bytes_tx/rx logs).",
            f"Ledger backend observed is {summary_json.get('ledger_backend')!r} (compatible with PR #76 simulator, not yet production Hyperledger Fabric / asymmetric client signatures).",
            f"W09-A2 runs cover {rounds_desc} ({round_txt}{client_note}) with {probe_source} probe of {probe_size_txt} samples{class_note}; multi-round and stratified 5-class probes belong to W10.",
            "Official PASS/FAIL acceptance thresholds remain PENDING_MENTOR.",
            "W09-A4 independent attack script outputs and live ClickUp verification remain PENDING.",
        ],
    }
