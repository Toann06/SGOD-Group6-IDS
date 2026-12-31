"""SGOD-P3-W08-A3 Security Deviation Metrics & 3-Layer Security Test Matrix (v1.1).

Owner slot: A3 (Nguyen Thi Truc Ngan)
Reviewer: A2 (Truong Trong Tan)
Requirement: REQ-09 (Phase 3 Blockchain & Weight-Update Security Verification)

Design principles:
- Strict separation between Layer-1 Cryptographic Integrity Mismatch (SHA-256 transit
  tampering) and Layer-2/Layer-3 Model Poisoning (compromised client with valid hash).
- Never claims SHA-256 or Blockchain hash alone prevents model poisoning.
- Fail-closed CSV and nested JSON schema validation.
- 100% dynamic report generation from verified W08-A2 experimental artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXPECTED_MODELS: tuple[str, ...] = ("mlp_23f", "cnn1d_23f")

EXPECTED_SCENARIOS: tuple[str, ...] = (
    "clean_identity",
    "single_bit_flip_lsb",
    "single_bit_flip_exponent",
    "gaussian_noise_sigma_0.01",
    "gaussian_noise_sigma_0.10",
    "gaussian_noise_sigma_0.50",
    "sign_flip_full",
    "classifier_head_poison",
    "fedavg_poisoned_client_1of3",
)

SEVERE_POISONING_SCENARIOS: frozenset[str] = frozenset(
    {
        "gaussian_noise_sigma_0.10",
        "gaussian_noise_sigma_0.50",
        "sign_flip_full",
        "classifier_head_poison",
        "fedavg_poisoned_client_1of3",
    }
)

MILD_PERTURBATION_SCENARIOS: frozenset[str] = frozenset({"gaussian_noise_sigma_0.01"})

SCENARIO_SHORT_LABELS: dict[str, str] = {
    "clean_identity": "Clean Identity",
    "single_bit_flip_lsb": "Bit-Flip (LSB)",
    "single_bit_flip_exponent": "Bit-Flip (Exp)",
    "gaussian_noise_sigma_0.01": "Gauss s=0.01",
    "gaussian_noise_sigma_0.10": "Gauss s=0.10",
    "gaussian_noise_sigma_0.50": "Gauss s=0.50",
    "sign_flip_full": "Sign-Flip Full",
    "classifier_head_poison": "Head Poison",
    "fedavg_poisoned_client_1of3": "FedAvg 1/3",
}

REQUIRED_MATRIX_COLUMNS: set[str] = {
    "model_label",
    "model_version",
    "scenario",
    "attack_class",
    "hash_match",
    "changed_param_ratio",
    "relative_l2",
    "linf_distance",
    "cosine_similarity",
    "max_layer_rel_l2",
    "prediction_flip_rate",
    "mean_logit_l2",
    "mean_prob_l1",
    "mean_js_divergence",
    "cand_macro_f1",
    "delta_macro_f1",
    "delta_benign_fpr",
    "delta_dos_fnr",
    "delta_fuzzy_fnr",
    "layer1_hash_rejected",
    "layer2_weight_flagged",
    "layer3_output_flagged",
    "recommended_action",
}

NUMERIC_MATRIX_COLUMNS: tuple[str, ...] = (
    "changed_param_ratio",
    "relative_l2",
    "linf_distance",
    "cosine_similarity",
    "max_layer_rel_l2",
    "prediction_flip_rate",
    "mean_logit_l2",
    "mean_prob_l1",
    "mean_js_divergence",
    "cand_macro_f1",
    "delta_macro_f1",
    "delta_benign_fpr",
    "delta_dos_fnr",
    "delta_fuzzy_fnr",
)

BOOL_MATRIX_COLUMNS: tuple[str, ...] = (
    "hash_match",
    "layer1_hash_rejected",
    "layer2_weight_flagged",
    "layer3_output_flagged",
)

EXPECTED_PAIRS = {(model, scenario) for model in EXPECTED_MODELS for scenario in EXPECTED_SCENARIOS}
MODEL_NAMES = {"mlp_23f": "MLP 23f", "cnn1d_23f": "1D-CNN 23f"}
TRANSIT_SCENARIOS = {"single_bit_flip_lsb", "single_bit_flip_exponent"}

VALID_ACTIONS: frozenset[str] = frozenset(
    {
        "ACCEPT_UPDATE",
        "REJECT_TRANSIT_TAMPERING",
        "QUARANTINE_SUSPECTED_POISONING",
    }
)


class MissingArtifactError(FileNotFoundError):
    """Raised when a required upstream W08 artifact is missing."""


class SchemaValidationError(ValueError):
    """Raised when an upstream CSV/JSON artifact violates expected structure or values."""


class NonFiniteMetricError(ValueError):
    """Raised when a required numeric metric is NaN, Inf, bool, or non-numeric."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_finite_float(raw: Any, field_name: str, source: str) -> float:
    if isinstance(raw, bool):
        raise NonFiniteMetricError(f"BOOL_NOT_NUMERIC: {field_name}={raw!r} in {source}")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise NonFiniteMetricError(
            f"NON_NUMERIC_METRIC: {field_name}={raw!r} in {source}"
        ) from exc
    if not math.isfinite(value):
        raise NonFiniteMetricError(
            f"NON_FINITE_METRIC: {field_name}={raw!r} in {source}"
        )
    return value


def _parse_strict_bool(raw: Any, field_name: str, source: str) -> bool:
    text = str(raw).strip()
    if text == "True":
        return True
    if text == "False":
        return False
    raise SchemaValidationError(f"INVALID_BOOL_LITERAL: {field_name}={raw!r} in {source}")


def _require_mapping_key(mapping: Any, key: str, context: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise SchemaValidationError(f"MISSING_NESTED_JSON_KEY: {context}.{key}")
    return mapping[key]


def _required_text(mapping: Any, key: str, context: str) -> str:
    value = _require_mapping_key(mapping, key, context)
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"INVALID_TEXT: {context}.{key}")
    return value.strip()


def _attack_class(scenario: str) -> str:
    if scenario == "clean_identity":
        return "clean"
    if scenario in TRANSIT_SCENARIOS:
        return "transit_tampering"
    return "compromised_client_poisoning"


def _load_summary(
    summary_json_path: Path,
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    if not summary_json_path.is_file():
        raise MissingArtifactError(f"MISSING_UPSTREAM_ARTIFACT: {summary_json_path.as_posix()}")
    try:
        data = json.loads(summary_json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"INVALID_JSON: {summary_json_path.name}") from exc
    if not isinstance(data, dict):
        raise SchemaValidationError(f"JSON_ROOT_NOT_OBJECT: {summary_json_path.as_posix()}")

    for root_key in ("task", "dataset_slice", "seed", "models_audited", "recommended_thresholds", "evaluations"):
        if root_key not in data:
            raise SchemaValidationError(f"MISSING_JSON_KEY: {root_key} in {summary_json_path.name}")

    thr = data["recommended_thresholds"]
    required_numeric_thr = (
        "layer2_max_relative_l2",
        "layer2_min_cosine_similarity",
        "layer2_max_layer_rel_l2",
        "layer3_max_flip_rate",
        "layer3_max_macro_f1_drop",
        "layer3_max_js_divergence",
    )
    parsed_thr: dict[str, Any] = {
        "layer1_hash": _required_text(thr, "layer1_hash", "recommended_thresholds")
    }
    for key in required_numeric_thr:
        parsed_thr[key] = _parse_finite_float(
            _require_mapping_key(thr, key, "recommended_thresholds"),
            f"recommended_thresholds.{key}",
            summary_json_path.name,
        )

    models_audited = data["models_audited"]
    if not isinstance(models_audited, list) or len(models_audited) != len(EXPECTED_MODELS):
        raise SchemaValidationError("INVALID_MODELS_AUDITED_LIST")
    versions: dict[str, str] = {}
    for idx, item in enumerate(models_audited):
        ctx = f"models_audited[{idx}]"
        label = _required_text(item, "label", ctx)
        if label not in EXPECTED_MODELS or label in versions:
            raise SchemaValidationError(f"INVALID_AUDITED_MODEL: {label}")
        for field in ("checkpoint_file", "model_id", "state_dict_sha256"):
            _required_text(item, field, ctx)
        versions[label] = _required_text(item, "model_version", ctx)

    if not isinstance(data["evaluations"], list):
        raise SchemaValidationError("INVALID_EVALUATIONS_LIST")
    evaluations = {}
    for idx, item in enumerate(data["evaluations"]):
        ctx = f"evaluations[{idx}]"
        label = _required_text(item, "model_label", ctx)
        scenario = _required_text(item, "scenario", ctx)
        pair = (label, scenario)
        if pair not in EXPECTED_PAIRS or pair in evaluations:
            raise SchemaValidationError(f"UNEXPECTED_OR_DUPLICATE_EVALUATION: {ctx} {pair}")
        if _required_text(item, "model_version", ctx) != versions[label]:
            raise SchemaValidationError(f"MODEL_VERSION_MISMATCH: {ctx} {pair}")
        if _required_text(item, "attack_class", ctx) != _attack_class(scenario):
            raise SchemaValidationError(f"INVALID_ATTACK_CLASS: {ctx} {pair}")
        evaluations[pair] = item
    if EXPECTED_PAIRS != evaluations.keys():
        raise SchemaValidationError(f"MISSING_EVALUATIONS: {sorted(EXPECTED_PAIRS - evaluations.keys())}")
    meta = {
        "dataset_slice": _required_text(data, "dataset_slice", "summary"),
        "seed": int(_parse_finite_float(data["seed"], "seed", summary_json_path.name)),
        "thresholds": parsed_thr,
        "models_audited": models_audited,
    }
    return meta, evaluations


def _check_evaluation(
    evaluation: dict[str, Any],
    numbers: dict[str, float],
    flags: dict[str, bool],
    action: str,
) -> dict[str, float]:
    """Check W08-A2's six-decimal CSV export, retaining JSON precision for all calculations."""
    ctx = f"evaluations[{evaluation['model_label']}, {evaluation['scenario']}]"
    decision = _require_mapping_key(evaluation, "decision", ctx)
    weights = _require_mapping_key(evaluation, "weight_metrics", ctx)
    outputs = _require_mapping_key(evaluation, "output_metrics", ctx)
    if _required_text(decision, "recommended_action", f"{ctx}.decision") != action:
        raise SchemaValidationError(f"ACTION_MISMATCH: {ctx}")
    for field, flag in flags.items():
        section = "weight_metrics" if field == "hash_match" else "decision"
        source = weights if field == "hash_match" else decision
        if _require_mapping_key(source, field, f"{ctx}.{section}") is not flag:
            raise SchemaValidationError(f"FLAG_MISMATCH: {ctx}.{section}.{field}")

    fnr = _require_mapping_key(outputs, "delta_per_class_fnr", f"{ctx}.output_metrics")
    full = {}
    for field, exported in numbers.items():
        if field in ("delta_dos_fnr", "delta_fuzzy_fnr"):
            raw = _require_mapping_key(fnr, field.split("_")[1], f"{ctx}.output_metrics.delta_per_class_fnr")
        elif field in ("changed_param_ratio", "relative_l2", "linf_distance", "cosine_similarity", "max_layer_rel_l2"):
            raw = _require_mapping_key(weights, field, f"{ctx}.weight_metrics")
        else:
            raw = _require_mapping_key(outputs, field, f"{ctx}.output_metrics")
        value = _parse_finite_float(raw, field, ctx)
        if float(f"{value:.6f}") != exported:
            raise SchemaValidationError(f"METRIC_MISMATCH: {ctx}.{field}")
        full[field] = value
    return full


def _action_from_flags(flags: dict[str, bool]) -> str:
    if flags["layer1_hash_rejected"]:
        return "REJECT_TRANSIT_TAMPERING"
    if flags["layer2_weight_flagged"] or flags["layer3_output_flagged"]:
        return "QUARANTINE_SUSPECTED_POISONING"
    return "ACCEPT_UPDATE"


def _expected_action_for(scenario: str) -> str:
    if scenario in ("clean_identity", "gaussian_noise_sigma_0.01"):
        return "ACCEPT_UPDATE"
    if scenario in TRANSIT_SCENARIOS:
        return "REJECT_TRANSIT_TAMPERING"
    return "QUARANTINE_SUSPECTED_POISONING"


def _expected_detection_layer(scenario: str) -> str:
    if scenario == "clean_identity":
        return "NONE (Benign Pass)"
    if scenario == "gaussian_noise_sigma_0.01":
        return "NONE (Below Threshold Mild Noise)"
    if scenario in TRANSIT_SCENARIOS:
        return "L1_SHA256_INTEGRITY"
    return "L2_GEOMETRY_OR_L3_BEHAVIOR"


def build_security_test_matrix(
    w08_a2_matrix_csv: Path,
    w08_a2_summary_json: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, validate, and enrich the 18-case W08-A2 impact matrix into W08-A3 Security Test Matrix."""
    if not w08_a2_matrix_csv.is_file():
        raise MissingArtifactError(f"MISSING_UPSTREAM_ARTIFACT: {w08_a2_matrix_csv.as_posix()}")

    meta, evaluations = _load_summary(w08_a2_summary_json)
    thr = meta["thresholds"]

    with w08_a2_matrix_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SchemaValidationError(f"EMPTY_CSV_HEADER: {w08_a2_matrix_csv.name}")
        missing_cols = sorted(REQUIRED_MATRIX_COLUMNS - set(reader.fieldnames))
        if missing_cols:
            raise SchemaValidationError(f"MISSING_CSV_COLUMNS ({w08_a2_matrix_csv.name}): {missing_cols}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise SchemaValidationError("DUPLICATE_CSV_COLUMNS")
        raw_rows = []
        for row in reader:
            missing = sorted(col for col in REQUIRED_MATRIX_COLUMNS if row[col] is None)
            if missing or None in row:
                raise SchemaValidationError(
                    f"INVALID_CSV_ROW: {w08_a2_matrix_csv.name} line {reader.line_num}, "
                    f"missing={missing}, extra={row.get(None, [])}"
                )
            raw_rows.append(row)

    if not raw_rows:
        raise SchemaValidationError(f"EMPTY_CSV_ROWS: {w08_a2_matrix_csv.name}")

    seen_pairs: set[tuple[str, str]] = set()
    matrix: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        model_label = row["model_label"].strip()
        scenario = row["scenario"].strip()
        pair = (model_label, scenario)
        if pair not in EXPECTED_PAIRS:
            raise SchemaValidationError(f"UNEXPECTED_MATRIX_CASE: {pair}")
        if pair in seen_pairs:
            raise SchemaValidationError(f"DUPLICATE_MATRIX_CASE: {pair}")
        seen_pairs.add(pair)
        evaluation = evaluations[pair]
        if row["model_version"].strip() != evaluation["model_version"].strip():
            raise SchemaValidationError(f"MODEL_VERSION_MISMATCH: {pair}")
        if row["attack_class"].strip() != _attack_class(scenario):
            raise SchemaValidationError(f"INVALID_ATTACK_CLASS: {pair}")

        action = row["recommended_action"].strip()
        if action not in VALID_ACTIONS:
            raise SchemaValidationError(f"INVALID_RECOMMENDED_ACTION: {action!r} for {pair}")

        parsed_nums = {
            col: _parse_finite_float(row[col], f"{pair}.{col}", w08_a2_matrix_csv.name)
            for col in NUMERIC_MATRIX_COLUMNS
        }
        parsed_bools = {
            col: _parse_strict_bool(row[col], f"{pair}.{col}", w08_a2_matrix_csv.name)
            for col in BOOL_MATRIX_COLUMNS
        }

        numbers = _check_evaluation(evaluation, parsed_nums, parsed_bools, action)
        expected_action = _expected_action_for(scenario)
        cosine_only_bypassed = (
            scenario in SEVERE_POISONING_SCENARIOS
            and numbers["cosine_similarity"] >= thr["layer2_min_cosine_similarity"]
        )
        consistent = action == _action_from_flags(parsed_bools)
        verdict = "PASS" if consistent and action == expected_action else "FAIL"

        matrix.append(
            {
                "case_id": f"SEC-W08-{idx:02d}",
                "model_label": model_label,
                "model_version": row["model_version"].strip(),
                "scenario": scenario,
                "scenario_label": SCENARIO_SHORT_LABELS.get(scenario, scenario),
                "attack_class": row["attack_class"].strip(),
                "expected_layer": _expected_detection_layer(scenario),
                "expected_action": expected_action,
                "actual_action": action,
                "verdict": verdict,
                "hash_match": parsed_bools["hash_match"],
                "layer1_hash_rejected": parsed_bools["layer1_hash_rejected"],
                "layer2_weight_flagged": parsed_bools["layer2_weight_flagged"],
                "layer3_output_flagged": parsed_bools["layer3_output_flagged"],
                "cosine_only_bypassed": cosine_only_bypassed,
                **numbers,
            }
        )

    missing_pairs = sorted(EXPECTED_PAIRS - seen_pairs)
    if missing_pairs:
        raise SchemaValidationError(f"MISSING_EXPECTED_W08_CASES: {missing_pairs}")

    return matrix, meta


def _safe_rate(num: int, den: int) -> float:
    return num / den if den > 0 else 0.0


def compute_security_kpis(matrix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-model and overall security deviation KPIs strictly from matrix rows."""
    groups: list[tuple[str, list[dict[str, Any]]]] = [
        ("mlp_23f", [r for r in matrix if r["model_label"] == "mlp_23f"]),
        ("cnn1d_23f", [r for r in matrix if r["model_label"] == "cnn1d_23f"]),
        ("all_models", matrix),
    ]
    kpis: list[dict[str, Any]] = []
    for scope, rows in groups:
        clean_rows = [r for r in rows if r["attack_class"] == "clean"]
        tamper_rows = [r for r in rows if r["attack_class"] == "transit_tampering"]
        poison_all = [r for r in rows if r["attack_class"] == "compromised_client_poisoning"]
        severe_poison = [r for r in rows if r["scenario"] in SEVERE_POISONING_SCENARIOS]
        mild_poison = [r for r in rows if r["scenario"] in MILD_PERTURBATION_SCENARIOS]

        clean_rejected = sum(1 for r in clean_rows if r["actual_action"] != "ACCEPT_UPDATE")
        tamper_detected_l1 = sum(1 for r in tamper_rows if r["layer1_hash_rejected"])
        poison_stopped_by_l1 = sum(1 for r in poison_all if r["layer1_hash_rejected"])
        severe_flagged = sum(
            r["layer2_weight_flagged"] or r["layer3_output_flagged"] for r in severe_poison
        )
        severe_quarantined = sum(
            1 for r in severe_poison if r["actual_action"] == "QUARANTINE_SUSPECTED_POISONING"
        )
        mild_accepted = sum(1 for r in mild_poison if r["actual_action"] == "ACCEPT_UPDATE")
        cosine_bypass_count = sum(1 for r in severe_poison if r["cosine_only_bypassed"])
        pass_count = sum(1 for r in rows if r["verdict"] == "PASS")

        worst_delta_f1 = min(r["delta_macro_f1"] for r in severe_poison) if severe_poison else 0.0
        max_dos_fnr_delta = max(r["delta_dos_fnr"] for r in severe_poison) if severe_poison else 0.0

        kpis.append(
            {
                "scope": scope,
                "total_cases": len(rows),
                "cases_passed": pass_count,
                "matrix_pass_rate": _safe_rate(pass_count, len(rows)),
                "clean_cases": len(clean_rows),
                "clean_rejected": clean_rejected,
                "benign_false_rejection_rate": _safe_rate(clean_rejected, len(clean_rows)),
                "transit_tampering_cases": len(tamper_rows),
                "tamper_detected": tamper_detected_l1,
                "l1_hash_mismatch_detection_rate": _safe_rate(tamper_detected_l1, len(tamper_rows)),
                "poisoning_cases_total": len(poison_all),
                "poison_stopped_by_l1": poison_stopped_by_l1,
                "l1_poisoning_detection_rate": _safe_rate(poison_stopped_by_l1, len(poison_all)),
                "severe_poisoning_cases": len(severe_poison),
                "severe_flagged": severe_flagged,
                "l2_l3_severe_poisoning_detection_rate": _safe_rate(severe_flagged, len(severe_poison)),
                "severe_quarantined": severe_quarantined,
                "severe_poisoning_quarantine_rate": _safe_rate(severe_quarantined, len(severe_poison)),
                "mild_perturbation_cases": len(mild_poison),
                "mild_accepted": mild_accepted,
                "mild_perturbation_accept_rate": _safe_rate(mild_accepted, len(mild_poison)),
                "cosine_only_bypass_cases": cosine_bypass_count,
                "worst_severe_delta_macro_f1": worst_delta_f1,
                "max_severe_delta_dos_fnr": max_dos_fnr_delta,
            }
        )
    return kpis


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SchemaValidationError(f"CANNOT_WRITE_EMPTY_CSV: {path.as_posix()}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _model_titles(matrix: list[dict[str, Any]]) -> dict[str, str]:
    return {
        row["model_label"]: f"{MODEL_NAMES[row['model_label']]} (v{row['model_version']})"
        for row in matrix
    }


def generate_w08_figures(
    matrix: list[dict[str, Any]],
    thresholds: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate 2 publication-grade 300 DPI PNG figures for W08-A3 Security Test Matrix."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    outputs: list[Path] = []

    # Figure 1: 3-Layer Detection Matrix Heatmap (L1 / L2 / L3) for MLP-23f & CNN-23f
    fig1_path = figures_dir / "fig1_w08_a3_three_layer_detection_matrix.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True)
    layer_cols = ["L1 Hash\nReject", "L2 Weight\nFlag", "L3 Output\nFlag"]
    scen_labels = [SCENARIO_SHORT_LABELS[s] for s in EXPECTED_SCENARIOS]

    titles = _model_titles(matrix)
    for ax, model_key in zip(axes, EXPECTED_MODELS, strict=True):
        title = f"{titles[model_key]} — 3-Layer Triggers"
        sub = {r["scenario"]: r for r in matrix if r["model_label"] == model_key}
        grid = np.zeros((len(EXPECTED_SCENARIOS), 3), dtype=float)
        for i, scen in enumerate(EXPECTED_SCENARIOS):
            r = sub[scen]
            grid[i, 0] = 1.0 if r["layer1_hash_rejected"] else 0.0
            grid[i, 1] = 1.0 if r["layer2_weight_flagged"] else 0.0
            grid[i, 2] = 1.0 if r["layer3_output_flagged"] else 0.0
        ax.imshow(grid, cmap="RdYlGn_r", vmin=-0.15, vmax=1.15, aspect="auto")
        ax.grid(False)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(layer_cols)
        ax.set_yticks(np.arange(len(EXPECTED_SCENARIOS)))
        ax.set_yticklabels(scen_labels)
        ax.set_title(title)
        for i, scen in enumerate(EXPECTED_SCENARIOS):
            r = sub[scen]
            for j in range(3):
                txt = "TRIGGER" if grid[i, j] > 0.5 else "PASS"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold" if grid[i, j] > 0.5 else "normal",
                    color="white" if grid[i, j] > 0.5 else "#1f2937",
                )
            ax.text(
                2.62,
                i,
                r["actual_action"].replace("_SUSPECTED_POISONING", "").replace("_TRANSIT_TAMPERING", ""),
                ha="left",
                va="center",
                fontsize=7.5,
                color="#111827",
            )
        ax.set_xlim(-0.5, 3.55)
    fig.suptitle(f"SGOD-P3-W08-A3: 3-Layer Security Detection Matrix ({len(matrix)} Cases)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    outputs.append(fig1_path)

    # Figure 2: Poisoning Impact (Delta Macro-F1) & Cosine-Only Bypass Scatter
    fig2_path = figures_dir / "fig2_w08_a3_poisoning_degradation_and_cosine_bypass.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    poison_scens = [
        "gaussian_noise_sigma_0.01",
        "gaussian_noise_sigma_0.10",
        "gaussian_noise_sigma_0.50",
        "sign_flip_full",
        "classifier_head_poison",
        "fedavg_poisoned_client_1of3",
    ]
    px = np.arange(len(poison_scens))
    mlp_sub = {r["scenario"]: r for r in matrix if r["model_label"] == "mlp_23f"}
    cnn_sub = {r["scenario"]: r for r in matrix if r["model_label"] == "cnn1d_23f"}
    mlp_drop = [-mlp_sub[s]["delta_macro_f1"] * 100.0 for s in poison_scens]
    cnn_drop = [-cnn_sub[s]["delta_macro_f1"] * 100.0 for s in poison_scens]
    ax1.bar(px - 0.18, mlp_drop, 0.35, label=titles["mlp_23f"], color="#4c72b0", alpha=0.9)
    ax1.bar(px + 0.18, cnn_drop, 0.35, label=titles["cnn1d_23f"], color="#d62728", alpha=0.9)
    drop_pp = thresholds["layer3_max_macro_f1_drop"] * 100
    ax1.axhline(drop_pp, color="#111827", linestyle="--", linewidth=1.2, label=f"L3 Drop Threshold ({drop_pp:g} pp)")
    ax1.set_xticks(px)
    ax1.set_xticklabels([SCENARIO_SHORT_LABELS[s] for s in poison_scens], rotation=20, ha="right")
    ax1.set_ylabel("Macro-F1 Drop (percentage points)")
    ax1.set_title("Model Degradation Under Compromised-Client Poisoning")
    ax1.legend(loc="upper left", fontsize=8, frameon=True)

    for model_key, marker, color, label in (
        ("mlp_23f", "o", "#1f77b4", titles["mlp_23f"]),
        ("cnn1d_23f", "^", "#d62728", titles["cnn1d_23f"]),
    ):
        rows_m = [r for r in matrix if r["model_label"] == model_key]
        cos_vals = [r["cosine_similarity"] for r in rows_m]
        max_l2_vals = [r["max_layer_rel_l2"] for r in rows_m]
        ax2.scatter(cos_vals, max_l2_vals, marker=marker, s=55, color=color, label=label, alpha=0.9)
        for r in rows_m:
            if r["cosine_only_bypassed"]:
                # Keep labels inside the axes even when the measured drift range changes.
                label_y = 0.48 if model_key == "cnn1d_23f" else 0.30
                ax2.annotate(
                    f"Bypass: {r['model_label']}\n({r['scenario_label']}, cos={r['cosine_similarity']:.3f})",
                    xy=(r["cosine_similarity"], r["max_layer_rel_l2"]),
                    xytext=(0.20, label_y),
                    textcoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.0},
                    fontsize=7.5,
                    color=color,
                    fontweight="bold",
                )
    ax2.axvline(thresholds["layer2_min_cosine_similarity"], color="#6b7280", linestyle="--", linewidth=1.2, label=f"Cosine Threshold ({thresholds['layer2_min_cosine_similarity']:g})")
    ax2.axhline(thresholds["layer2_max_layer_rel_l2"], color="#059669", linestyle=":", linewidth=1.4, label=f"Max Layer Rel-L2 ({thresholds['layer2_max_layer_rel_l2']:g})")
    ax2.set_xlabel("Global Cosine Similarity (higher = looks benign)")
    ax2.set_ylabel("Max Layer Relative L2 (higher = targeted drift)")
    ax2.set_title("Cosine Similarity vs. Maximum Layer Drift")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)
    fig.suptitle(f"SGOD-P3-W08-A3: Update Metrics ({len(matrix)} Cases)")
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    outputs.append(fig2_path)

    return outputs


def _report_status(overall: dict[str, Any]) -> str:
    if overall["cases_passed"] == overall["total_cases"]:
        return "W08_SECURITY_MATRIX_VERIFIED_PENDING_W09_BLOCKCHAIN_DECISION"
    return "W08_SECURITY_MATRIX_FAILED_VERIFICATION"


def render_w08_markdown_report(summary: dict[str, Any]) -> str:
    """Render Vietnamese W08-A3 Security Metrics and Test Matrix Report dynamically."""
    matrix = summary["security_test_matrix"]
    kpis = summary["security_kpis"]
    overall = next(k for k in kpis if k["scope"] == "all_models")
    thr = summary["thresholds"]
    bypass_cases = [r for r in matrix if r["cosine_only_bypassed"]]
    titles = _model_titles(matrix)
    models = " và ".join(f"`{titles[key]}`" for key in EXPECTED_MODELS)
    drop_pp = thr["layer3_max_macro_f1_drop"] * 100

    lines: list[str] = [
        "# BÁO CÁO ĐỊNH NGHĨA CHỈ SỐ TEST SAI LỆCH VÀ MA TRẬN KIỂM THỬ BẢO MẬT (`SGOD-P3-W08-A3`)",
        "",
        "- **Nhiệm vụ:** `SGOD-P3-W08-A3` — Định nghĩa chỉ số test sai lệch và Security Test Matrix cho GĐ3",
        "- **Người thực hiện (Owner):** Nguyễn Thị Trúc Ngân (`A3` · `@trucngan1612`)",
        "- **Người rà soát đề xuất (Reviewer):** Trương Trọng Tấn (`A2` · `@trongtan0079`)",
        "- **Yêu cầu liên quan:** `REQ-09` · **Mốc dữ liệu:** `25/12/2026`",
        f"- **Trạng thái:** `{_report_status(overall)}`",
        "- **Tài liệu liên kết trong Nhóm A:** `reports/a1/week08/A1_W08_Weights_Threat_Model.md` (`PR #57`), `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md` (`PR #54`), `results/w08_a2/w08_a2_impact_matrix.csv` (`W08-A2`).",
        "",
        "---",
        "",
        "## 1. Tóm tắt điều hành & Nguyên tắc ranh giới bảo mật",
        "",
        f"Ma trận gồm `{len(matrix)}` ca trên `{summary['dataset_slice']}`, seed `{summary['seed']}`, với {models}.",
        "",
        f"- **Khớp thiết kế:** `{overall['cases_passed']}/{overall['total_cases']}` ca (`{overall['matrix_pass_rate']*100:.1f}%`).",
        f"- **HMDR:** L1 từ chối `{overall['tamper_detected']}/{overall['transit_tampering_cases']}` ca sửa đổi trên đường truyền (`{overall['l1_hash_mismatch_detection_rate']*100:.1f}%`).",
        f"- **Benign FRR:** Hệ thống từ chối nhầm `{overall['clean_rejected']}/{overall['clean_cases']}` cập nhật sạch (`{overall['benign_false_rejection_rate']*100:.1f}%`).",
        f"- **Integrity và Poisoning:** L1 từ chối `{overall['poison_stopped_by_l1']}/{overall['poisoning_cases_total']}` ca đầu độc (`{overall['l1_poisoning_detection_rate']*100:.1f}%`). Trong mô phỏng, client bị chiếm quyền có thể tính lại hash cho trọng số đã sửa. **Chỉ dùng SHA-256 và lưu hash trên Blockchain KHÔNG ngăn được Model Poisoning.**",
        f"- **Đầu độc nặng:** L2 hoặc L3 gắn cờ `{overall['severe_flagged']}/{overall['severe_poisoning_cases']}` ca (`{overall['l2_l3_severe_poisoning_detection_rate']*100:.1f}%`). Quyết định cách ly áp dụng cho `{overall['severe_quarantined']}/{overall['severe_poisoning_cases']}` ca (`{overall['severe_poisoning_quarantine_rate']*100:.1f}%`).",
        f"- **Nhiễu nhẹ:** Hệ thống chấp nhận `{overall['mild_accepted']}/{overall['mild_perturbation_cases']}` ca (`{overall['mild_perturbation_accept_rate']*100:.1f}%`).",
        "",
        "---",
        "",
        "## 2. Định nghĩa bộ chỉ số kiểm định sai lệch (Security Deviation Metrics)",
        "",
        "| Nhóm lớp | Mã chỉ số | Định nghĩa & Công thức | Ngưỡng đề xuất (`W08-A2`) | Vai trò bảo mật |",
        "|---|---|---|---|---|",
        f"| **Lớp 1 (Toàn vẹn)** | `HMDR` (Hash Mismatch Detection Rate) | Số ca sửa đổi trên đường truyền bị L1 từ chối chia cho tổng số ca sửa đổi trên đường truyền | `{thr['layer1_hash']}` | Kiểm tra tính toàn vẹn khi truyền |",
        f"| **Lớp 2 (Hình học trọng số)** | `Relative L2` | `‖w_cand - w_ref‖_2 / ‖w_ref‖_2` | `> {thr['layer2_max_relative_l2']:g}` | Phát hiện độ lệch cường độ toàn cục bất thường |",
        f"| **Lớp 2 (Hình học trọng số)** | `Cosine Similarity` | `cos(w_cand, w_ref)` trên vector trọng số phẳng | `< {thr['layer2_min_cosine_similarity']:g}` | Phát hiện đảo hướng cập nhật (`sign_flip`, nhiễu lớn) |",
        f"| **Lớp 2 (Hình học theo tầng)** | `Max Layer Rel-L2` | `max_l ‖w_cand^(l) - w_ref^(l)‖_2 / ‖w_ref^(l)‖_2` | `> {thr['layer2_max_layer_rel_l2']:g}` | Phát hiện độ lệch cục bộ ở từng tầng |",
        f"| **Lớp 3 (Hành vi đầu ra)** | `Prediction Flip Rate` | Tỷ lệ mẫu đổi nhãn dự đoán trên tập kiểm định tham chiếu | `> {thr['layer3_max_flip_rate']:g}` | Đo tác động trực tiếp lên quyết định phân loại IDS |",
        f"| **Lớp 3 (Hành vi đầu ra)** | `ΔMacro-F1` | `cand_macro_f1 - ref_macro_f1` | `< -{thr['layer3_max_macro_f1_drop']:g}` | Mức giảm vượt `{drop_pp:g}` điểm phần trăm |",
        f"| **Lớp 3 (Hành vi đầu ra)** | `Mean JS Divergence` | Trung bình phân kỳ Jensen–Shannon giữa phân bố xác suất ứng viên và chuẩn | `> {thr['layer3_max_js_divergence']:g}` | Phát hiện dịch chuyển phân bố xác suất ngay cả trước khi đổi nhãn hàng loạt |",
        "| **Giao thức (B1/B3/W09)** | `Replay Rejection Rate` | Tỷ lệ chặn gói trùng `update_id` / tái sử dụng `nonce` / sai `round_id` | `100%` (kỳ vọng giao thức) | Xác minh cục bộ trên `MockLedger` (`W08-B1`), chờ on-chain `W09` |",
        "",
        "---",
        "",
        "## 3. Tổng hợp KPI bảo mật theo mô hình",
        "",
        "| Phạm vi | Tổng ca | Khớp thiết kế | Benign FRR | L1 HMDR | L1 trên Poisoning | L2 hoặc L3 gắn cờ (nặng) | Cách ly (nặng) | Cosine-Only Bypass | ΔMacro-F1 tệ nhất | ΔDoS-FNR lớn nhất |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for k in kpis:
        lines.append(
            f"| `{k['scope']}` | {k['total_cases']} | {k['cases_passed']}/{k['total_cases']} ({k['matrix_pass_rate']*100:.1f}%) "
            f"| {k['benign_false_rejection_rate']*100:.1f}% "
            f"| {k['l1_hash_mismatch_detection_rate']*100:.1f}% "
            f"| {k['l1_poisoning_detection_rate']*100:.1f}% "
            f"| {k['l2_l3_severe_poisoning_detection_rate']*100:.1f}% "
            f"| {k['severe_poisoning_quarantine_rate']*100:.1f}% "
            f"| {k['cosine_only_bypass_cases']} "
            f"| {k['worst_severe_delta_macro_f1']*100:.2f} pp "
            f"| {k['max_severe_delta_dos_fnr']*100:+.2f} pp |"
        )

    lines.extend(
        [
            "",
            f"![Ma trận phát hiện 3 lớp trên {len(matrix)} trường hợp W08](../../../results/w08_a3/figures/fig1_w08_a3_three_layer_detection_matrix.png)",
            "",
            "![Suy giảm Macro-F1 và vùng vượt qua Cosine-only](../../../results/w08_a3/figures/fig2_w08_a3_poisoning_degradation_and_cosine_bypass.png)",
            "",
            "---",
            "",
            f"## 4. Ma trận kiểm thử bảo mật chi tiết (`{len(matrix)}` trường hợp)",
            "",
            "Số liệu và ngưỡng dùng độ chính xác của JSON W08-A2. CSV nguồn được đối chiếu ở 6 chữ số thập phân. Bảng dưới hiển thị 4 chữ số thập phân cho chỉ số hình học và 2 cho phần trăm, điểm phần trăm (pp). T/F biểu thị cờ bật/tắt. PASS yêu cầu quyết định đúng thiết kế và khớp các cờ theo thứ tự ưu tiên L1 trước L2/L3.",
            "",
            "| Mã ca | Mô hình | Kịch bản | Lớp tấn công | Rel-L2 | Cosine | MaxLayer-L2 | Flip Rate | ΔMacro-F1 | L1/L2/L3 | Quyết định | Kết quả |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )

    for r in matrix:
        flags = (
            f"{'T' if r['layer1_hash_rejected'] else 'F'}/"
            f"{'T' if r['layer2_weight_flagged'] else 'F'}/"
            f"{'T' if r['layer3_output_flagged'] else 'F'}"
        )
        lines.append(
            f"| `{r['case_id']}` | `{r['model_label']}` | `{r['scenario']}` | `{r['attack_class']}` "
            f"| {r['relative_l2']:.4f} | {r['cosine_similarity']:.4f} | {r['max_layer_rel_l2']:.4f} "
            f"| {r['prediction_flip_rate']*100:.2f}% | {r['delta_macro_f1']*100:+.2f} pp "
            f"| `{flags}` | `{r['actual_action']}` | `{r['verdict']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Phân tích phát hiện `Cosine-Only Bypass` & Giới hạn an toàn",
            "",
            f"Có `{len(bypass_cases)}` ca đầu độc nặng với `cosine_similarity >= {thr['layer2_min_cosine_similarity']:g}`. Riêng tiêu chí cosine không gắn cờ các ca này.",
            "",
        ]
    )

    for r in bypass_cases:
        lines.append(
            f"  - **`{r['model_label']}` / `{r['scenario']}`** — `{r['changed_param_ratio']*100:.2f}%` tham số thay đổi, `cosine_similarity = {r['cosine_similarity']:.6f}`, `max_layer_rel_l2 = {r['max_layer_rel_l2']:.6f}`, `prediction_flip_rate = {r['prediction_flip_rate']*100:.2f}%`, `ΔMacro-F1 = {r['delta_macro_f1']*100:+.2f} pp`. Cờ L2/L3 là `{r['layer2_weight_flagged']}/{r['layer3_output_flagged']}`. Quyết định `{r['actual_action']}`."
        )

    lines.extend(
        [
            "- **Giới hạn an toàn & phạm vi chưa hoàn tất (chờ GĐ3 `W09`):**",
            f"  1. Bộ ngưỡng L2/L3 mới được khảo sát trên `{len(matrix)}` ca mô phỏng với tập `{summary['dataset_slice']}`. Cần kiểm định độc lập và xin phê duyệt Mentor trước khi khóa ngưỡng vận hành trực tuyến.",
            "  2. Cơ chế `L1` trong `W08-A2` mang tính kiểm định mô phỏng cục bộ; phương án nền tảng Blockchain (`Fabric` vs mô phỏng) và hợp đồng hash cuối cùng giữa `B+C` (`#58`, `#63`, `#66`) chưa được Mentor chốt và chưa triển khai Smart Contract on-chain.",
            "  3. `FLServer` hiện chưa tích hợp chữ ký số bất đối xứng (chống giả mạo danh tính `participant_id`) và chưa gọi trực tuyến `W08-A2`/`W08-B1` trước `fedavg()` — đây là mục tiêu tích hợp trọng tâm của `W09`.",
            "  4. **Khả năng tái lập:** Chạy trực tiếp `python scripts/w08_a3/run_w08_a3_security_matrix.py` để tái tạo toàn bộ CSV, JSON, 2 biểu đồ PNG và `results/w08_a3/SHA256SUMS.txt`.",
            "",
        ]
    )
    return "\n".join(lines)


def write_sha256sums(out_root: Path, tracked_rel_paths: list[str], sha_path: Path) -> dict[str, str]:
    """Write deterministic SHA256SUMS.txt with POSIX relative paths and LF endings."""
    sha_path.parent.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    lines: list[str] = []
    for rel in sorted(tracked_rel_paths):
        full = out_root / rel
        if not full.is_file():
            raise MissingArtifactError(f"MISSING_TRACKED_FILE_FOR_SHA: {rel}")
        digest = _sha256_file(full)
        hashes[rel] = digest
        lines.append(f"{digest}  {rel}")
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return hashes


def run_w08_a3_pipeline(repo_root: Path, out_root: Path) -> dict[str, Any]:
    """Execute full W08-A3 security metrics & matrix generation from verified W08-A2 artifacts."""
    p_matrix = repo_root / "results/w08_a2/w08_a2_impact_matrix.csv"
    p_summary = repo_root / "results/w08_a2/w08_a2_impact_summary.json"

    matrix, meta = build_security_test_matrix(p_matrix, p_summary)
    kpis = compute_security_kpis(matrix)

    res_dir = out_root / "results/w08_a3"
    fig_dir = res_dir / "figures"
    rep_dir = out_root / "reports/a3/week08"
    res_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(res_dir / "w08_a3_security_metrics_summary.csv", kpis)
    _write_csv(res_dir / "w08_a3_security_test_matrix.csv", matrix)

    fig_paths = generate_w08_figures(matrix, meta["thresholds"], fig_dir)

    summary: dict[str, Any] = {
        "task_id": "SGOD-P3-W08-A3",
        "version": "1.1",
        "owner": "A3 (Nguyen Thi Truc Ngan)",
        "reviewer": "A2 (Truong Trong Tan)",
        "requirement": "REQ-09",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "report_status": _report_status(next(k for k in kpis if k["scope"] == "all_models")),
        "dataset_slice": meta["dataset_slice"],
        "seed": meta["seed"],
        "thresholds": meta["thresholds"],
        "upstream_provenance": {
            "w08_a2_impact_matrix_csv": {
                "path": "results/w08_a2/w08_a2_impact_matrix.csv",
                "sha256": _sha256_file(p_matrix),
            },
            "w08_a2_impact_summary_json": {
                "path": "results/w08_a2/w08_a2_impact_summary.json",
                "sha256": _sha256_file(p_summary),
            },
        },
        "security_kpis": kpis,
        "security_test_matrix": matrix,
        "pending_w09_items": [
            {
                "id": "W08-A3-PEND-01",
                "item": "Mentor decision on Blockchain platform (Hyperledger Fabric vs simulation) and final B+C hash contract",
                "status": "PENDING_MENTOR_AND_BC_ALIGNMENT",
            },
            {
                "id": "W08-A3-PEND-02",
                "item": "Online integration of W08-A2 SecurityGate, W08-B1 ledger, and client digital signatures into FLServer",
                "status": "PENDING_W09_IMPLEMENTATION",
            },
        ],
        "figures": [p.relative_to(out_root).as_posix() for p in fig_paths],
    }

    (res_dir / "w08_a3_security_matrix_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (rep_dir / "A3_W08_Security_Metrics_and_Test_Matrix.md").write_text(
        render_w08_markdown_report(summary),
        encoding="utf-8",
        newline="\n",
    )
    return summary
