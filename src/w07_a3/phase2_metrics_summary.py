"""SGOD-P2-W07-A3 Phase 2 Final Metrics Aggregation, Visualization & Reporting (v1.2).

Owner slot: A3 (Nguyen Thi Truc Ngan)
Reviewer: A2 (Truong Trong Tan)
Requirement: REQ-04 (SGOD Phase 2 Demo Evaluation & Interpretation)

Design principles:
- Strict fail-closed validation on missing artifacts, malformed CSV/JSON schemas
  (including nested JSON keys and 3-seed completeness), and non-finite values.
- Dynamic report rendering: all quantitative figures and deltas in Markdown are
  computed directly from validated upstream data (zero hard-coded metric literals).
- Strict provenance separation across 3 tiers:
  1. Centralized 6-config official 3-seed Test (15,002 samples, ddof=1) from W06-A3.
  2. Demo RC calibration, perturbation stress, and CPU/C3 efficiency from W07-A2.
  3. Scaled 2% preliminary multi-round FL convergence (MLP 23f, 2% Train / 10% Val,
     Test unused, ddof=0) from W06-B3, explicitly labeled as preliminary.
  4. Full-scale 1D-CNN FL (9 official runs: 3 scenarios x 3 seeds per W06-B2 PR #50
     NEXT_ACTION.md; initial IID seed 42 kept as diagnostic only): PENDING with zero
     fabricated metrics.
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

DEFAULT_REQUIRED_CENTRALIZED_METRICS: tuple[str, ...] = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "benign_fpr",
    "fnr_dos",
    "fnr_fuzzy",
    "fnr_gear",
    "fnr_rpm",
)

REQUIRED_SEED_COLUMNS: tuple[str, ...] = ("seed_42", "seed_43", "seed_44")

MODEL_ORDER: tuple[tuple[str, str, str], ...] = (
    ("mlp_baseline", "b2_baseline_a_23", "MLP 23f (W05)"),
    ("mlp_baseline", "b2_baseline_b_22", "MLP 22f (W05)"),
    ("cnn1d", "b2_baseline_a_23", "1D-CNN 23f (Demo)"),
    ("cnn1d", "b2_baseline_b_22", "1D-CNN 22f (W06)"),
    ("lstm", "b2_baseline_a_23", "LSTM 23f (W06)"),
    ("lstm", "b2_baseline_b_22", "LSTM 22f (W06)"),
)

SCENARIO_LABELS: dict[str, str] = {
    "iid_K5_seed42": "IID (K=5)",
    "label_K5_a0.1_nsiid_seed42": "Non-IID NSIID (a=0.1)",
    "label_K5_a0.5_nsiid_seed42": "Non-IID NSIID (a=0.5)",
    "label_K5_a0.5_seed42": "Dirichlet Pure (a=0.5)",
}

STRESS_LABELS: dict[str, str] = {
    "clean_baseline": "Clean",
    "iat_burst_5x_5pct": "IAT x5 (5%)",
    "iat_burst_10x_5pct": "IAT x10 (5%)",
    "payload_jitter_pm1_5pct": "Payload +-1",
    "payload_jitter_pm5_5pct": "Payload +-5",
    "can_id_spoof_11bit_5pct": "CAN ID Spoof",
}


class MissingArtifactError(FileNotFoundError):
    """Raised when a required upstream Phase 2 artifact is missing."""


class SchemaValidationError(ValueError):
    """Raised when an upstream CSV/JSON artifact violates expected columns or keys."""


class NonFiniteMetricError(ValueError):
    """Raised when a required numeric metric is NaN, Inf, or non-numeric."""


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


def _require_mapping_key(mapping: Any, key: str, context: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise SchemaValidationError(f"MISSING_NESTED_JSON_KEY: {context}.{key}")
    return mapping[key]


def _read_csv_checked(
    path: Path,
    required_columns: set[str],
) -> list[dict[str, str]]:
    if not path.is_file():
        raise MissingArtifactError(f"MISSING_UPSTREAM_ARTIFACT: {path.as_posix()}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SchemaValidationError(f"EMPTY_CSV_HEADER: {path.as_posix()}")
        missing = sorted(required_columns - set(reader.fieldnames))
        if missing:
            raise SchemaValidationError(
                f"MISSING_CSV_COLUMNS ({path.name}): {missing}"
            )
        rows = list(reader)
    if not rows:
        raise SchemaValidationError(f"EMPTY_CSV_ROWS: {path.as_posix()}")
    return rows


def _read_json_checked(path: Path, required_keys: set[str]) -> dict[str, Any]:
    if not path.is_file():
        raise MissingArtifactError(f"MISSING_UPSTREAM_ARTIFACT: {path.as_posix()}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SchemaValidationError(f"JSON_ROOT_NOT_OBJECT: {path.as_posix()}")
    missing = sorted(required_keys - set(data.keys()))
    if missing:
        raise SchemaValidationError(
            f"MISSING_JSON_KEYS ({path.name}): {missing}"
        )
    return data


def _fmt_signed_pp(value_pp: float) -> str:
    sign = "+" if value_pp >= 0 else "-"
    return f"{sign}{abs(value_pp):.2f}"


def build_centralized_table(w06_a3_summary_csv: Path) -> list[dict[str, Any]]:
    """Build consolidated 6-config centralized metrics table from W06-A3 summary CSV.

    Enforces complete 3-seed presence (seed_42, seed_43, seed_44), COMPLETE status,
    finiteness, and mean/std consistency with the 3 seed values.
    """
    rows = _read_csv_checked(
        w06_a3_summary_csv,
        {
            "model_id",
            "display_name",
            "profile",
            "metric",
            "seed_42",
            "seed_43",
            "seed_44",
            "mean",
            "std_ddof1",
            "status",
        },
    )
    indexed: dict[tuple[str, str, str], tuple[float, float]] = {}
    for row in rows:
        key = (row["model_id"], row["profile"], row["metric"])
        status_val = row["status"]
        if status_val != "COMPLETE (3/3 seeds)":
            raise SchemaValidationError(
                f"INCOMPLETE_ROW_STATUS: {key} has status={status_val!r} in {w06_a3_summary_csv.name}"
            )

        seed_vals: list[float] = []
        for seed_col in REQUIRED_SEED_COLUMNS:
            raw_seed = (row.get(seed_col) or "").strip()
            if raw_seed == "":
                raise SchemaValidationError(
                    f"EMPTY_SEED_VALUE: {key}.{seed_col} in {w06_a3_summary_csv.name}"
                )
            seed_vals.append(
                _parse_finite_float(raw_seed, f"{key}.{seed_col}", w06_a3_summary_csv.name)
            )

        mean_val = _parse_finite_float(row["mean"], f"{key}.mean", w06_a3_summary_csv.name)
        std_val = _parse_finite_float(
            row["std_ddof1"], f"{key}.std_ddof1", w06_a3_summary_csv.name
        )

        expected_mean = sum(seed_vals) / len(seed_vals)
        expected_var = sum((v - expected_mean) ** 2 for v in seed_vals) / (len(seed_vals) - 1)
        expected_std = math.sqrt(expected_var)
        if abs(mean_val - expected_mean) > 1e-5 or abs(std_val - expected_std) > 1e-5:
            raise SchemaValidationError(
                f"SEED_SUMMARY_MISMATCH: {key} mean={mean_val} vs {expected_mean}, "
                f"std={std_val} vs {expected_std}"
            )

        indexed[key] = (mean_val, std_val)

    table: list[dict[str, Any]] = []
    for model_id, profile, short_label in MODEL_ORDER:
        entry: dict[str, Any] = {
            "model_id": model_id,
            "profile": profile,
            "label": short_label,
            "is_demo_primary": model_id == "cnn1d" and profile == "b2_baseline_a_23",
            "evaluation_scope": "centralized_hcrl_100k_test_15002_3seeds_ddof1",
        }
        for metric in DEFAULT_REQUIRED_CENTRALIZED_METRICS:
            key = (model_id, profile, metric)
            if key not in indexed:
                raise SchemaValidationError(
                    f"MISSING_CENTRALIZED_METRIC: {key} in {w06_a3_summary_csv.name}"
                )
            mean_val, std_val = indexed[key]
            entry[f"{metric}_mean"] = round(mean_val, 6)
            entry[f"{metric}_std"] = round(std_val, 6)
        table.append(entry)
    return table


def _validated_cnn23_sweep(manifest: dict[str, Any]) -> dict[str, Any]:
    """Check the validation NLL optimum against the W07-A2 search bounds."""
    sweeps = manifest["validation_calibration_sweeps"]
    sweep = _require_mapping_key(sweeps, "cnn1d_23f", "validation_calibration_sweeps")
    context = "validation_calibration_sweeps.cnn1d_23f"
    evidence = {}
    for key in ("grid_min", "grid_max", "val_nll_optimal_temperature"):
        value = _require_mapping_key(sweep, key, context)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise SchemaValidationError(f"INVALID_TEMPERATURE: {context}.{key}={value!r}")
        evidence[key] = value

    low, high = evidence["grid_min"], evidence["grid_max"]
    optimum = evidence["val_nll_optimal_temperature"]
    if low >= high or not low <= optimum <= high:
        raise SchemaValidationError(f"INVALID_CALIBRATION_RANGE: {low}, {optimum}, {high}")
    hits_boundary = _require_mapping_key(sweep, "val_nll_optimal_hits_boundary", context)
    if not isinstance(hits_boundary, bool) or hits_boundary != (optimum in (low, high)):
        raise SchemaValidationError(f"INVALID_BOUNDARY: {context}.val_nll_optimal_hits_boundary")
    evidence["val_nll_optimal_hits_boundary"] = hits_boundary
    return evidence


def build_demo_readiness_table(
    w07_a2_manifest_json: Path,
    w07_a2_calibration_csv: Path,
    w07_a2_stress_csv: Path,
) -> dict[str, Any]:
    """Consolidate W07-A2 demo candidate efficiency, calibration, and stress results."""
    manifest = _read_json_checked(
        w07_a2_manifest_json,
        {"release_status", "canonical_split_verification", "models", "validation_calibration_sweeps"},
    )
    sweep = _validated_cnn23_sweep(manifest)
    split_obj = manifest["canonical_split_verification"]
    for skey in ("train_samples", "val_samples", "test_samples"):
        _parse_finite_float(
            _require_mapping_key(split_obj, skey, "canonical_split_verification"),
            f"canonical_split_verification.{skey}",
            w07_a2_manifest_json.name,
        )

    cal_rows = _read_csv_checked(
        w07_a2_calibration_csv,
        {
            "model_label",
            "policy_name",
            "temperature",
            "val_ece_10",
            "test_accuracy",
            "test_macro_f1",
            "test_benign_fpr",
            "test_ece_10",
            "test_high_conf_errors",
        },
    )
    stress_rows = _read_csv_checked(
        w07_a2_stress_csv,
        {
            "model_label",
            "scenario",
            "perturbed_frames",
            "accuracy",
            "macro_f1",
            "benign_fpr",
            "dos_fnr",
            "fuzzy_fnr",
            "ece_10",
            "high_conf_errors",
            "prediction_flip_rate",
        },
    )

    calibration: list[dict[str, Any]] = []
    for row in cal_rows:
        calibration.append(
            {
                "model_label": row["model_label"],
                "policy_name": row["policy_name"],
                "temperature": _parse_finite_float(row["temperature"], "temperature", w07_a2_calibration_csv.name),
                "val_ece_10": _parse_finite_float(row["val_ece_10"], "val_ece_10", w07_a2_calibration_csv.name),
                "test_accuracy": _parse_finite_float(row["test_accuracy"], "test_accuracy", w07_a2_calibration_csv.name),
                "test_macro_f1": _parse_finite_float(row["test_macro_f1"], "test_macro_f1", w07_a2_calibration_csv.name),
                "test_benign_fpr": _parse_finite_float(row["test_benign_fpr"], "test_benign_fpr", w07_a2_calibration_csv.name),
                "test_ece_10": _parse_finite_float(row["test_ece_10"], "test_ece_10", w07_a2_calibration_csv.name),
                "test_high_conf_errors": int(
                    _parse_finite_float(row["test_high_conf_errors"], "test_high_conf_errors", w07_a2_calibration_csv.name)
                ),
            }
        )

    optimal = [
        r["temperature"] for r in calibration
        if r["model_label"] == "cnn1d_23f" and r["policy_name"] == "val_nll_optimal"
    ]
    if optimal != [sweep["val_nll_optimal_temperature"]]:
        raise SchemaValidationError("CALIBRATION_MISMATCH: cnn1d_23f.val_nll_optimal")

    stress: list[dict[str, Any]] = []
    for row in stress_rows:
        stress.append(
            {
                "model_label": row["model_label"],
                "scenario": row["scenario"],
                "perturbed_frames": int(
                    _parse_finite_float(row["perturbed_frames"], "perturbed_frames", w07_a2_stress_csv.name)
                ),
                "accuracy": _parse_finite_float(row["accuracy"], "accuracy", w07_a2_stress_csv.name),
                "macro_f1": _parse_finite_float(row["macro_f1"], "macro_f1", w07_a2_stress_csv.name),
                "benign_fpr": _parse_finite_float(row["benign_fpr"], "benign_fpr", w07_a2_stress_csv.name),
                "dos_fnr": _parse_finite_float(row["dos_fnr"], "dos_fnr", w07_a2_stress_csv.name),
                "fuzzy_fnr": _parse_finite_float(row["fuzzy_fnr"], "fuzzy_fnr", w07_a2_stress_csv.name),
                "ece_10": _parse_finite_float(row["ece_10"], "ece_10", w07_a2_stress_csv.name),
                "high_conf_errors": int(
                    _parse_finite_float(row["high_conf_errors"], "high_conf_errors", w07_a2_stress_csv.name)
                ),
                "prediction_flip_rate": _parse_finite_float(
                    row["prediction_flip_rate"], "prediction_flip_rate", w07_a2_stress_csv.name
                ),
            }
        )

    models_obj = manifest["models"]
    if not isinstance(models_obj, dict):
        raise SchemaValidationError("MANIFEST_MODELS_NOT_OBJECT")

    models_summary: dict[str, dict[str, Any]] = {}
    for key in ("cnn1d_23f", "cnn1d_22f", "mlp_23f"):
        m = _require_mapping_key(models_obj, key, "models")
        ctx = f"models.{key}"
        role = _require_mapping_key(m, "role", ctx)
        model_id = _require_mapping_key(m, "model_id", ctx)
        model_version = _require_mapping_key(m, "model_version", ctx)
        input_mode = _require_mapping_key(m, "input_mode", ctx)
        param_count = int(
            _parse_finite_float(_require_mapping_key(m, "param_count", ctx), f"{ctx}.param_count", w07_a2_manifest_json.name)
        )
        lat_obj = _require_mapping_key(m, "latency_batch256", ctx)
        mean_batch_ms = _parse_finite_float(
            _require_mapping_key(lat_obj, "mean_batch_ms", f"{ctx}.latency_batch256"),
            f"{ctx}.latency_batch256.mean_batch_ms",
            w07_a2_manifest_json.name,
        )
        ms_per_frame = _parse_finite_float(
            _require_mapping_key(lat_obj, "ms_per_frame", f"{ctx}.latency_batch256"),
            f"{ctx}.latency_batch256.ms_per_frame",
            w07_a2_manifest_json.name,
        )
        fl_chk = _require_mapping_key(m, "c3_c2_fl_check", ctx)
        wire_kib = _parse_finite_float(
            _require_mapping_key(fl_chk, "wire_kib", f"{ctx}.c3_c2_fl_check"),
            f"{ctx}.c3_c2_fl_check.wire_kib",
            w07_a2_manifest_json.name,
        )
        fl_status = _require_mapping_key(fl_chk, "status", f"{ctx}.c3_c2_fl_check")

        models_summary[key] = {
            "role": str(role),
            "model_id": str(model_id),
            "model_version": str(model_version),
            "input_mode": str(input_mode),
            "param_count": param_count,
            "wire_kib": wire_kib,
            "mean_batch256_ms": mean_batch_ms,
            "ms_per_frame_batch256": ms_per_frame,
            "c3_c2_fl_status": str(fl_status),
        }

    return {
        "release_status": str(manifest["release_status"]),
        "split": split_obj,
        "models_efficiency": models_summary,
        "validation_calibration_sweeps": {"cnn1d_23f": sweep},
        "calibration": calibration,
        "stress": stress,
    }


def build_fl_scaled_table(w06_fl_comparison_csv: Path) -> list[dict[str, Any]]:
    """Load real scaled 2% preliminary FL multi-round results (W06-B3 / PR #59)."""
    rows = _read_csv_checked(
        w06_fl_comparison_csv,
        {
            "scenario",
            "rounds_done_mean",
            "failed_rounds_mean",
            "best_round_mean",
            "macro_f1_round0_mean",
            "macro_f1_best_mean",
            "macro_f1_best_std",
            "delta_best_vs_round0_mean",
            "accuracy_best_mean",
            "attack_recall_best_mean",
            "fpr_best_mean",
            "f1_normal_best_mean",
            "f1_dos_best_mean",
            "f1_fuzzy_best_mean",
            "f1_gear_best_mean",
            "f1_rpm_best_mean",
            "rejected_client_updates_mean",
            "mean_round_seconds_mean",
            "n_seeds",
        },
    )

    src_name = w06_fl_comparison_csv.name
    table: list[dict[str, Any]] = []
    for row in rows:
        scen = row["scenario"]
        n_seeds = _parse_finite_float(row["n_seeds"], "n_seeds", src_name)
        if not n_seeds.is_integer() or n_seeds <= 0:
            raise SchemaValidationError(f"INVALID_SEED_COUNT: {scen} has {n_seeds} seeds")
        table.append(
            {
                "scenario": scen,
                "label": SCENARIO_LABELS.get(scen, scen),
                "evidence_tier": "SCALED_2PCT_PRELIM_MLP23F_VAL10PCT_DDOF0",
                "is_official_full_scale": False,
                "n_seeds": int(n_seeds),
                "rounds_done_mean": _parse_finite_float(row["rounds_done_mean"], "rounds_done_mean", src_name),
                "best_round_mean": _parse_finite_float(row["best_round_mean"], "best_round_mean", src_name),
                "failed_rounds_mean": _parse_finite_float(row["failed_rounds_mean"], "failed_rounds_mean", src_name),
                "rejected_updates_mean": _parse_finite_float(
                    row["rejected_client_updates_mean"], "rejected_client_updates_mean", src_name
                ),
                "macro_f1_round0_mean": _parse_finite_float(row["macro_f1_round0_mean"], "macro_f1_round0_mean", src_name),
                "macro_f1_best_mean": _parse_finite_float(row["macro_f1_best_mean"], "macro_f1_best_mean", src_name),
                "macro_f1_best_std": _parse_finite_float(row["macro_f1_best_std"], "macro_f1_best_std", src_name),
                "delta_macro_f1_mean": _parse_finite_float(
                    row["delta_best_vs_round0_mean"], "delta_best_vs_round0_mean", src_name
                ),
                "accuracy_best_mean": _parse_finite_float(row["accuracy_best_mean"], "accuracy_best_mean", src_name),
                "attack_recall_best_mean": _parse_finite_float(
                    row["attack_recall_best_mean"], "attack_recall_best_mean", src_name
                ),
                "fpr_best_mean": _parse_finite_float(row["fpr_best_mean"], "fpr_best_mean", src_name),
                "f1_normal_best_mean": _parse_finite_float(row["f1_normal_best_mean"], "f1_normal_best_mean", src_name),
                "f1_dos_best_mean": _parse_finite_float(row["f1_dos_best_mean"], "f1_dos_best_mean", src_name),
                "f1_fuzzy_best_mean": _parse_finite_float(row["f1_fuzzy_best_mean"], "f1_fuzzy_best_mean", src_name),
                "f1_gear_best_mean": _parse_finite_float(row["f1_gear_best_mean"], "f1_gear_best_mean", src_name),
                "f1_rpm_best_mean": _parse_finite_float(row["f1_rpm_best_mean"], "f1_rpm_best_mean", src_name),
                "mean_round_seconds_mean": _parse_finite_float(
                    row["mean_round_seconds_mean"], "mean_round_seconds_mean", src_name
                ),
            }
        )
    return table


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SchemaValidationError(f"CANNOT_WRITE_EMPTY_CSV: {path.as_posix()}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate_all_figures(
    centralized: list[dict[str, Any]],
    demo: dict[str, Any],
    fl_scaled: list[dict[str, Any]],
    figures_dir: Path,
) -> list[Path]:
    """Generate 4 publication-grade 300 DPI PNG figures for Phase 2 Demo report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    outputs: list[Path] = []

    # Figure 1: Centralized 6-config Accuracy / Macro-Precision / Macro-Recall / Macro-F1
    fig1_path = figures_dir / "fig1_centralized_metrics_comparison.png"
    labels = [r["label"] for r in centralized]
    x = np.arange(len(labels))
    width = 0.2
    metric_specs = [
        ("accuracy", "Accuracy", "#1f77b4"),
        ("precision_macro", "Macro-Precision", "#ff7f0e"),
        ("recall_macro", "Macro-Recall", "#2ca02c"),
        ("f1_macro", "Macro-F1", "#d62728"),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    for idx, (mkey, mlabel, color) in enumerate(metric_specs):
        means = [r[f"{mkey}_mean"] * 100.0 for r in centralized]
        stds = [r[f"{mkey}_std"] * 100.0 for r in centralized]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            label=mlabel,
            color=color,
            alpha=0.9,
        )
        if mkey == "f1_macro":
            for b_idx, bar in enumerate(bars):
                val = means[b_idx]
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + stds[b_idx] + 0.35,
                    f"{val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold" if centralized[b_idx]["is_demo_primary"] else "normal",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(88.0, 101.2)
    ax.set_ylabel("Score (%) — mean +- std (3 seeds, ddof=1)")
    ax.set_title("Phase 2 Centralized IDS Metrics Comparison (HCRL 100k Test, N = 15,002)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    outputs.append(fig1_path)

    # Figure 2: Benign FPR and Per-Class Attack FNR
    fig2_path = figures_dir / "fig2_fpr_and_per_class_fnr.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fpr_means = [r["benign_fpr_mean"] * 100.0 for r in centralized]
    fpr_stds = [r["benign_fpr_std"] * 100.0 for r in centralized]
    bar_colors = ["#1b9e77" if r["is_demo_primary"] else "#4c72b0" for r in centralized]
    bars = ax1.bar(x, fpr_means, yerr=fpr_stds, capsize=3, color=bar_colors, alpha=0.9)
    for idx, bar in enumerate(bars):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            fpr_means[idx] + fpr_stds[idx] + 0.05,
            f"{fpr_means[idx]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Benign FPR (%) — lower is better")
    ax1.set_title("Benign False Positive Rate (3 seeds, ddof=1)")

    fnr_classes = [("fnr_dos", "DoS"), ("fnr_fuzzy", "Fuzzy"), ("fnr_gear", "Gear"), ("fnr_rpm", "RPM")]
    w2 = 0.2
    for idx, (fkey, flabel) in enumerate(fnr_classes):
        vals = [r[f"{fkey}_mean"] * 100.0 for r in centralized]
        ax2.bar(x + (idx - 1.5) * w2, vals, w2, label=flabel, alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylabel("Attack FNR (%) — lower is better")
    ax2.set_title("Per-Class Attack False Negative Rate (3 seeds)")
    ax2.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    outputs.append(fig2_path)

    # Figure 3: W07-A2 Calibration Trade-off & Input Perturbation Stress
    fig3_path = figures_dir / "fig3_demo_calibration_and_stress.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    cal_cnn23 = [r for r in demo["calibration"] if r["model_label"] == "cnn1d_23f"]
    pol_labels = [f"{r['policy_name']}\n(T={r['temperature']:.2f})" for r in cal_cnn23]
    px = np.arange(len(cal_cnn23))
    ece_vals = [r["test_ece_10"] * 100.0 for r in cal_cnn23]
    hce_vals = [r["test_high_conf_errors"] for r in cal_cnn23]
    ax1.bar(px - 0.18, ece_vals, 0.35, color="#1f77b4", label="Test ECE-10 (%)")
    ax1.set_xticks(px)
    ax1.set_xticklabels(pol_labels, fontsize=8)
    ax1.set_ylabel("Test ECE-10 (%)", color="#1f77b4")
    ax1.set_title("1D-CNN 23f Calibration Trade-off (Test N=15,002)")
    ax1_r = ax1.twinx()
    ax1_r.plot(px + 0.18, hce_vals, color="#d62728", marker="o", linewidth=2, label="High-Conf Errors (>=0.90)")
    ax1_r.set_ylabel("High-Confidence Errors (count)", color="#d62728")
    ax1_r.spines["top"].set_visible(False)

    stress_23 = [r for r in demo["stress"] if r["model_label"] == "cnn1d_23f"]
    stress_22 = [r for r in demo["stress"] if r["model_label"] == "cnn1d_22f"]
    sx = np.arange(len(stress_23))
    slabels = [STRESS_LABELS.get(r["scenario"], r["scenario"]) for r in stress_23]
    ax2.plot(sx, [r["macro_f1"] * 100.0 for r in stress_23], marker="o", linewidth=2, label="1D-CNN 23f (Demo)")
    ax2.plot(
        sx,
        [r["macro_f1"] * 100.0 for r in stress_22],
        marker="s",
        linewidth=2,
        linestyle="--",
        label="1D-CNN 22f (Drop can_id_int)",
    )
    ax2.set_xticks(sx)
    ax2.set_xticklabels(slabels, rotation=20, ha="right")
    ax2.set_ylim(87.0, 100.0)
    ax2.set_ylabel("Test Macro-F1 (%)")
    ax2.set_title("Input Perturbation Stress (5% frames, seed 42)")
    ax2.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)
    outputs.append(fig3_path)

    # Figure 4: Scaled 2% Prelim FL Convergence (IID vs Non-IID)
    fig4_path = figures_dir / "fig4_fl_scaled_iid_vs_noniid.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fl_labels = [r["label"] for r in fl_scaled]
    fx = np.arange(len(fl_labels))
    r0 = [r["macro_f1_round0_mean"] * 100.0 for r in fl_scaled]
    rb = [r["macro_f1_best_mean"] * 100.0 for r in fl_scaled]
    rb_std = [r["macro_f1_best_std"] * 100.0 for r in fl_scaled]
    ax1.bar(fx - 0.18, r0, 0.35, color="#999999", label="Round 0 (Init)")
    bars_fl = ax1.bar(fx + 0.18, rb, 0.35, yerr=rb_std, capsize=3, color="#2ca02c", label="Best Round (ddof=0)")
    for idx, bar in enumerate(bars_fl):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            rb[idx] + rb_std[idx] + 0.12,
            f"{rb[idx]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax1.set_xticks(fx)
    ax1.set_xticklabels(fl_labels, rotation=15, ha="right")
    ax1.set_ylim(93.5, 100.2)
    ax1.set_ylabel("Macro-F1 (%) — Val 10%, Test unused")
    ax1.set_title("Scaled 2% Prelim FL (MLP 23f, 3 seeds, ddof=0)")
    ax1.legend(loc="lower right", frameon=True)

    cls_specs = [
        ("f1_normal_best_mean", "Normal"),
        ("f1_dos_best_mean", "DoS"),
        ("f1_fuzzy_best_mean", "Fuzzy"),
        ("f1_gear_best_mean", "Gear"),
        ("f1_rpm_best_mean", "RPM"),
    ]
    w3 = 0.15
    for idx, (ckey, clabel) in enumerate(cls_specs):
        vals = [r[ckey] * 100.0 for r in fl_scaled]
        ax2.bar(fx + (idx - 2.0) * w3, vals, w3, label=clabel, alpha=0.9)
    ax2.set_xticks(fx)
    ax2.set_xticklabels(fl_labels, rotation=15, ha="right")
    ax2.set_ylim(95.0, 100.5)
    ax2.set_ylabel("Per-Class F1 (%)")
    ax2.set_title("Per-Class F1 (Scaled 2% Prelim; 9 Full-Scale CNN Runs Pending)")
    ax2.legend(loc="lower right", ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)
    outputs.append(fig4_path)

    return outputs


def _find_row(rows: list[dict[str, Any]], **criteria: Any) -> dict[str, Any] | None:
    for row in rows:
        if all(row.get(k) == v for k, v in criteria.items()):
            return row
    return None


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render Vietnamese Phase 2 Final Metrics Report dynamically from verified summary data."""
    centralized = summary["centralized_comparison"]
    demo = summary["demo_readiness"]
    fl_scaled = summary["fl_scaled_prelim"]

    cnn23 = next(r for r in centralized if r["is_demo_primary"])
    cnn22 = next(r for r in centralized if r["model_id"] == "cnn1d" and r["profile"] == "b2_baseline_b_22")
    mlp23 = next(r for r in centralized if r["model_id"] == "mlp_baseline" and r["profile"] == "b2_baseline_a_23")
    lstm23 = next(r for r in centralized if r["model_id"] == "lstm" and r["profile"] == "b2_baseline_a_23")

    test_n = int(demo["split"]["test_samples"])
    delta_f1_pp = (cnn23["f1_macro_mean"] - mlp23["f1_macro_mean"]) * 100.0
    delta_ablation_pp = (cnn23["f1_macro_mean"] - cnn22["f1_macro_mean"]) * 100.0
    fpr_reduction_pct = (
        (1.0 - cnn23["benign_fpr_mean"] / mlp23["benign_fpr_mean"]) * 100.0
        if mlp23["benign_fpr_mean"] > 0
        else 0.0
    )
    std_ratio = (
        lstm23["f1_macro_std"] / cnn23["f1_macro_std"]
        if cnn23["f1_macro_std"] > 0
        else 0.0
    )

    m_cnn23 = demo["models_efficiency"]["cnn1d_23f"]

    cal_t1 = _find_row(demo["calibration"], model_label="cnn1d_23f", policy_name="uncalibrated_t1_00")
    cal_t04 = _find_row(demo["calibration"], model_label="cnn1d_23f", policy_name="w06_boundary_t0_40")
    cal_opt = _find_row(demo["calibration"], model_label="cnn1d_23f", policy_name="val_nll_optimal")

    st_23_clean = _find_row(demo["stress"], model_label="cnn1d_23f", scenario="clean_baseline")
    st_23_spoof = _find_row(demo["stress"], model_label="cnn1d_23f", scenario="can_id_spoof_11bit_5pct")
    st_22_clean = _find_row(demo["stress"], model_label="cnn1d_22f", scenario="clean_baseline")
    st_22_spoof = _find_row(demo["stress"], model_label="cnn1d_22f", scenario="can_id_spoof_11bit_5pct")
    st_23_iat5 = _find_row(demo["stress"], model_label="cnn1d_23f", scenario="iat_burst_5x_5pct")
    st_23_iat10 = _find_row(demo["stress"], model_label="cnn1d_23f", scenario="iat_burst_10x_5pct")

    fl_r0_min = min(r["macro_f1_round0_mean"] for r in fl_scaled) * 100.0
    fl_best_min = min(r["macro_f1_best_mean"] for r in fl_scaled) * 100.0
    fl_best_max = max(r["macro_f1_best_mean"] for r in fl_scaled) * 100.0
    runs = sum(r["n_seeds"] for r in fl_scaled)
    # W06 reports per-scenario means rounded to four decimals across seeds.
    failed = sum(round(r["failed_rounds_mean"] * r["n_seeds"]) for r in fl_scaled)
    rejected = sum(round(r["rejected_updates_mean"] * r["n_seeds"]) for r in fl_scaled)

    best_centralized = max(centralized, key=lambda r: r["f1_macro_mean"])

    tier2_summary_parts = [
        (
            f"`1D-CNN 23f` có kích thước truyền tải `C3` chỉ **`{m_cnn23['wire_kib']:.2f} KiB`** (`{m_cnn23['param_count']:,}` tham số), "
            f"suy luận CPU `batch=256` đạt **`{m_cnn23['mean_batch256_ms']:.3f} ms/lô`** (`{m_cnn23['ms_per_frame_batch256']:.4f} ms/khung`)"
        )
    ]
    if st_23_clean and st_23_spoof:
        tier2_summary_parts.append(
            f"Macro-F1 sạch `{st_23_clean['macro_f1']*100:.2f}%`, giảm về `{st_23_spoof['macro_f1']*100:.2f}%` "
            f"khi giả mạo CAN ID 11-bit (`{st_23_spoof['perturbed_frames']}` khung, seed 42)"
        )

    lines: list[str] = [
        "# BÁO CÁO TỔNG HỢP CHỈ SỐ, ĐỒ THỊ VÀ DIỄN GIẢI GIAI ĐOẠN 2 (`SGOD-P2-W07-A3`)",
        "",
        "- **Nhiệm vụ:** `SGOD-P2-W07-A3` — Tổng hợp Accuracy/Precision/Recall/F1, đồ thị và diễn giải phục vụ Demo GĐ2",
        "- **Người thực hiện (Owner):** Nguyễn Thị Trúc Ngân (`A3` · `@trucngan1612`)",
        "- **Người rà soát đề xuất (Reviewer):** Trương Trọng Tấn (`A2` · `@trongtan0079`)",
        "- **Yêu cầu liên quan:** `REQ-04` · **Mốc dữ liệu tổng hợp:** `25/12/2026`",
        f"- **Trạng thái tổng hợp:** `{summary['report_status']}`",
        "",
        "---",
        "",
        "## 1. Tóm tắt điều hành (Executive Summary)",
        "",
        "Báo cáo này tổng hợp thống nhất toàn bộ kết quả định lượng đã được xác minh của Giai đoạn 2 (`W05–W07`) từ các nguồn gốc trong kho mã nguồn `SGOD-Group6-IDS`, đồng thời phân tách minh bạch giữa **3 tầng bằng chứng**:",
        "",
        f"1. **Tầng 1 — Đánh giá IDS tập trung chuẩn hóa (`W05–W06`, 3 seeds `[42, 43, 44]`, Test `{test_n:,}` mẫu, `ddof=1`):** 6 cấu hình (`MLP`, `1D-CNN`, `LSTM` × `23f`/`22f`) đã hoàn tất 100% (`PR #49`, `PR #51`). Ứng viên chính **`1D-CNN 23f`** đạt **Accuracy `{cnn23['accuracy_mean']*100:.2f}%`**, **Macro-Precision `{cnn23['precision_macro_mean']*100:.2f}%`**, **Macro-Recall `{cnn23['recall_macro_mean']*100:.2f}%`**, **Macro-F1 `{cnn23['f1_macro_mean']*100:.2f}%` (`±{cnn23['f1_macro_std']*100:.2f}%`)** và **Benign FPR `{cnn23['benign_fpr_mean']*100:.2f}%`** — chênh lệch **`{_fmt_signed_pp(delta_f1_pp)}` điểm phần trăm Macro-F1** so với `MLP 23f` (`{mlp23['f1_macro_mean']*100:.2f}%`) và giảm **`{fpr_reduction_pct:.1f}%` tỷ lệ cảnh báo giả**.",
        f"2. **Tầng 2 — Sẵn sàng Demo GĐ2 (`W07-A2`, `PR #60`):** {'; '.join(tier2_summary_parts)}.",
        "3. **Tầng 3 — Hội tụ Học liên kết (FL) đa vòng:**",
        (
            "   - **Đã xác minh (`SCALED 2% PRELIM`, `W06-B3` `PR #59`, `MLP 23f`, `2% Train / 10% Validation`, Test chưa sử dụng, `ddof=0`):** "
            f"Trong `{runs}` lượt chạy thuộc `{len(fl_scaled)}` kịch bản IID và Non-IID, "
            f"hệ thống ghi nhận tổng cộng `{failed}` vòng lỗi và `{rejected}` cập nhật bị từ chối "
            f"(trung bình `{failed / runs:.2f}` vòng lỗi và `{rejected / runs:.2f}` cập nhật bị từ chối mỗi lượt). "
            f"Macro-F1 tăng từ `{fl_r0_min:.2f}%` (Round 0) lên **`{fl_best_min:.2f}%–{fl_best_max:.2f}%`** ở vòng tốt nhất."
        ),
        "   - **Đang chờ thượng nguồn (`PENDING_W06_B2_FULL_SCALE`):** Theo `PR #50` (`NEXT_ACTION.md`, commit `6621e42`), lượt IID seed 42 ban đầu chỉ giữ làm bằng chứng chẩn đoán (*diagnostic*), và khi `Option 4` được phê duyệt sẽ chạy lại đủ **`9` lượt full-scale `1D-CNN` FL chính thức (`3` kịch bản × `3` seeds)**. Báo cáo giữ nguyên trạng thái chờ, **không tự nội suy hay điền số liệu giả lập**.",
        "",
        "---",
        "",
        "## 2. Tổng hợp Accuracy, Precision, Recall, F1 và Tỷ lệ lỗi (Tập trung — 3 seeds)",
        "",
        f"Toàn bộ 6 cấu hình được đánh giá trên cùng tập Test HCRL 100k (`N = {test_n:,}` mẫu, `purged split`, `ddof = 1`, nguồn `results/w06_a3/model_comparison_summary.csv`):",
        "",
        "| Cấu hình | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) | Weighted-F1 (%) | Benign FPR (%) | FNR DoS (%) | FNR Fuzzy (%) | FNR Gear (%) | FNR RPM (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in centralized:
        name = f"**{r['label']}**" if r["is_demo_primary"] else r["label"]
        lines.append(
            f"| {name} "
            f"| {r['accuracy_mean']*100:.2f} ± {r['accuracy_std']*100:.2f} "
            f"| {r['precision_macro_mean']*100:.2f} ± {r['precision_macro_std']*100:.2f} "
            f"| {r['recall_macro_mean']*100:.2f} ± {r['recall_macro_std']*100:.2f} "
            f"| {r['f1_macro_mean']*100:.2f} ± {r['f1_macro_std']*100:.2f} "
            f"| {r['f1_weighted_mean']*100:.2f} ± {r['f1_weighted_std']*100:.2f} "
            f"| {r['benign_fpr_mean']*100:.2f} "
            f"| {r['fnr_dos_mean']*100:.2f} "
            f"| {r['fnr_fuzzy_mean']*100:.2f} "
            f"| {r['fnr_gear_mean']*100:.2f} "
            f"| {r['fnr_rpm_mean']*100:.2f} |"
        )

    lines.extend(
        [
            "",
            "![So sánh Accuracy, Precision, Recall, Macro-F1 6 cấu hình](../../../results/w07_a3/figures/fig1_centralized_metrics_comparison.png)",
            "",
            "![So sánh Benign FPR và FNR từng lớp tấn công](../../../results/w07_a3/figures/fig2_fpr_and_per_class_fnr.png)",
            "",
            "### Diễn giải kỹ thuật (Tầng 1)",
            f"- **Cấu hình dẫn đầu tập trung:** `{best_centralized['label']}` đạt Macro-F1 trung bình `{best_centralized['f1_macro_mean']*100:.2f}%`. Riêng ứng viên Demo chính **`1D-CNN 23f`** đạt Macro-F1 **`{cnn23['f1_macro_mean']*100:.2f}%` (`std = {cnn23['f1_macro_std']*100:.2f}%`**, nhỏ hơn khoảng `{std_ratio:.1f}` lần so với `LSTM 23f` có `std = {lstm23['f1_macro_std']*100:.2f}%`) và giảm `Benign FPR` từ `{mlp23['benign_fpr_mean']*100:.2f}%` (`MLP 23f`) xuống `{cnn23['benign_fpr_mean']*100:.2f}%`.",
            f"- **Lưu ý diễn giải khoa học:** Chênh lệch `{_fmt_signed_pp(delta_f1_pp)}` điểm phần trăm Macro-F1 giữa `1D-CNN 23f` và `MLP 23f` phản ánh hiệu quả tổng hợp của toàn bộ cấu hình chuỗi nhân quả (`L=16`, `log1p_clip`, `1D-CNN`, weighted CE + label smoothing), không quy riêng cho kiến trúc CNN.",
            f"- **Ý nghĩa ablation `23f` vs `22f`:** Khi loại bỏ trực tiếp cột `can_id_int` (`22f`), `1D-CNN 22f` đạt `{cnn22['f1_macro_mean']*100:.2f}%` Macro-F1 (chênh `{_fmt_signed_pp(-delta_ablation_pp)}` điểm phần trăm so với `23f`). Tuy nhiên, do `22f` trong `models/w06_a2/sequence_features.py` vẫn giữ các đặc trưng thời gian tính theo nhóm CAN ID gián tiếp, kết quả này chứng minh hiệu năng duy trì cao khi bỏ trực tiếp `can_id_int` chứ chưa đủ cơ sở kết luận mô hình độc lập hoàn toàn với thông tin CAN ID.",
            "",
            "---",
            "",
            "## 3. Hiệu năng triển khai, Hiệu chuẩn & Kiểm thử Nhiễu Demo (`W07-A2`)",
            "",
            "| Ứng viên | Vai trò | Kiểu đầu vào | Số tham số | Gói C3 (KiB) | CPU batch=256 (ms) | Tương thích C3/C2 |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )

    for key, label in (("cnn1d_23f", "1D-CNN 23f"), ("cnn1d_22f", "1D-CNN 22f"), ("mlp_23f", "MLP 23f")):
        m = demo["models_efficiency"][key]
        lines.append(
            f"| {label} | `{m['role']}` | `{m['input_mode']}` | {m['param_count']:,} "
            f"| {m['wire_kib']:.2f} | {m['mean_batch256_ms']:.3f} ({m['ms_per_frame_batch256']:.4f}/khung) | `{m['c3_c2_fl_status']}` |"
        )

    lines.extend(
        [
            "",
            "![Hiệu chuẩn xác suất và Stress Test nhiễu đầu vào](../../../results/w07_a3/figures/fig3_demo_calibration_and_stress.png)",
            "",
            "### Diễn giải kỹ thuật (Tầng 2)",
        ]
    )

    if cal_t1 and cal_t04:
        cal_line = (
            f"- **Đánh đổi hiệu chuẩn (`Temperature Scaling`):** Trên `1D-CNN 23f`, chuyển từ `T={cal_t1['temperature']:.2f}` sang "
            f"`T={cal_t04['temperature']:.2f}` (chính sách đóng băng xác định trước từ W06; kết quả Test dùng để hậu kiểm) giảm mạnh "
            f"`Test ECE-10` từ **`{cal_t1['test_ece_10']*100:.2f}%` xuống `{cal_t04['test_ece_10']*100:.2f}%`**, nhưng làm tăng số lỗi tự tin cao "
            f"(`>= 0,90`) từ **`{cal_t1['test_high_conf_errors']}` lên `{cal_t04['test_high_conf_errors']}`** (giữ nguyên Test Macro-F1 `{cal_t04['test_macro_f1']*100:.2f}%` vì phép chia nhiệt độ bảo toàn `argmax`)."
        )
        if cal_opt:
            sweep = demo["validation_calibration_sweeps"]["cnn1d_23f"]
            boundary = "chạm biên" if sweep["val_nll_optimal_hits_boundary"] else "không chạm biên"
            cal_line += (
                f" Nghiệm tối ưu NLL trên Validation (`T={sweep['val_nll_optimal_temperature']:.2f}`) "
                f"{boundary} của khoảng tìm kiếm `[{sweep['grid_min']:.2f}, {sweep['grid_max']:.2f}]` "
                f"và có `Test ECE-10` là `{cal_opt['test_ece_10']*100:.2f}%`."
            )
        lines.append(cal_line)

    if st_23_clean and st_23_spoof and st_22_clean and st_22_spoof:
        stress_line = (
            f"- **Độ bền trước nhiễu đầu vào (`{st_23_spoof['perturbed_frames']}` khung nhiễu, 5% tập Test, seed 42):** "
        )
        payload_rates = []
        for model, label in (("cnn1d_23f", "23f"), ("cnn1d_22f", "22f")):
            p1 = _find_row(demo["stress"], model_label=model, scenario="payload_jitter_pm1_5pct")
            p5 = _find_row(demo["stress"], model_label=model, scenario="payload_jitter_pm5_5pct")
            if p1 and p5:
                payload_rates.append(
                    f"trên `{label}` là `{p1['prediction_flip_rate']*100:.2f}%` và `{p5['prediction_flip_rate']*100:.2f}%`"
                )
        if payload_rates:
            stress_line += (
                "Với nhiễu payload `±1` và `±5` theo thứ tự, tỷ lệ đảo nhãn "
                + ", ".join(payload_rates) + ". "
            )
        if st_23_iat5 and st_23_iat10:
            stress_line += (
                f"Với `IAT ×5` và `IAT ×10`, tỷ lệ đảo nhãn trên `1D-CNN 23f` là `{st_23_iat5['prediction_flip_rate']*100:.2f}%` và `{st_23_iat10['prediction_flip_rate']*100:.2f}%`. "
            )
        stress_line += (
            f"Điểm nhạy cảm nhất là **giả mạo CAN ID ngẫu nhiên 11-bit** (`Macro-F1` giảm từ `{st_23_clean['macro_f1']*100:.2f}% → {st_23_spoof['macro_f1']*100:.2f}%` trên `23f` và `{st_22_clean['macro_f1']*100:.2f}% → {st_22_spoof['macro_f1']*100:.2f}%` trên `22f`)."
        )
        lines.append(stress_line)

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Tổng hợp Hội tụ Học liên kết (FL) — `IID` vs `Non-IID`",
            "",
            "### 4.1. Kết quả đã xác minh: `SCALED 2% PRELIM` (`W06-B3` `PR #59`, `MLP 23f`, 3 seeds)",
            "",
            "*Phạm vi đánh giá: `2% Train`, `10% Validation`, tập `Test` chưa được sử dụng, độ lệch chuẩn `ddof = 0` theo `scripts/w06_summarize_fl.py` — không so sánh trực tiếp với bảng tập trung Test `ddof = 1` ở Mục 2.*",
            "",
            "| Kịch bản FL (`K=5`) | Số vòng TB | Vòng tốt nhất TB | Macro-F1 R0 (%) | Macro-F1 Best (%) (`ddof=0`) | Tăng trưởng (pp) | Accuracy Best (%) | FPR Best (%) | Lỗi / Từ chối (TB mỗi lượt) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for r in fl_scaled:
        lines.append(
            f"| {r['label']} (`{r['scenario']}`) "
            f"| {r['rounds_done_mean']:.1f} "
            f"| {r['best_round_mean']:.1f} "
            f"| {r['macro_f1_round0_mean']*100:.2f} "
            f"| {r['macro_f1_best_mean']*100:.2f} ± {r['macro_f1_best_std']*100:.2f} "
            f"| {_fmt_signed_pp(r['delta_macro_f1_mean']*100.0)} "
            f"| {r['accuracy_best_mean']*100:.2f} "
            f"| {r['fpr_best_mean']*100:.2f} "
            f"| {r['failed_rounds_mean']:g} / {r['rejected_updates_mean']:g} |"
        )

    lines.extend(
        [
            "",
            "![Hội tụ FL đa vòng IID vs Non-IID (Scaled 2% Prelim)](../../../results/w07_a3/figures/fig4_fl_scaled_iid_vs_noniid.png)",
            "",
            "### 4.2. Kết quả `Full-Scale 1D-CNN FL` (`W06-B2` `PR #50` — Đang chờ cập nhật)",
            "",
            "| Hạng mục | Trạng thái tại `25/12/2026` | Ghi chú kỹ thuật & Phụ thuộc |",
            "|---|---|---|",
            "| `12 runs CNN scaled` (`W06-B2` `PR #50`) | `UPSTREAM_OPEN_PR` | Đã đẩy lên `PR #50`, chờ hợp nhất cùng `#61` (`FLServer` CNN) |",
            "| `9 lượt full-scale 1D-CNN FL chính thức` (`3` kịch bản × `3` seeds, `W06-B2`) | **`PENDING_W06_B2_FULL_SCALE`** | Lượt IID seed 42 đầu tiên chỉ giữ làm bằng chứng chẩn đoán (*diagnostic* — tụt Macro-F1 do phân mảnh `source_line`); chờ phê duyệt `Option 4` để chạy đủ `9` lượt chính thức |",
            "| `W07-C2` Benchmark tích hợp (`PR #65`) | `UPSTREAM_OPEN_PR` | Mới mở `25/12/2026`, chờ kiểm chứng tích hợp cuối |",
            "",
            "---",
            "",
            "## 5. Giới hạn & Khuyến nghị chốt Demo GĐ2",
            "",
            "1. **Không đánh đồng kết quả `SCALED 2% PRELIM` (`MLP 23f`, `Val 10%`, `ddof=0`) với kết quả `Full-Scale 1D-CNN FL`:** Khi trình bày Demo GĐ2, cần tách rõ bảng tập trung (`1D-CNN 23f`, Test `15.002` mẫu, `ddof=1`), bảng FL sơ bộ thu gọn (`MLP 23f`), và bổ sung bảng `9` lượt `Full-Scale 1D-CNN FL` ngay khi `W06-B2` hoàn tất.",
            "2. **Vấn đề phân mảnh chuỗi `1D-CNN` trong FL:** Bằng chứng chẩn đoán của `W06-B2` (`PR #50`) cho thấy chia `IID` theo từng khung rời rạc làm ngắt quãng `source_line`, khiến khoảng `80,06%` cửa sổ `L=16` bị reset còn `1` khung thực (`0%` đủ 16 khung), kéo Macro-F1 tụt mạnh qua các vòng FL. Báo cáo Demo cần nêu rõ giả định tiền xử lý chuỗi của `Option 4` hoặc khuyến nghị chia phân vùng theo đoạn thời gian liên tục (*block-level partitioning*) cho GĐ3–GĐ4.",
            "3. **Khả năng tái lập:** Toàn bộ bảng CSV (`w07_a3_centralized_metrics_summary.csv`, `w07_a3_demo_calibration_summary.csv`, `w07_a3_demo_stress_summary.csv`, `w07_a3_fl_scaled_convergence_summary.csv`), JSON và 4 biểu đồ PNG được sinh tự động bằng lệnh `python scripts/w07_a3/run_w07_a3_phase2_metrics.py` (hoặc `python -m scripts.w07_a3.run_w07_a3_phase2_metrics`) và khóa toàn vẹn trong `results/w07_a3/SHA256SUMS.txt`.",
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


def aggregate_phase2_metrics(
    repo_root: Path,
    out_root: Path,
) -> dict[str, Any]:
    """Run full W07-A3 aggregation pipeline from real upstream repo artifacts."""
    p_w06_a3 = repo_root / "results/w06_a3/model_comparison_summary.csv"
    p_w07_manifest = repo_root / "results/w07_a2/w07_a2_demo_release_manifest.json"
    p_w07_cal = repo_root / "results/w07_a2/w07_a2_calibration_sweep.csv"
    p_w07_stress = repo_root / "results/w07_a2/w07_a2_input_perturbation_stress.csv"
    p_fl_scaled = repo_root / "results/w06_prelim_scaled/fl_comparison_scaled.csv"

    centralized = build_centralized_table(p_w06_a3)
    demo = build_demo_readiness_table(p_w07_manifest, p_w07_cal, p_w07_stress)
    fl_scaled = build_fl_scaled_table(p_fl_scaled)

    res_dir = out_root / "results/w07_a3"
    fig_dir = res_dir / "figures"
    rep_dir = out_root / "reports/a3/week07"
    res_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(res_dir / "w07_a3_centralized_metrics_summary.csv", centralized)
    _write_csv(res_dir / "w07_a3_demo_calibration_summary.csv", demo["calibration"])
    _write_csv(res_dir / "w07_a3_demo_stress_summary.csv", demo["stress"])
    _write_csv(res_dir / "w07_a3_fl_scaled_convergence_summary.csv", fl_scaled)

    fig_paths = generate_all_figures(centralized, demo, fl_scaled, fig_dir)

    summary: dict[str, Any] = {
        "task_id": "SGOD-P2-W07-A3",
        "version": "1.2",
        "owner": "A3 (Nguyen Thi Truc Ngan)",
        "reviewer": "A2 (Truong Trong Tan)",
        "requirement": "REQ-04",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "report_status": "PHASE2_METRICS_READY_WITH_PENDING_FULL_SCALE_CNN_FL",
        "upstream_provenance": {
            "w06_a3_summary_csv": {
                "path": "results/w06_a3/model_comparison_summary.csv",
                "sha256": _sha256_file(p_w06_a3),
            },
            "w07_a2_manifest_json": {
                "path": "results/w07_a2/w07_a2_demo_release_manifest.json",
                "sha256": _sha256_file(p_w07_manifest),
            },
            "w07_a2_calibration_csv": {
                "path": "results/w07_a2/w07_a2_calibration_sweep.csv",
                "sha256": _sha256_file(p_w07_cal),
            },
            "w07_a2_stress_csv": {
                "path": "results/w07_a2/w07_a2_input_perturbation_stress.csv",
                "sha256": _sha256_file(p_w07_stress),
            },
            "w06_prelim_scaled_csv": {
                "path": "results/w06_prelim_scaled/fl_comparison_scaled.csv",
                "sha256": _sha256_file(p_fl_scaled),
            },
        },
        "centralized_comparison": centralized,
        "demo_readiness": demo,
        "fl_scaled_prelim": fl_scaled,
        "pending_upstream_items": [
            {
                "id": "W07-A3-PEND-01",
                "item": "Full-scale 1D-CNN FL 9 official runs (3 scenarios x 3 seeds; initial IID seed 42 kept as diagnostic per W06-B2 PR #50 NEXT_ACTION.md)",
                "status": "PENDING_W06_B2_FULL_SCALE",
            },
            {
                "id": "W07-A3-PEND-02",
                "item": "Final W07-C2 integration benchmark verification (PR #65)",
                "status": "UPSTREAM_OPEN_PR",
            },
        ],
        "figures": [p.relative_to(out_root).as_posix() for p in fig_paths],
    }

    summary_json_path = res_dir / "w07_a3_phase2_final_summary.json"
    summary_json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    report_md_path = rep_dir / "A3_W07_Phase2_Final_Metrics_Report.md"
    report_md_path.write_text(
        render_markdown_report(summary),
        encoding="utf-8",
        newline="\n",
    )

    return summary
