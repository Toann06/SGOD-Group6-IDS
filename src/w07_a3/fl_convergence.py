"""Phase 2 quantitative report builder and FL convergence parser for SGOD-P2-W07-A3.

Strictly parses and validates FL logs (JSON, JSONL, CSV) from B3/C2 with mandatory fields:
round_id, client_id, metric_name, metric_value, timestamp, model_version, condition (IID/Non-IID),
and source_log. Handles missing rounds honestly (PARTIAL_ROUNDS) and never fabricates FL logs
when B3/C2 telemetry is not yet delivered.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    _mpl = importlib.import_module("matplotlib")
    _mpl.use("Agg")
    plt: Any = importlib.import_module("matplotlib.pyplot")
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

ATTACK_CLASSES_W07: tuple[str, ...] = ("dos", "fuzzy", "gear", "rpm")
ALL_CLASSES_W07: tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")
REQUIRED_FL_LOG_FIELDS: tuple[str, ...] = (
    "round_id",
    "client_id",
    "metric_name",
    "metric_value",
    "timestamp",
    "model_version",
    "condition",
)


def _normalize_condition(raw: Any) -> str:
    txt = str(raw).strip()
    low = txt.lower().replace("_", "-")
    if low == "iid":
        return "IID"
    if low in {"non-iid", "noniid", "dirichlet", "label-skew", "time-skew"} or low.startswith("non-iid"):
        return "Non-IID"
    raise ValueError(f"INVALID_CONDITION: expected IID or Non-IID, got {raw!r}")


def _parse_strict_round_id(raw: Any) -> int:
    if isinstance(raw, bool):
        raise TypeError("INVALID_ROUND_ID: bool is not allowed for round_id.")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
        val = int(raw.strip())
    else:
        raise TypeError(f"INVALID_ROUND_ID: round_id must be strict int >= 1, got {raw!r}")
    if val < 1:
        raise ValueError(f"INVALID_ROUND_ID: round_id must be >= 1, got {val}")
    return val


def _parse_finite_float(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool):
        raise TypeError(f"{field_name} must be numeric, got bool")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {raw!r}")
    return val


def _normalize_fl_record(record: Mapping[str, Any], *, default_source: str) -> dict[str, Any]:
    missing = [f for f in REQUIRED_FL_LOG_FIELDS if f not in record or record[f] is None or str(record[f]).strip() == ""]
    if missing:
        raise ValueError(f"FL_LOG_MISSING_FIELDS: missing required fields {missing} in {default_source}")

    round_id = _parse_strict_round_id(record["round_id"])
    client_id = str(record["client_id"]).strip()
    metric_name = str(record["metric_name"]).strip()
    metric_value = _parse_finite_float(record["metric_value"], "metric_value")
    timestamp = str(record["timestamp"]).strip()
    model_version = str(record["model_version"]).strip()
    condition = _normalize_condition(record["condition"])
    source_log = str(record.get("source_log") or default_source).strip()
    scope = str(record.get("scope") or ("server" if client_id.lower() in {"server", "global"} else "client")).strip()
    observation_type = str(record.get("observation_type") or "observed").strip().lower()

    return {
        "round_id": round_id,
        "client_id": client_id,
        "scope": scope,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "timestamp": timestamp,
        "model_version": model_version,
        "condition": condition,
        "condition_detail": str(record.get("condition_detail") or record["condition"]).strip(),
        "source_log": source_log,
        "observation_type": observation_type,
    }


def parse_fl_log_file(path: Path) -> list[dict[str, Any]]:
    """Parse and strictly validate FL log records from .json, .jsonl, or .csv."""
    if not path.is_file():
        raise FileNotFoundError(f"FL log file not found: {path}")

    source_label = path.name
    suffix = path.suffix.lower()
    raw_records: list[Mapping[str, Any]] = []

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_records.append(row)
    elif suffix == ".jsonl":
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, Mapping):
                raise ValueError(f"Line {line_no} in {source_label} is not a JSON object.")
            raw_records.append(obj)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_records.extend(payload)
        elif isinstance(payload, Mapping) and isinstance(payload.get("records"), list):
            raw_records.extend(payload["records"])
        else:
            raise ValueError(f"Unsupported JSON FL log structure in {source_label}: expected list or {{'records': [...]}}")
    else:
        raise ValueError(f"Unsupported FL log extension {suffix!r} for {source_label}")

    wide_metric_cols = (
        "macro_f1",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "benign_fpr",
        "val_loss",
        "train_loss",
        "fnr_dos",
        "fnr_fuzzy",
        "fnr_gear",
        "fnr_rpm",
    )
    expanded: list[dict[str, Any]] = []
    for rec in raw_records:
        if "metric_name" in rec and "metric_value" in rec:
            expanded.append(_normalize_fl_record(rec, default_source=source_label))
            continue
        present_wide = [col for col in wide_metric_cols if col in rec and rec[col] is not None and str(rec[col]).strip() != ""]
        if not present_wide:
            # Delegate to _normalize_fl_record so missing metric_name/metric_value raises strict error.
            expanded.append(_normalize_fl_record(rec, default_source=source_label))
            continue
        for col in present_wide:
            row_copy = dict(rec)
            row_copy["metric_name"] = col
            row_copy["metric_value"] = rec[col]
            expanded.append(_normalize_fl_record(row_copy, default_source=source_label))
    return expanded


def discover_fl_log_files(fl_logs_dir: Path | None) -> list[Path]:
    """Discover real FL log files if supplied; ignore placeholder README/empty dirs."""
    if fl_logs_dir is None or not fl_logs_dir.exists():
        return []
    if fl_logs_dir.is_file():
        return [fl_logs_dir]
    allowed = {".json", ".jsonl", ".csv"}
    return sorted(
        p for p in fl_logs_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )


def aggregate_fl_convergence(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_rounds: Sequence[int] = (1, 2, 3),
    target_metrics: Sequence[str] = ("macro_f1", "accuracy", "benign_fpr", "val_loss"),
    ddof: int = 1,
) -> dict[str, Any]:
    """Aggregate FL round metrics across IID vs Non-IID and detect partial/missing rounds."""
    if not records:
        return {
            "status": "PENDING_B3_C2_FL_LOGS",
            "expected_rounds": list(expected_rounds),
            "conditions_present": [],
            "missing_rounds_by_condition": {
                "IID": list(expected_rounds),
                "Non-IID": list(expected_rounds),
            },
            "model_versions": [],
            "source_logs": [],
            "round_summaries": [],
        }

    # Prefer server/global records for round convergence when both server & client rows exist;
    # fallback to aggregating client records per round if server rows are absent.
    grouped: dict[tuple[str, int, str], list[float]] = {}
    server_grouped: dict[tuple[str, int, str], list[float]] = {}
    rounds_by_cond: dict[str, set[int]] = {"IID": set(), "Non-IID": set()}
    model_versions: set[str] = set()
    source_logs: set[str] = set()
    client_ids_by_cond: dict[str, set[str]] = {"IID": set(), "Non-IID": set()}
    obs_types: set[str] = set()

    for rec in records:
        cond = str(rec["condition"])
        rnd = int(rec["round_id"])
        mname = str(rec["metric_name"])
        mval = float(rec["metric_value"])
        scope = str(rec.get("scope", "client"))
        rounds_by_cond.setdefault(cond, set()).add(rnd)
        model_versions.add(str(rec["model_version"]))
        source_logs.add(str(rec["source_log"]))
        client_ids_by_cond.setdefault(cond, set()).add(str(rec["client_id"]))
        obs_types.add(str(rec.get("observation_type", "observed")))

        grouped.setdefault((cond, rnd, mname), []).append(mval)
        if scope == "server":
            server_grouped.setdefault((cond, rnd, mname), []).append(mval)

    missing_rounds: dict[str, list[int]] = {}
    conditions_present: list[str] = []
    for cond in ("IID", "Non-IID"):
        present = rounds_by_cond.get(cond, set())
        if present:
            conditions_present.append(cond)
        missing_rounds[cond] = [r for r in expected_rounds if r not in present]

    has_all_rounds = all(len(missing_rounds[c]) == 0 for c in ("IID", "Non-IID"))
    status = "COMPLETE_3_ROUNDS" if has_all_rounds else "PARTIAL_ROUNDS"

    round_summaries: list[dict[str, Any]] = []
    all_metric_names = sorted({k[2] for k in grouped.keys()} | (set(target_metrics) & {k[2] for k in grouped.keys()}))
    for cond in ("IID", "Non-IID"):
        for rnd in sorted(rounds_by_cond.get(cond, set())):
            for mname in all_metric_names:
                vals = server_grouped.get((cond, rnd, mname)) or grouped.get((cond, rnd, mname))
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=np.float64)
                round_summaries.append(
                    {
                        "condition": cond,
                        "round_id": rnd,
                        "metric_name": mname,
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr, ddof=ddof)) if arr.size >= 2 else None,
                        "n_entries": int(arr.size),
                        "source_scope": "server" if (cond, rnd, mname) in server_grouped else "client_mean",
                        "ddof": ddof,
                    }
                )

    return {
        "status": status,
        "observation_type": next(iter(obs_types)) if len(obs_types) == 1 else "mixed",
        "expected_rounds": list(expected_rounds),
        "conditions_present": conditions_present,
        "rounds_observed_by_condition": {c: sorted(rounds_by_cond[c]) for c in ("IID", "Non-IID")},
        "missing_rounds_by_condition": missing_rounds,
        "model_versions": sorted(model_versions),
        "source_logs": sorted(source_logs),
        "client_ids_by_condition": {c: sorted(v) for c, v in client_ids_by_cond.items()},
        "round_summaries": round_summaries,
    }


def plot_fl_convergence(
    convergence_summary: Mapping[str, Any],
    *,
    fig_dir: Path,
    metric_name: str = "macro_f1",
    require_png: bool = True,
) -> Path | None:
    """Plot IID vs Non-IID convergence curve across observed rounds; skip if no logs exist."""
    summaries = convergence_summary.get("round_summaries", ())
    if not summaries:
        return None
    if require_png and (not HAS_MATPLOTLIB or plt is None):
        raise RuntimeError("MATPLOTLIB_REQUIRED: matplotlib is required to render FL convergence chart.")
    if not HAS_MATPLOTLIB or plt is None:
        return None

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=160)
    plotted_any = False

    for cond, marker, color in (("IID", "o", "#1D4ED8"), ("Non-IID", "s", "#DC2626")):
        pts = sorted(
            (row for row in summaries if row["condition"] == cond and row["metric_name"] == metric_name),
            key=lambda r: int(r["round_id"]),
        )
        if not pts:
            continue
        plotted_any = True
        xs = [int(p["round_id"]) for p in pts]
        ys = [float(p["mean"]) for p in pts]
        ax.plot(xs, ys, marker=marker, linewidth=2.0, label=cond, color=color)
        for x_val, y_val in zip(xs, ys):
            ax.annotate(f"{y_val:.4f}", (x_val, y_val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    if not plotted_any:
        plt.close(fig)
        return None

    expected = convergence_summary.get("expected_rounds", [1, 2, 3])
    ax.set_xticks(list(expected))
    ax.set_xlabel("FL Round ID", fontsize=10, fontweight="bold")
    ax.set_ylabel(metric_name, fontsize=10, fontweight="bold")
    status = str(convergence_summary.get("status", ""))
    ax.set_title(f"FL Convergence ({metric_name}): IID vs Non-IID [{status}]", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_path = fig_dir / f"fl_convergence_{metric_name}_iid_vs_non_iid.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def extract_per_class_attack_summary(
    metrics_json_path: Path,
    *,
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute per-class Mean +/- Std (ddof=1) for all 5 CAN classes from W05 observed runs."""
    if not metrics_json_path.is_file():
        return {"status": "MISSING_METRICS_JSON", "profiles": {}}

    payload = json.loads(metrics_json_path.read_text(encoding="utf-8"))
    runs = payload.get("runs", [])
    by_profile: dict[str, list[Mapping[str, Any]]] = {}
    for run in runs:
        if run.get("evaluation_status") == "EVALUATED_OBSERVED":
            by_profile.setdefault(str(run["model_profile"]), []).append(run)

    profile_tables: dict[str, list[dict[str, Any]]] = {}
    for prof, prof_runs in sorted(by_profile.items()):
        rows: list[dict[str, Any]] = []
        for cls_name in ALL_CLASSES_W07:
            precs = [float(r["per_class"][cls_name]["precision"]) for r in prof_runs]
            recs = [float(r["per_class"][cls_name]["recall"]) for r in prof_runs]
            f1s = [float(r["per_class"][cls_name]["f1"]) for r in prof_runs]
            fnrs = [float(r["per_class"][cls_name]["fnr"]) for r in prof_runs]
            supports = [int(r["per_class"][cls_name]["support"]) for r in prof_runs]
            n_runs = len(prof_runs)
            rows.append(
                {
                    "profile": prof,
                    "class_name": cls_name,
                    "n_seeds_observed": n_runs,
                    "support_test": supports[0],
                    "precision_mean": float(np.mean(precs)),
                    "precision_std": float(np.std(precs, ddof=ddof)) if n_runs >= 2 else None,
                    "recall_mean": float(np.mean(recs)),
                    "recall_std": float(np.std(recs, ddof=ddof)) if n_runs >= 2 else None,
                    "f1_mean": float(np.mean(f1s)),
                    "f1_std": float(np.std(f1s, ddof=ddof)) if n_runs >= 2 else None,
                    "fnr_mean": float(np.mean(fnrs)),
                    "fnr_std": float(np.std(fnrs, ddof=ddof)) if n_runs >= 2 else None,
                    "ddof": ddof,
                }
            )
        profile_tables[prof] = rows

    return {"status": "OBSERVED_FROM_W05_A3", "ddof": ddof, "profiles": profile_tables}


def _write_csv_lf(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_w07_a3_pipeline(
    w05_results_dir: Path,
    w06_results_dir: Path | None,
    fl_logs_dir: Path | None,
    out_dir: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build W07-A3 Phase 2 metrics summary + FL convergence without fabricating pending inputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    # 1. Per-class & overall observed baseline from W05-A3
    w05_metrics_json = w05_results_dir / "metrics_v1.json"
    w05_three_seed_json = w05_results_dir / "three_seed_summary.json"
    per_class_summary = extract_per_class_attack_summary(w05_metrics_json, ddof=1)

    per_class_cols = (
        "profile",
        "class_name",
        "n_seeds_observed",
        "support_test",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "fnr_mean",
        "fnr_std",
        "ddof",
    )
    per_class_rows = [
        row
        for prof_rows in per_class_summary.get("profiles", {}).values()
        for row in prof_rows
    ]
    _write_csv_lf(out_dir / "phase2_per_class_attack_metrics.csv", per_class_cols, per_class_rows)

    # 1b. Overall metrics table across observed baselines (ddof=1)
    overall_cols = (
        "regime",
        "model_id",
        "profile",
        "n_seeds",
        "accuracy_mean",
        "accuracy_std",
        "precision_macro_mean",
        "precision_macro_std",
        "recall_macro_mean",
        "recall_macro_std",
        "macro_f1_mean",
        "macro_f1_std",
        "benign_fpr_mean",
        "benign_fpr_std",
        "attack_roc_auc_mean",
        "attack_roc_auc_std",
        "fnr_dos_mean",
        "fnr_fuzzy_mean",
        "fnr_gear_mean",
        "fnr_rpm_mean",
        "ddof",
        "status",
    )
    overall_rows: list[dict[str, Any]] = []
    if w05_metrics_json.is_file():
        w05_payload = json.loads(w05_metrics_json.read_text(encoding="utf-8"))
        by_prof: dict[str, list[Mapping[str, Any]]] = {}
        for r in w05_payload.get("runs", []):
            if r.get("evaluation_status") == "EVALUATED_OBSERVED":
                by_prof.setdefault(str(r["model_profile"]), []).append(r)

        def _m_std(vals: list[float]) -> tuple[float | None, float | None]:
            if not vals:
                return None, None
            arr = np.asarray(vals, dtype=np.float64)
            return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size >= 2 else None)

        for prof, pruns in sorted(by_prof.items()):
            acc_m, acc_s = _m_std([float(r["accuracy"]) for r in pruns])
            p_m, p_s = _m_std([float(r["precision_macro"]) for r in pruns])
            rc_m, rc_s = _m_std([float(r["recall_macro"]) for r in pruns])
            f1_m, f1_s = _m_std([float(r["f1_macro"]) for r in pruns])
            fpr_m, fpr_s = _m_std([float(r["benign_fpr"]) for r in pruns])
            auc_m, auc_s = _m_std([float(r["attack_roc_auc"]) for r in pruns if r.get("attack_roc_auc") is not None])
            dos_m, _ = _m_std([float(r["fnr_dos"]) for r in pruns])
            fuz_m, _ = _m_std([float(r["fnr_fuzzy"]) for r in pruns])
            gear_m, _ = _m_std([float(r["fnr_gear"]) for r in pruns])
            rpm_m, _ = _m_std([float(r["fnr_rpm"]) for r in pruns])
            overall_rows.append(
                {
                    "regime": "CFG-0",
                    "model_id": "mlp_baseline",
                    "profile": prof,
                    "n_seeds": len(pruns),
                    "accuracy_mean": acc_m,
                    "accuracy_std": acc_s,
                    "precision_macro_mean": p_m,
                    "precision_macro_std": p_s,
                    "recall_macro_mean": rc_m,
                    "recall_macro_std": rc_s,
                    "macro_f1_mean": f1_m,
                    "macro_f1_std": f1_s,
                    "benign_fpr_mean": fpr_m,
                    "benign_fpr_std": fpr_s,
                    "attack_roc_auc_mean": auc_m,
                    "attack_roc_auc_std": auc_s,
                    "fnr_dos_mean": dos_m,
                    "fnr_fuzzy_mean": fuz_m,
                    "fnr_gear_mean": gear_m,
                    "fnr_rpm_mean": rpm_m,
                    "ddof": 1,
                    "status": f"COMPLETE ({len(pruns)}/3 seeds)" if len(pruns) >= 3 else f"PARTIAL ({len(pruns)}/3 seeds)",
                }
            )
    _write_csv_lf(out_dir / "phase2_overall_metrics.csv", overall_cols, overall_rows)

    # 2. Check W06-A3 comparison availability
    w06_status = "PENDING_W06_A3"
    w06_report_file = (w06_results_dir / "model_comparison_report.json") if w06_results_dir else None
    if w06_report_file is not None and w06_report_file.is_file():
        w06_payload = json.loads(w06_report_file.read_text(encoding="utf-8"))
        w06_status = str(w06_payload.get("overall_status", "UNKNOWN"))

    # 3. Parse FL logs if provided/available
    log_files = discover_fl_log_files(fl_logs_dir)
    parsed_records: list[dict[str, Any]] = []
    for lf in log_files:
        parsed_records.extend(parse_fl_log_file(lf))
    fl_conv = aggregate_fl_convergence(parsed_records, expected_rounds=(1, 2, 3), ddof=1)

    conv_chart = plot_fl_convergence(fl_conv, fig_dir=fig_dir, metric_name="macro_f1", require_png=True)

    fl_cols = ("condition", "round_id", "metric_name", "mean", "std", "n_entries", "source_scope", "ddof")
    _write_csv_lf(out_dir / "fl_convergence_summary.csv", fl_cols, fl_conv.get("round_summaries", ()))
    (out_dir / "fl_convergence_report.json").write_text(json.dumps(fl_conv, indent=2) + "\n", encoding="utf-8", newline="\n")

    three_seed_data = (
        json.loads(w05_three_seed_json.read_text(encoding="utf-8"))
        if w05_three_seed_json.is_file()
        else {}
    )

    overall_status = (
        "COMPLETE"
        if (w06_status == "COMPLETE" and fl_conv["status"] == "COMPLETE_3_ROUNDS")
        else "PARTIAL_PENDING_W06_AND_B3_C2_FL_LOGS"
    )
    summary_payload = {
        "task_id": "SGOD-P2-W07-A3",
        "overall_status": overall_status,
        "ddof": 1,
        "w05_cfg0_status": per_class_summary["status"],
        "w06_comparison_status": w06_status,
        "fl_convergence_status": fl_conv["status"],
        "fl_log_files_parsed": [p.name for p in log_files],
        "fl_chart_generated": conv_chart.name if conv_chart is not None else None,
        "w05_three_seed_summary": three_seed_data,
        "per_class_attack_summary": per_class_summary,
        "fl_convergence": fl_conv,
    }
    (out_dir / "phase2_final_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    if repo_root is not None and out_dir.is_relative_to(repo_root):
        namespace_dirs = [
            repo_root / "docs" / "w07_a3",
            repo_root / "reports" / "a3" / "week07",
            repo_root / "src" / "w07_a3",
            repo_root / "scripts" / "w07_a3",
            repo_root / "tests" / "w07_a3",
            out_dir,
        ]
        artifact_files = sorted(
            [
                p
                for d in namespace_dirs
                if d.exists()
                for p in d.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts
            ],
            key=lambda p: p.relative_to(repo_root).as_posix(),
        )
        lines = [f"{_compute_sha256(p)}  {p.relative_to(repo_root).as_posix()}" for p in artifact_files]
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "overall_status": overall_status,
        "w05_cfg0_status": per_class_summary["status"],
        "w06_comparison_status": w06_status,
        "fl_convergence_status": fl_conv["status"],
        "fl_records_parsed": len(parsed_records),
    }
