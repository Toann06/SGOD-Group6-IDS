"""Fair multi-seed model comparison framework for SGOD-P2-W06-A3.

Inherits Phase2Evaluator(checkpoint_frozen=True, require_comparable=True) from W05-A3.
Compares W05 MLPBaseline against W06 candidate architectures (1D-CNN / LSTM) on 23f & 22f
using identical Test samples (sample_ids + y_true), strict ddof=1 sample std, and zero mock
fill when W06-A2 .npz predictions are absent.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.w05_a3.confusion_matrix import export_confusion_matrix
from src.w05_a3.metrics import DEFAULT_CLASS_ORDER, aggregate_three_seeds
from src.w05_a3.phase2_evaluator import EvaluationSpec, Phase2Evaluator

try:
    _mpl = importlib.import_module("matplotlib")
    _mpl.use("Agg")
    plt: Any = importlib.import_module("matplotlib.pyplot")
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

DEFAULT_PROFILES: tuple[str, ...] = ("b2_baseline_a_23", "b2_baseline_b_22")
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
ALLOWED_SCALER_POLICIES: tuple[str, ...] = (
    "train_only_standard_scaler",
    "train_only_log1p_clip_standard_scaler",
)
MODEL_ID_ALIASES: dict[str, tuple[str, ...]] = {
    "cnn_1d": ("cnn1d_seq", "cnn_1d", "cnn1d"),
    "cnn1d": ("cnn1d_seq", "cnn1d", "cnn_1d"),
    "lstm": ("lstm_seq", "lstm"),
}
FILE_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {
    "cnn_1d": ("cnn1d", "cnn_1d"),
    "cnn1d": ("cnn1d", "cnn_1d"),
    "lstm": ("lstm",),
}


@dataclass(frozen=True)
class ModelComparisonSpec:
    """Configuration for evaluating one model family across profiles and seeds."""

    model_id: str
    display_name: str
    eval_specs: tuple[EvaluationSpec, ...]
    expected_checkpoint_model_ids: tuple[str, ...] = ()
    expected_seeds: tuple[int, ...] = DEFAULT_SEEDS


def _profile_tag(profile: str) -> str:
    if profile == "b2_baseline_a_23":
        return "23f"
    if profile == "b2_baseline_b_22":
        return "22f"
    return profile


def _check_checkpoint_model_identity(
    meta_path: Path,
    *,
    expected_model_ids: Sequence[str],
    expected_seed: int,
    expected_profile: str,
    expected_split_manifest_sha256: str | None = None,
    expected_task_mode: str = "multiclass",
) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    if expected_model_ids and str(meta.get("model_id", "")) not in set(expected_model_ids):
        raise ValueError(
            f"MODEL_ID_MISMATCH: expected one of {tuple(expected_model_ids)!r}, got {meta.get('model_id')!r}"
        )
    raw_seed = meta.get("seed")
    if raw_seed is None or isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError(f"SEED_MISSING: checkpoint metadata {meta_path.name} must define an integer seed.")
    if raw_seed != expected_seed:
        raise ValueError(f"SEED_MISMATCH: expected seed={expected_seed}, got {raw_seed!r}")
    if meta.get("feature_profile") != expected_profile:
        raise ValueError(
            f"PROFILE_MISMATCH: expected {expected_profile!r}, got {meta.get('feature_profile')!r}"
        )
    task_mode = meta.get("task_mode")
    if task_mode != expected_task_mode:
        raise ValueError(f"TASK_MODE_MISMATCH: expected {expected_task_mode!r}, got {task_mode!r}")
    split_hash = meta.get("split_manifest_sha256")
    if not isinstance(split_hash, str) or not split_hash.strip():
        raise ValueError("SPLIT_MANIFEST_SHA256_MISSING: checkpoint metadata must define split_manifest_sha256.")
    if expected_split_manifest_sha256 is not None and split_hash != expected_split_manifest_sha256:
        raise ValueError(
            f"SPLIT_MANIFEST_SHA256_MISMATCH: expected {expected_split_manifest_sha256!r}, got {split_hash!r}"
        )
    if expected_profile in {"b2_baseline_a_23", "b2_baseline_b_22"}:
        if meta.get("scaler_policy") not in ALLOWED_SCALER_POLICIES:
            raise ValueError(
                f"SCALER_POLICY_MISMATCH: expected one of {ALLOWED_SCALER_POLICIES!r}, got {meta.get('scaler_policy')!r}"
            )
        stats = meta.get("scaler_stats")
        if not isinstance(stats, Mapping):
            raise ValueError("SCALER_STATS_MISSING: scaler_stats dict required for 23f/22f checkpoints.")
        if stats.get("feature_profile") != expected_profile:
            raise ValueError(
                f"SCALER_PROFILE_MISMATCH: expected {expected_profile!r}, got {stats.get('feature_profile')!r}"
            )
        mean_vals = stats.get("mean")
        std_vals = stats.get("std")
        expected_dim = 23 if expected_profile == "b2_baseline_a_23" else 22
        if (
            not isinstance(mean_vals, list)
            or not isinstance(std_vals, list)
            or len(mean_vals) != expected_dim
            or len(std_vals) != expected_dim
        ):
            raise ValueError(f"SCALER_DIM_MISMATCH: expected {expected_dim} mean/std entries.")
        mean_arr = np.asarray(mean_vals, dtype=np.float64)
        std_arr = np.asarray(std_vals, dtype=np.float64)
        if not np.isfinite(mean_arr).all() or not np.isfinite(std_arr).all() or np.any(std_arr <= 0.0):
            raise ValueError("SCALER_NONFINITE_OR_ZERO_STD")
    return meta


def discover_w05_mlp_specs(
    w05_a2_root: Path,
    *,
    profiles: Sequence[str] = DEFAULT_PROFILES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> ModelComparisonSpec:
    """Discover real W05-A2 MLPBaseline prediction artifacts and best checkpoints."""
    specs: list[EvaluationSpec] = []
    best_seed_map = {"b2_baseline_a_23": 42, "b2_baseline_b_22": 44}
    for profile in profiles:
        tag = _profile_tag(profile)
        best_seed = best_seed_map.get(profile)
        best_pt = w05_a2_root / "checkpoints" / "w05_a2" / f"mlp_{profile}_best.pt"
        best_meta = w05_a2_root / "checkpoints" / "w05_a2" / f"mlp_{profile}_best.meta.json"
        for seed in seeds:
            npz_path = w05_a2_root / "results" / "w05_a2" / f"predictions_{tag}_seed{seed}.npz"
            use_ckpt = (seed == best_seed) and best_pt.is_file() and best_meta.is_file()
            specs.append(
                EvaluationSpec(
                    run_id=f"W05_MLP_{tag.upper()}_S{seed}",
                    model_profile=profile,
                    seed=seed,
                    npz_path=npz_path,
                    checkpoint_pt_path=best_pt if use_ckpt else None,
                    checkpoint_meta_path=best_meta if use_ckpt else None,
                    require_sample_ids=True,
                )
            )
    return ModelComparisonSpec(
        model_id="mlp_baseline",
        display_name="MLPBaseline (W05)",
        eval_specs=tuple(specs),
        expected_checkpoint_model_ids=("mlp_baseline",),
        expected_seeds=tuple(seeds),
    )


def discover_candidate_runs(
    w06_a2_root: Path,
    *,
    model_id: str,
    display_name: str,
    profiles: Sequence[str] = DEFAULT_PROFILES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> tuple[ModelComparisonSpec, list[str]]:
    """Discover W06-A2 .npz predictions and checkpoints without fabricating missing files."""
    specs: list[EvaluationSpec] = []
    missing_files: list[str] = []
    ckpt_dir = w06_a2_root / "checkpoints" / "w06_a2"
    res_dir = w06_a2_root / "results" / "w06_a2"

    prefixes = FILE_PREFIX_ALIASES.get(model_id, (model_id,))
    accepted_model_ids = MODEL_ID_ALIASES.get(model_id, (model_id,))

    for profile in profiles:
        tag = _profile_tag(profile)
        for seed in seeds:
            candidates = tuple(
                cand
                for prefix in prefixes
                for cand in (
                    res_dir / f"predictions_{prefix}_{tag}_seed{seed}.npz",
                    res_dir / f"{prefix}_{tag}_seed{seed}.npz",
                )
            )
            found_npz = next((p for p in candidates if p.is_file()), None)
            if found_npz is None:
                missing_files.append(f"results/w06_a2/predictions_{prefixes[0]}_{tag}_seed{seed}.npz")
                continue

            pt_per_seed = tuple(ckpt_dir / f"{prefix}_{profile}_seed{seed}.pt" for prefix in prefixes)
            meta_per_seed = tuple(ckpt_dir / f"{prefix}_{profile}_seed{seed}.meta.json" for prefix in prefixes)
            found_pt = next((p for p in pt_per_seed if p.is_file()), None)
            found_meta = next((p for p in meta_per_seed if p.is_file()), None)

            if found_pt is None or found_meta is None:
                pt_best = tuple(ckpt_dir / f"{prefix}_{profile}_best.pt" for prefix in prefixes)
                meta_best = tuple(ckpt_dir / f"{prefix}_{profile}_best.meta.json" for prefix in prefixes)
                cand_pt = next((p for p in pt_best if p.is_file()), None)
                cand_meta = next((p for p in meta_best if p.is_file()), None)
                if cand_pt is not None and cand_meta is not None:
                    best_meta_obj = json.loads(cand_meta.read_text(encoding="utf-8"))
                    best_seed_val = best_meta_obj.get("seed")
                    if best_seed_val is None or isinstance(best_seed_val, bool) or not isinstance(best_seed_val, int):
                        raise ValueError(
                            f"SEED_MISSING: best checkpoint metadata {cand_meta.name} must define an integer seed."
                        )
                    if best_seed_val == seed:
                        found_pt = cand_pt
                        found_meta = cand_meta

            specs.append(
                EvaluationSpec(
                    run_id=f"W06_{prefixes[0].upper()}_{tag.upper()}_S{seed}",
                    model_profile=profile,
                    seed=seed,
                    npz_path=found_npz,
                    checkpoint_pt_path=found_pt if (found_pt and found_meta) else None,
                    checkpoint_meta_path=found_meta if (found_pt and found_meta) else None,
                    require_sample_ids=True,
                )
            )

    return (
        ModelComparisonSpec(
            model_id=model_id,
            display_name=display_name,
            eval_specs=tuple(specs),
            expected_checkpoint_model_ids=accepted_model_ids,
            expected_seeds=tuple(seeds),
        ),
        missing_files,
    )


def evaluate_model_group(
    group_spec: ModelComparisonSpec,
    evaluator: Phase2Evaluator,
    *,
    ddof: int = 1,
    observation_type: str = "observed",
    expected_split_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Evaluate all available runs of a model family through the shared comparable evaluator."""
    if ddof != 1:
        raise ValueError(f"A3 official comparison reports require ddof=1, got ddof={ddof}")

    evaluated_runs: list[dict[str, Any]] = []
    seen_npz: set[Path] = set()
    ref_split_hash: str | None = expected_split_manifest_sha256
    for spec in group_spec.eval_specs:
        resolved_npz = spec.npz_path.resolve()
        if resolved_npz in seen_npz:
            raise ValueError(f"DUPLICATE_ARTIFACT_PATH: prediction artifact reused within group: {resolved_npz}")
        seen_npz.add(resolved_npz)
        if spec.checkpoint_meta_path is not None:
            meta = _check_checkpoint_model_identity(
                spec.checkpoint_meta_path,
                expected_model_ids=group_spec.expected_checkpoint_model_ids,
                expected_seed=spec.seed,
                expected_profile=spec.model_profile,
                expected_split_manifest_sha256=ref_split_hash,
            )
            if ref_split_hash is None:
                ref_split_hash = str(meta["split_manifest_sha256"])
        res = evaluator.evaluate_run(spec)
        res["model_id"] = group_spec.model_id
        res["display_name"] = group_spec.display_name
        res["observation_type"] = observation_type
        evaluated_runs.append(res)

    by_profile: dict[str, dict[str, Any]] = {}
    for prof in DEFAULT_PROFILES:
        if observation_type == "observed":
            agg = aggregate_three_seeds(
                evaluated_runs,
                profile=prof,
                expected_seeds=group_spec.expected_seeds,
                ddof=ddof,
            )
        else:
            # Synthetic unit-test fixtures still compute real ddof=1 mean/std without mixing into observed reports.
            patched = [dict(r, observation_type="observed") for r in evaluated_runs]
            agg = aggregate_three_seeds(
                patched,
                profile=prof,
                expected_seeds=group_spec.expected_seeds,
                ddof=ddof,
            )
            agg["observation_type"] = observation_type
            for row in agg["metrics"]:
                row["observation_type"] = observation_type
        by_profile[prof] = agg

    return {
        "model_id": group_spec.model_id,
        "display_name": group_spec.display_name,
        "observation_type": observation_type,
        "split_manifest_sha256": ref_split_hash,
        "runs": evaluated_runs,
        "profile_summaries": by_profile,
    }


def compare_architecture_pair(
    baseline_group: Mapping[str, Any],
    candidate_group: Mapping[str, Any] | None,
    *,
    profiles: Sequence[str] = DEFAULT_PROFILES,
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute paired candidate - baseline deltas per profile across matching seeds."""
    if candidate_group is None or not candidate_group.get("runs"):
        return {
            "status": "BLOCKED_WAITING_W06_A2_NPZ",
            "baseline_model_id": baseline_group["model_id"],
            "candidate_model_id": candidate_group["model_id"] if candidate_group else "cnn_1d_or_lstm",
            "ddof": ddof,
            "profiles": {},
        }

    if baseline_group.get("observation_type") != candidate_group.get("observation_type"):
        raise ValueError(
            "COMPARABILITY_MISMATCH: cannot mix observed and synthetic runs in architecture comparison."
        )

    base_runs: dict[tuple[str, int], Mapping[str, Any]] = {
        (str(r["model_profile"]), int(r["seed"])): r for r in baseline_group["runs"]
    }
    cand_runs: dict[tuple[str, int], Mapping[str, Any]] = {
        (str(r["model_profile"]), int(r["seed"])): r for r in candidate_group["runs"]
    }

    metric_keys = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "benign_fpr")
    profile_results: dict[str, Any] = {}
    all_complete = True

    for prof in profiles:
        paired_seeds = [s for s in DEFAULT_SEEDS if (prof, s) in base_runs and (prof, s) in cand_runs]
        if not paired_seeds:
            all_complete = False
            profile_results[prof] = {
                "status": "MISSING_CANDIDATE_RUNS",
                "paired_seeds": [],
                "per_seed_deltas": [],
                "delta_summary_candidate_minus_baseline": {},
            }
            continue

        if len(paired_seeds) < len(DEFAULT_SEEDS):
            all_complete = False

        per_seed: list[dict[str, Any]] = []
        for s in paired_seeds:
            rb = base_runs[(prof, s)]
            rc = cand_runs[(prof, s)]
            row: dict[str, Any] = {"seed": s, "profile": prof}
            for mk in metric_keys:
                row[f"delta_{mk}"] = float(rc[mk]) - float(rb[mk])
            for fnr_k in ("fnr_dos", "fnr_fuzzy", "fnr_gear", "fnr_rpm"):
                if fnr_k in rc and fnr_k in rb:
                    row[f"delta_{fnr_k}"] = float(rc[fnr_k]) - float(rb[fnr_k])
            per_seed.append(row)

        delta_summary: dict[str, dict[str, float | None]] = {}
        for mk in (*metric_keys, "fnr_dos", "fnr_fuzzy", "fnr_gear", "fnr_rpm"):
            key = f"delta_{mk}"
            if all(key in row for row in per_seed):
                vals = [float(row[key]) for row in per_seed]
                delta_summary[mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=ddof)) if len(vals) >= 2 else None,
                }

        status = (
            f"COMPLETE ({len(paired_seeds)}/{len(DEFAULT_SEEDS)} paired seeds)"
            if len(paired_seeds) == len(DEFAULT_SEEDS)
            else f"PARTIAL ({len(paired_seeds)}/{len(DEFAULT_SEEDS)} paired seeds)"
        )
        profile_results[prof] = {
            "status": status,
            "paired_seeds": paired_seeds,
            "per_seed_deltas": per_seed,
            "delta_summary_candidate_minus_baseline": delta_summary,
        }

    return {
        "status": "COMPLETE" if all_complete else "PARTIAL_OR_BLOCKED",
        "baseline_model_id": baseline_group["model_id"],
        "candidate_model_id": candidate_group["model_id"],
        "ddof": ddof,
        "profiles": profile_results,
    }


def _extract_summary_stat(group: Mapping[str, Any], profile: str, metric: str) -> tuple[float | None, float | None]:
    prof_block = group.get("profile_summaries", {}).get(profile, {})
    for row in prof_block.get("metrics", ()):
        if row.get("metric") == metric:
            mean_v = row.get("mean")
            std_v = row.get("std")
            return (float(mean_v) if mean_v is not None else None, float(std_v) if std_v is not None else None)
    return None, None


def plot_model_comparison_charts(
    groups: Sequence[Mapping[str, Any]],
    *,
    fig_dir: Path,
    require_png: bool = True,
) -> list[str]:
    """Render grouped bar charts with ddof=1 error bars for available evaluated models."""
    if require_png and (not HAS_MATPLOTLIB or plt is None):
        raise RuntimeError("MATPLOTLIB_REQUIRED: matplotlib is required to render comparison charts.")
    if not HAS_MATPLOTLIB or plt is None:
        return []

    active_groups = [g for g in groups if g.get("runs")]
    if not active_groups:
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    metrics_to_plot = (
        ("f1_macro", "Macro-F1 (Mean ± Std, ddof=1)", (0.85, 1.025), "model_comparison_macro_f1.png"),
        ("benign_fpr", "Benign FPR (Mean ± Std, ddof=1)", (0.0, 0.05), "model_comparison_benign_fpr.png"),
    )

    x = np.arange(len(DEFAULT_PROFILES), dtype=np.float64)
    n_models = len(active_groups)
    width = min(0.35, 0.72 / max(n_models, 1))

    for metric_key, title, ylim, filename in metrics_to_plot:
        fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=160)
        if metric_key == "f1_macro":
            y_low, y_high = ylim
        else:
            top = max(
                [
                    m
                    for g in active_groups
                    for p in DEFAULT_PROFILES
                    if (m := _extract_summary_stat(g, p, metric_key)[0]) is not None
                ],
                default=0.02,
            )
            y_low, y_high = 0.0, max(0.03, top * 1.45)

        for idx, grp in enumerate(active_groups):
            offset = (idx - (n_models - 1) / 2.0) * width
            valid_x: list[float] = []
            valid_means: list[float] = []
            valid_stds: list[float] = []
            missing_x: list[float] = []
            for p_idx, prof in enumerate(DEFAULT_PROFILES):
                m, s = _extract_summary_stat(grp, prof, metric_key)
                x_pos = float(x[p_idx]) + offset
                if m is None:
                    missing_x.append(x_pos)
                else:
                    valid_x.append(x_pos)
                    valid_means.append(m)
                    valid_stds.append(s if s is not None else 0.0)

            if valid_x:
                bars = ax.bar(
                    valid_x,
                    valid_means,
                    width=width,
                    yerr=valid_stds,
                    capsize=4,
                    label=grp["display_name"],
                )
                for bar, mean_val, std_val in zip(bars, valid_means, valid_stds):
                    y_pos = bar.get_height() + std_val + (0.003 if metric_key == "f1_macro" else 0.0005)
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        y_pos,
                        f"{mean_val:.4f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
            else:
                # Preserve legend entry without plotting fabricated zero bars.
                ax.bar([], [], width=width, label=grp["display_name"])

            for x_pos in missing_x:
                ax.text(
                    x_pos,
                    y_low + (y_high - y_low) * 0.03,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    style="italic",
                    color="#666666",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{p} ({_profile_tag(p)})" for p in DEFAULT_PROFILES], fontsize=9)
        ax.set_ylabel(metric_key, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(y_low, y_high)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        out_path = fig_dir / filename
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        generated.append(filename)

    return generated


def _write_csv_lf(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_w06_a3_pipeline(
    w05_a2_root: Path,
    w06_a2_root: Path | None,
    out_dir: Path,
    *,
    candidate_models: Sequence[tuple[str, str]] = (("cnn1d", "1D-CNN (W06)"), ("lstm", "LSTM (W06)")),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run fair W05 MLP vs W06 1D-CNN/LSTM comparison without fabricating missing W06 data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = out_dir / "confusion_matrix"
    fig_dir = out_dir / "figures"
    # Clean stale artifacts from any prior run so BLOCKED reruns never retain old matrices/charts.
    for stale_dir in (cm_dir, fig_dir):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    evaluator = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True, zero_division=0.0)
    seen_npz_paths: set[Path] = set()
    seen_npz_hashes: dict[str, tuple[str, Path]] = {}

    def _register_npz_artifact(run_id: str, npz_path: Path) -> None:
        resolved = npz_path.resolve()
        if resolved in seen_npz_paths:
            raise ValueError(
                f"DUPLICATE_ARTIFACT_PATH: prediction artifact reused across architectures: {resolved}"
            )
        seen_npz_paths.add(resolved)
        digest = _compute_sha256(npz_path)
        if digest in seen_npz_hashes:
            prev_run_id, prev_path = seen_npz_hashes[digest]
            raise ValueError(
                f"DUPLICATE_ARTIFACT_CONTENT: {run_id} ({npz_path.name}) has identical SHA-256 "
                f"{digest[:16]}... to {prev_run_id} ({prev_path.name})"
            )
        seen_npz_hashes[digest] = (run_id, resolved)

    mlp_spec = discover_w05_mlp_specs(w05_a2_root)
    for spec in mlp_spec.eval_specs:
        _register_npz_artifact(spec.run_id, spec.npz_path)
    mlp_group = evaluate_model_group(mlp_spec, evaluator, ddof=1, observation_type="observed")
    ref_split_hash: str | None = mlp_group.get("split_manifest_sha256")

    # Export Confusion Matrix PNG/CSV/JSON for verified W05 best MLP runs as comparability anchor.
    cm_exports: dict[str, Any] = {}
    for run in mlp_group["runs"]:
        if run.get("checkpoint_verified"):
            cm_arr = np.asarray(run["confusion_matrix"], dtype=np.int64)
            cm_exports[run["run_id"]] = export_confusion_matrix(
                cm_arr,
                run_id=run["run_id"],
                class_order=DEFAULT_CLASS_ORDER,
                cm_dir=cm_dir,
                fig_dir=fig_dir,
            )

    candidate_groups: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    missing_by_model: dict[str, list[str]] = {}

    effective_w06_root = w06_a2_root if w06_a2_root is not None else w05_a2_root
    for cand_id, cand_label in candidate_models:
        cand_spec, missing = discover_candidate_runs(
            effective_w06_root,
            model_id=cand_id,
            display_name=cand_label,
        )
        missing_by_model[cand_id] = missing
        for spec in cand_spec.eval_specs:
            _register_npz_artifact(spec.run_id, spec.npz_path)
        if cand_spec.eval_specs:
            cand_group = evaluate_model_group(
                cand_spec,
                evaluator,
                ddof=1,
                observation_type="observed",
                expected_split_manifest_sha256=ref_split_hash,
            )
            if ref_split_hash is None:
                ref_split_hash = cand_group.get("split_manifest_sha256")
            for run in cand_group["runs"]:
                if run.get("checkpoint_verified"):
                    cm_arr = np.asarray(run["confusion_matrix"], dtype=np.int64)
                    cm_exports[run["run_id"]] = export_confusion_matrix(
                        cm_arr,
                        run_id=run["run_id"],
                        class_order=DEFAULT_CLASS_ORDER,
                        cm_dir=cm_dir,
                        fig_dir=fig_dir,
                    )
        else:
            cand_group = {
                "model_id": cand_id,
                "display_name": cand_label,
                "observation_type": "not_available",
                "split_manifest_sha256": None,
                "runs": [],
                "profile_summaries": {},
            }
        candidate_groups.append(cand_group)
        comparisons.append(compare_architecture_pair(mlp_group, cand_group, ddof=1))

    all_groups = [mlp_group, *candidate_groups]
    chart_files = plot_model_comparison_charts(all_groups, fig_dir=fig_dir, require_png=True)

    # Per-seed CSV across all evaluated observed runs
    per_seed_cols = (
        "model_id",
        "display_name",
        "run_id",
        "model_profile",
        "seed",
        "observation_type",
        "sample_count",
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
        "attack_roc_auc",
        "attack_average_precision",
        "checkpoint_verification_status",
        "comparability_mode",
    )
    per_seed_rows = [
        {col: r.get(col) for col in per_seed_cols}
        for grp in all_groups
        for r in grp["runs"]
    ]
    per_seed_csv = out_dir / "model_comparison_per_seed.csv"
    _write_csv_lf(per_seed_csv, per_seed_cols, per_seed_rows)

    # Mean +/- Std summary CSV (ddof=1)
    summary_cols = (
        "model_id",
        "display_name",
        "profile",
        "metric",
        "seed_42",
        "seed_43",
        "seed_44",
        "mean",
        "std_ddof1",
        "ddof",
        "observation_type",
        "status",
    )
    summary_rows: list[dict[str, Any]] = []
    for grp in all_groups:
        if grp["runs"]:
            for prof in DEFAULT_PROFILES:
                block = grp["profile_summaries"][prof]
                for mrow in block["metrics"]:
                    summary_rows.append(
                        {
                            "model_id": grp["model_id"],
                            "display_name": grp["display_name"],
                            "profile": prof,
                            "metric": mrow["metric"],
                            "seed_42": mrow["seed_42"],
                            "seed_43": mrow["seed_43"],
                            "seed_44": mrow["seed_44"],
                            "mean": mrow["mean"],
                            "std_ddof1": mrow["std"],
                            "ddof": mrow["ddof"],
                            "observation_type": mrow["observation_type"],
                            "status": mrow["status"],
                        }
                    )
        else:
            for prof in DEFAULT_PROFILES:
                summary_rows.append(
                    {
                        "model_id": grp["model_id"],
                        "display_name": grp["display_name"],
                        "profile": prof,
                        "metric": "all_metrics",
                        "seed_42": None,
                        "seed_43": None,
                        "seed_44": None,
                        "mean": None,
                        "std_ddof1": None,
                        "ddof": 1,
                        "observation_type": "not_available",
                        "status": "BLOCKED_WAITING_W06_A2_NPZ",
                    }
                )
    summary_csv = out_dir / "model_comparison_summary.csv"
    _write_csv_lf(summary_csv, summary_cols, summary_rows)

    missing_checkpoints: dict[str, list[str]] = {}
    for grp in all_groups:
        if not grp["runs"]:
            continue
        missing_profs = [
            prof
            for prof in DEFAULT_PROFILES
            if not any(r.get("model_profile") == prof and r.get("checkpoint_verified") for r in grp["runs"])
        ]
        if missing_profs:
            missing_checkpoints[str(grp["model_id"])] = missing_profs

    has_any_w06 = any(bool(grp["runs"]) for grp in candidate_groups)
    all_runs_complete = has_any_w06 and all(c["status"] == "COMPLETE" for c in comparisons)
    if all_runs_complete and not missing_checkpoints:
        overall_status = "COMPLETE"
    elif all_runs_complete and missing_checkpoints:
        overall_status = "BLOCKED_MISSING_FROZEN_CHECKPOINT"
    else:
        overall_status = "BLOCKED_WAITING_W06_A2_NPZ"

    report_json = {
        "task_id": "SGOD-P2-W06-A3",
        "overall_status": overall_status,
        "ddof": 1,
        "require_comparable": True,
        "checkpoint_frozen_required": True,
        "w05_baseline_observed_runs": len(mlp_group["runs"]),
        "w06_candidate_observed_runs": sum(len(g["runs"]) for g in candidate_groups),
        "missing_w06_inputs": missing_by_model,
        "missing_frozen_checkpoints": missing_checkpoints,
        "comparisons": comparisons,
        "charts_generated": chart_files,
        "confusion_matrix_exports": sorted(cm_exports.keys()),
        "models": [
            {
                "model_id": grp["model_id"],
                "display_name": grp["display_name"],
                "observation_type": grp["observation_type"],
                "profile_summaries": grp["profile_summaries"],
            }
            for grp in all_groups
        ],
    }
    report_json_path = out_dir / "model_comparison_report.json"
    report_json_path.write_text(json.dumps(report_json, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Namespace SHA256SUMS.txt covering all W06-A3 deliverables when targeting repo results/w06_a3
    if repo_root is not None and out_dir.is_relative_to(repo_root):
        namespace_dirs = [
            repo_root / "docs" / "w06_a3",
            repo_root / "reports" / "a3" / "week06",
            repo_root / "src" / "w06_a3",
            repo_root / "scripts" / "w06_a3",
            repo_root / "tests" / "w06_a3",
            out_dir,
        ]
        candidate_files = sorted(
            [
                p
                for d in namespace_dirs
                if d.exists()
                for p in d.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts
            ],
            key=lambda p: p.relative_to(repo_root).as_posix(),
        )
        lines = [f"{_compute_sha256(p)}  {p.relative_to(repo_root).as_posix()}" for p in candidate_files]
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "overall_status": overall_status,
        "w05_baseline_observed_runs": len(mlp_group["runs"]),
        "w06_candidate_observed_runs": sum(len(g["runs"]) for g in candidate_groups),
        "charts_generated": chart_files,
    }
