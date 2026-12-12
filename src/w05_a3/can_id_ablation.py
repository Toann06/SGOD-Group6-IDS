"""Paired 3-seed CAN-ID Ablation analysis (b2_baseline_a_23 vs b2_baseline_b_22)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def compute_can_id_ablation(
    runs: Sequence[Mapping[str, Any]],
    *,
    profile_with_id: str = "b2_baseline_a_23",
    profile_without_id: str = "b2_baseline_b_22",
    seeds: Sequence[int] = (42, 43, 44),
    ddof: int = 1,
) -> dict[str, Any]:
    """Compute paired seed-by-seed and mean +/- std deltas (23f - 22f) strictly on observed runs."""
    map_a: dict[int, Mapping[str, Any]] = {}
    map_b: dict[int, Mapping[str, Any]] = {}
    for r in runs:
        prof = r.get("model_profile")
        if prof not in {profile_with_id, profile_without_id}:
            continue
        obs_type = str(r.get("observation_type", "observed"))
        if obs_type != "observed":
            raise ValueError(f"NON_OBSERVED_RUN: refusing ablation on {prof} seed={r.get('seed')} ({obs_type!r}).")
        s = int(r["seed"])
        target = map_a if prof == profile_with_id else map_b
        if s in target:
            raise ValueError(f"DUPLICATE_SEED: duplicate seed={s} for profile={prof!r}")
        target[s] = r

    paired_seeds = [s for s in seeds if s in map_a and s in map_b]
    if not paired_seeds:
        return {
            "status": "MISSING_PAIRED_RUNS",
            "paired_seeds": [],
            "per_seed_deltas": [],
            "summary_delta_23f_minus_22f": {},
        }

    metric_names = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "benign_fpr")
    per_seed_deltas: list[dict[str, Any]] = []
    for s in paired_seeds:
        ra, rb = map_a[s], map_b[s]
        row: dict[str, Any] = {"seed": s}
        for mk in metric_names:
            row[f"delta_{mk}"] = float(ra[mk]) - float(rb[mk])
        row["delta_fuzzy_recall"] = float(ra["per_class"]["fuzzy"]["recall"]) - float(
            rb["per_class"]["fuzzy"]["recall"]
        )
        row["delta_fuzzy_f1"] = float(ra["per_class"]["fuzzy"]["f1"]) - float(rb["per_class"]["fuzzy"]["f1"])
        per_seed_deltas.append(row)

    summary_delta: dict[str, dict[str, float | None]] = {}
    for mk in (*metric_names, "fuzzy_recall", "fuzzy_f1"):
        vals = [float(r[f"delta_{mk}"]) for r in per_seed_deltas]
        summary_delta[mk] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)) if len(vals) >= 2 else None,
        }

    return {
        "status": f"COMPLETE ({len(paired_seeds)}/{len(seeds)} paired seeds)",
        "profile_with_id": profile_with_id,
        "profile_without_id": profile_without_id,
        "scope_note": "Measures effect of removing direct can_id_int column; per-ID temporal features remain per B2 spec.",
        "paired_seeds": paired_seeds,
        "ddof": ddof,
        "per_seed_deltas": per_seed_deltas,
        "summary_delta_23f_minus_22f": summary_delta,
    }
