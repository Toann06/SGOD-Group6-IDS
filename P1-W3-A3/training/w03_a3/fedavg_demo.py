"""FedAvg aggregation, checkpoint selection, and separated latency/overhead summary (W03 A3)."""

from __future__ import annotations

import math
from typing import Any, Sequence


def fedavg(
    updates: Sequence[tuple[Sequence[float], int, bool]],
    previous_weights: Sequence[float],
) -> tuple[list[float], dict[str, Any]]:
    """Aggregate accepted client updates weighted by raw n(k); keep previous if S(t) is empty."""
    if not previous_weights or not all(math.isfinite(x) for x in previous_weights):
        raise ValueError("Invalid previous weights")
    valid = [
        (list(w), n)
        for w, n, accepted in updates
        if accepted and type(n) is int and n > 0 and all(math.isfinite(x) for x in w)
    ]
    if not valid:
        return list(previous_weights), {
            "accepted_clients": 0,
            "total_samples": 0,
            "round_failed": True,
        }

    dim = len(previous_weights)
    if any(len(w) != dim for w, _ in valid):
        raise ValueError("Shape mismatch across client weight vectors")

    total_samples = sum(n for _, n in valid)
    aggregated = [
        math.fsum(w[idx] * (n / total_samples) for w, n in valid) for idx in range(dim)
    ]
    return aggregated, {
        "accepted_clients": len(valid),
        "total_samples": total_samples,
        "round_failed": False,
    }


def select_best_checkpoint(
    round_logs: Sequence[dict[str, Any]], patience: int = 5
) -> dict[str, Any]:
    """Select checkpoint by max validation macro_f1, tie-breaking by min validation loss."""
    if type(patience) is not int or patience < 1:
        raise ValueError("patience must be positive")
    if not round_logs:
        raise ValueError("round_logs must not be empty")
    if any(
        e.get("macro_f1") is None
        or not math.isfinite(e["macro_f1"])
        or not math.isfinite(e["val_loss"])
        for e in round_logs
    ):
        raise ValueError("Undefined or non-finite validation metrics")

    best = round_logs[0]
    no_improve = 0
    stopped_early_at = None

    for entry in round_logs[1:]:
        better_f1 = entry["macro_f1"] > best["macro_f1"]
        tie_better_loss = (
            entry["macro_f1"] == best["macro_f1"] and entry["val_loss"] < best["val_loss"]
        )
        if better_f1 or tie_better_loss:
            best = entry
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and stopped_early_at is None:
                stopped_early_at = entry["round"]
                break

    return {
        "best_round": best["round"],
        "best_macro_f1": best["macro_f1"],
        "best_val_loss": best["val_loss"],
        "stopped_early_at": stopped_early_at,
    }


def summarize_separated_latency(
    records: Sequence[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Summarize separated IDS inference vs FL communication vs Blockchain verification latency (ms)."""
    if not records:
        raise ValueError("Latency records must not be empty")
    fields = ("ids_inference_ms", "fl_communication_ms", "blockchain_verify_ms")
    out: dict[str, dict[str, float]] = {}
    for f in fields:
        vals = [float(r[f]) for r in records if f in r]
        if not vals:
            continue
        if any(not math.isfinite(v) or v < 0 for v in vals):
            raise ValueError(f"Invalid latency value in {f}")
        s = sorted(vals)
        p95_idx = min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)
        out[f] = {
            "mean_ms": round(sum(vals) / len(vals), 4),
            "p95_ms": round(s[p95_idx], 4),
            "max_ms": round(s[-1], 4),
            "n": len(vals),
        }
    return out
