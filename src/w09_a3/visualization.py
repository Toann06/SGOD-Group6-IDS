"""Visualization utilities for SGOD-P3-W09-A3 Before-After Metrics."""

from __future__ import annotations

import importlib
import re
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

MODEL_DISPLAY: dict[str, str] = {
    "mlp_23f": "MLP 23f (v1.0.0)",
    "cnn1d_23f": "1D-CNN 23f (v2.0.0)",
}

SCENARIO_LABELS: dict[str, str] = {
    "intact_all_honest_l1": "Intact Honest\n(L1)",
    "intact_all_honest_l123": "Intact Honest\n(L1+L2+L3)",
    "transit_bit_flip_lsb_no_verify": "Bit-Flip LSB\n(No Verify)",
    "transit_bit_flip_lsb_verified": "Bit-Flip LSB\n(L1 Verified)",
    "transit_bit_flip_exp_no_verify": "Bit-Flip Exp\n(No Verify)",
    "transit_bit_flip_exp_verified": "Bit-Flip Exp\n(L1 Verified)",
    "transit_corrupt_payload_verified": "Corrupt Bytes\n(L1 Verified)",
    "transit_nan_weights_verified": "NaN Weights\n(L1 Verified)",
    "replay_duplicate_and_nonce_verified": "Replay/Nonce\n(L1 Verified)",
    "metadata_and_auth_tamper_verified": "Metadata/Auth\n(L1 Verified)",
    "poison_sign_flip_valid_hash_l1_only": "Sign-Flip Poison\n(L1 Only)",
    "poison_sign_flip_valid_hash_l123": "Sign-Flip Poison\n(L1+L2+L3)",
    "poison_head_valid_hash_l1_only": "Head Poison\n(L1 Only)",
    "poison_head_valid_hash_l123": "Head Poison\n(L1+L2+L3)",
}

PAIR_LABELS: dict[str, str] = {
    "CF-INTACT-RETENTION": "Intact Retention\n(L1 -> L123)",
    "CF-TRANSIT-LSB": "Transit LSB\n(NoVer -> L1)",
    "CF-TRANSIT-EXP": "Transit Exponent\n(NoVer -> L1)",
    "CF-POISON-SIGNFLIP": "Sign-Flip\nValid Hash\n(L1 -> L123)",
    "CF-POISON-HEAD": "Head Poison\nValid Hash\n(L1 -> L123)",
}


def _require_matplotlib() -> Any:
    if not HAS_MATPLOTLIB or plt is None:
        raise RuntimeError("matplotlib is required to render W09-A3 charts.")
    return plt


def _format_eval_scope_label(dataset_scope: str | None) -> str:
    if not dataset_scope or not dataset_scope.strip():
        return "Locked Evaluation Split"
    m = re.search(r"test\s*=\s*([0-9,]+)\s*samples", dataset_scope, re.IGNORECASE)
    if m:
        return f"{m.group(1)} HCRL Test Samples"
    clean = dataset_scope.strip()
    return clean if len(clean) <= 56 else clean[:53] + "..."


def plot_before_after_macro_f1_by_scenario(
    within_round: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    dataset_scope: str | None = None,
) -> Path:
    """Plot Before-Round vs After-Round Macro-F1 across observed scenarios without fabricating zeros."""
    mp_plt = _require_matplotlib()
    preferred_scenarios = (
        "intact_all_honest_l1",
        "transit_bit_flip_exp_no_verify",
        "transit_bit_flip_exp_verified",
        "replay_duplicate_and_nonce_verified",
        "metadata_and_auth_tamper_verified",
        "poison_sign_flip_valid_hash_l1_only",
        "poison_sign_flip_valid_hash_l123",
        "poison_head_valid_hash_l1_only",
        "poison_head_valid_hash_l123",
    )
    by_key = {(str(r["model_label"]), str(r["scenario_id"])): r for r in within_round}
    models: list[str] = []
    for r in within_round:
        ml = str(r["model_label"])
        if ml not in models:
            models.append(ml)
    if not models:
        models = ["no_models"]

    observed_scenarios: list[str] = []
    for r in within_round:
        sc = str(r["scenario_id"])
        if sc not in observed_scenarios:
            observed_scenarios.append(sc)
    key_scenarios = tuple(s for s in preferred_scenarios if s in observed_scenarios)
    if not key_scenarios:
        key_scenarios = tuple(observed_scenarios)

    eval_label = _format_eval_scope_label(dataset_scope)
    fig, axes = mp_plt.subplots(len(models), 1, figsize=(13.5, 4.4 * len(models)), sharex=True)
    if len(models) == 1:
        axes = [axes]

    x = np.arange(len(key_scenarios))
    width = 0.36
    for ax, m in zip(axes, models):
        if not key_scenarios or m == "no_models":
            ax.text(0.5, 0.5, "N/A — No within-round scenarios available", ha="center", va="center", transform=ax.transAxes, fontsize=11)
            ax.set_ylim(0, 113)
            ax.set_ylabel("Test Macro-F1 (%)", fontsize=10)
            ax.set_title(f"{MODEL_DISPLAY.get(m, m)} — Before vs After FL Round ({eval_label})", fontsize=11, fontweight="bold")
            continue

        b_x, b_h, a_x, a_h, a_col, missing_x = [], [], [], [], [], []
        for idx_s, s in enumerate(key_scenarios):
            row = by_key.get((m, s))
            if row is None or row.get("before_macro_f1") is None or row.get("after_macro_f1") is None:
                missing_x.append(idx_s)
                continue
            bv = float(row["before_macro_f1"]) * 100.0
            av = float(row["after_macro_f1"]) * 100.0
            b_x.append(idx_s - width / 2)
            b_h.append(bv)
            a_x.append(idx_s + width / 2)
            a_h.append(av)
            a_col.append("#dc2626" if av < bv - 5.0 else "#16a34a")

        if b_x:
            bars_b = ax.bar(b_x, b_h, width, label="Before Round (W_{t-1})", color="#64748b", edgecolor="#1e293b", linewidth=0.7)
            bars_a = ax.bar(a_x, a_h, width, label="After Round (W_t)", color=a_col, edgecolor="#1e293b", linewidth=0.7)
            for bar in bars_b:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
            for bar in bars_a:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")
            ax.legend(loc="lower left", fontsize=9)
        for mx in missing_x:
            ax.text(mx, 6.0, "N/A", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#64748b")

        ax.set_ylim(0, 113)
        ax.set_ylabel("Test Macro-F1 (%)", fontsize=10)
        ax.set_title(f"{MODEL_DISPLAY.get(m, m)} — Before vs After FL Round on {eval_label}", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([SCENARIO_LABELS.get(s, s) for s in key_scenarios], fontsize=8.5)
    fig.suptitle("SGOD-P3-W09-A3: Before vs After FL Round Macro-F1 Comparison", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    mp_plt.close(fig)
    return out_path


def plot_counterfactual_defense_rescue(
    counterfactual_pairs: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Plot Before Defense (Attack/Unverified) vs After Defense (Protected) Macro-F1 pairs."""
    mp_plt = _require_matplotlib()
    valid = [p for p in counterfactual_pairs if p.get("status") == "COMPUTED"]
    models = list(dict.fromkeys(str(p["model_label"]) for p in counterfactual_pairs))

    if not models:
        fig, ax = mp_plt.subplots(1, 1, figsize=(8.0, 4.8))
        ax.text(
            0.5,
            0.5,
            "No computed counterfactual pairs available (ALL PENDING)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            color="#475569",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel("Post-Round Test Macro-F1 (%)", fontsize=10)
        fig.suptitle("SGOD-P3-W09-A3: Counterfactual Defense Rescue (Before vs After Gate Activation)", fontsize=12.5, fontweight="bold", y=0.96)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        mp_plt.close(fig)
        return out_path

    pair_order = [
        "CF-INTACT-RETENTION",
        "CF-TRANSIT-LSB",
        "CF-TRANSIT-EXP",
        "CF-POISON-SIGNFLIP",
        "CF-POISON-HEAD",
    ]
    for p in valid:
        pid = str(p["pair_id"])
        if pid not in pair_order:
            pair_order.append(pid)
    by_key = {(str(p["model_label"]), str(p["pair_id"])): p for p in valid}

    fig, axes = mp_plt.subplots(1, len(models), figsize=(6.8 * len(models), 5.4), sharey=True)
    if len(models) == 1:
        axes = [axes]

    width = 0.35
    for ax, m in zip(axes, models):
        active_pairs = [pid for pid in pair_order if (m, pid) in by_key]
        x = np.arange(len(active_pairs))
        xs, before_f1, after_f1 = [], [], []
        for xi, pid in enumerate(active_pairs):
            pair = by_key[(m, pid)]
            before = pair.get("before_defense_macro_f1")
            after = pair.get("after_defense_macro_f1")
            if before is None or after is None:
                ax.text(xi, 52, "N/A", ha="center", va="center", color="#64748b")
                continue
            xs.append(xi)
            before_f1.append(float(before) * 100.0)
            after_f1.append(float(after) * 100.0)

        if xs:
            positions = np.asarray(xs)
            ax.bar(positions - width / 2, before_f1, width, label="Before Defense (Baseline/Unblocked)", color="#f97316", edgecolor="#1e293b", linewidth=0.7)
            ax.bar(positions + width / 2, after_f1, width, label="After Defense (Gate Enabled)", color="#0284c7", edgecolor="#1e293b", linewidth=0.7)
            for xi, b, a in zip(xs, before_f1, after_f1):
                g = a - b
                ax.text(xi - width / 2, b + 1.5, f"{b:.1f}%", ha="center", va="bottom", fontsize=7.5)
                ax.text(xi + width / 2, a + 1.5, f"{a:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
                if abs(g) > 1.0:
                    g_col = "#15803d" if g > 0 else "#dc2626"
                    ax.text(xi, max(a, b) + 7.5, f"{g:+.1f} pp", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=g_col)
            ax.legend(loc="lower left", fontsize=8.5)
        elif not active_pairs:
            ax.text(0.5, 0.5, "N/A — ALL PENDING", ha="center", va="center", transform=ax.transAxes, fontsize=11, color="#64748b")
        if active_pairs:
            ax.set_xlim(-0.5, len(active_pairs) - 0.5)

        ax.set_ylim(0, 118)
        ax.set_xticks(x)
        ax.set_xticklabels([PAIR_LABELS.get(pid, pid) for pid in active_pairs], fontsize=8.2)
        ax.set_title(MODEL_DISPLAY.get(m, m), fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Post-Round Test Macro-F1 (%)", fontsize=10)
    fig.suptitle("SGOD-P3-W09-A3: Counterfactual Defense Rescue (Before vs After Gate Activation)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    mp_plt.close(fig)
    return out_path


def plot_security_rates_and_per_class_fnr(
    security_kpis: Mapping[str, Any],
    within_round: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Plot 2-panel chart: (a) Security Gate Rates (%) and (b) Within-Round Per-Class Attack ΔFNR."""
    mp_plt = _require_matplotlib()
    all_kpi = security_kpis["all_models"]

    gate_labels = [
        "HMDR\n(No Verify)",
        "HMDR\n(L1 Gate)",
        "Replay/Meta\nRRR (L1)",
        "Benign\nFRR (Active)",
        "Poison Det.\n(L1-Only)",
        "Poison Quar.\n(L1+L2+L3)",
    ]
    raw_gate_vals: list[float | None] = [
        all_kpi["hmdr_before_no_verify"]["value"],
        all_kpi["hmdr_after_l1_verified"]["value"],
        all_kpi["rrr_replay_and_metadata"]["value"],
        all_kpi["frr_benign_honest"]["value"],
        all_kpi["poisoning_l1_only"]["detection_rate"],
        all_kpi["poisoning_three_layer_gate"]["quarantine_rate"],
    ]
    gate_colors = ["#dc2626", "#16a34a", "#16a34a", "#0284c7", "#dc2626", "#16a34a"]

    fig, (ax1, ax2) = mp_plt.subplots(1, 2, figsize=(13.6, 5.2))
    x1 = np.arange(len(gate_labels))
    for idx_g, (raw_v, col) in enumerate(zip(raw_gate_vals, gate_colors)):
        if raw_v is None:
            ax1.bar(idx_g, 0.0, width=0.58, color="#cbd5e1", edgecolor="#94a3b8", linewidth=0.7, hatch="//")
            ax1.text(idx_g, 3.0, "N/A", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#64748b")
        else:
            v_pct = float(raw_v) * 100.0
            ax1.bar(idx_g, v_pct, width=0.58, color=col, edgecolor="#1e293b", linewidth=0.7)
            ax1.text(idx_g, v_pct + 1.8, f"{v_pct:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(gate_labels, fontsize=8.5)
    ax1.set_ylabel("Rate (%)", fontsize=10)
    total_events = int(all_kpi.get("total_audit_events", 0))
    ax1.set_title(f"(a) Security Verification & Boundary Rates (All {total_events} Events)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Within-round per-class attack FNR shift for dynamically selected reference model
    by_key = {(str(r["model_label"]), str(r["scenario_id"])): r for r in within_round}
    models_available: list[str] = []
    for r in within_round:
        ml = str(r["model_label"])
        if ml not in models_available:
            models_available.append(ml)
    target_model = "cnn1d_23f" if "cnn1d_23f" in models_available else (models_available[0] if models_available else "N/A")
    target_display = MODEL_DISPLAY.get(target_model, target_model)

    atk_classes = ("dos", "fuzzy", "gear", "rpm")
    compare_scenarios = (
        ("transit_bit_flip_exp_no_verify", "Bit-Flip Exp (No Verify)", "#f59e0b"),
        ("poison_head_valid_hash_l1_only", "Head Poison (L1 Only)", "#dc2626"),
        ("poison_head_valid_hash_l123", "Head Poison (L1+L2+L3)", "#16a34a"),
    )
    present_compare = [item for item in compare_scenarios if (target_model, item[0]) in by_key]
    x2 = np.arange(len(atk_classes))
    if not present_compare:
        ax2.text(
            0.5,
            0.5,
            f"N/A — Reference failure/defended scenarios absent for {target_display}",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=9.5,
            color="#64748b",
        )
    else:
        w2 = 0.25
        n_s = len(present_compare)
        for idx, (sc_id, leg, col) in enumerate(present_compare):
            row = by_key[(target_model, sc_id)]
            offset = (idx - (n_s - 1) / 2.0) * w2
            plotted_any = False
            for c_idx, c_name in enumerate(atk_classes):
                raw_d = row["per_class_fnr"][c_name]["delta"]
                if raw_d is None:
                    ax2.text(c_idx + offset, 2.0, "N/A", ha="center", va="bottom", fontsize=7.0, color="#64748b")
                    continue
                v = float(raw_d) * 100.0
                lbl = leg if not plotted_any else None
                plotted_any = True
                ax2.bar(c_idx + offset, v, w2, label=lbl, color=col, edgecolor="#1e293b", linewidth=0.7)
                ax2.text(c_idx + offset, max(v, 0.0) + 1.5, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.5)
        ax2.legend(loc="upper center", ncol=min(3, n_s), fontsize=8.0, frameon=True)

    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    lowest = min((bar.get_height() for bar in ax2.patches), default=0.0)
    ax2.set_ylim(min(-5, lowest - 5), 132)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c.upper() for c in atk_classes], fontsize=9.5)
    ax2.set_ylabel("Within-Round ΔAttack FNR (pp, lower is better)", fontsize=10)
    ax2.set_title(f"(b) {target_display} Within-Round Attack ΔFNR (Unverified / L1-Only vs L1+L2+L3)", fontsize=10.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("SGOD-P3-W09-A3: REQ-09 Security Gate Rates & Within-Round Per-Class Attack ΔFNR", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    mp_plt.close(fig)
    return out_path
