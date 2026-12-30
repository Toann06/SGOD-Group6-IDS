"""W06-B2: Per-node class distribution audit and IID vs Non-IID comparison (REQ-05)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.federated.packed_validator import DEFAULT_CLASSES

CORE_3_SCENARIOS = (
    "iid_K5_seed42",
    "label_K5_a0.5_nsiid_seed42",
    "time_K5_seed42",
)


def _shannon_entropy_multiclass(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 6)


def _tv_distance(p_counts: Sequence[int], q_counts: Sequence[int]) -> float:
    p_tot = sum(p_counts)
    q_tot = sum(q_counts)
    if p_tot <= 0 or q_tot <= 0:
        return 0.0
    tv = 0.5 * sum(abs((p / p_tot) - (q / q_tot)) for p, q in zip(p_counts, q_counts))
    return round(tv, 6)


def _gini_imbalance(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    probs_sq = sum((c / total) ** 2 for c in counts)
    return round(1.0 - probs_sq, 6)


def audit_b1_client_stats(
    client_summary_csv: Path | str,
    *,
    expected_num_samples_json: Optional[Path | str] = None,
    w05_full_summary_json: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Audit all B1 scenarios in client_summary.csv, distinguishing stats-only vs full-verified."""
    csv_path = Path(client_summary_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"B1 client_summary.csv not found: {csv_path}")

    exp_nk_map: Dict[str, Dict[str, int]] = {}
    if expected_num_samples_json is not None and Path(expected_num_samples_json).is_file():
        raw_exp = json.loads(Path(expected_num_samples_json).read_text(encoding="utf-8"))
        # expected_num_samples.json may have nested scenario -> client_id -> n_k
        if isinstance(raw_exp, dict):
            for k, v in raw_exp.items():
                if isinstance(v, dict):
                    exp_nk_map[k] = {str(ck): int(cv) for ck, cv in v.items()}

    w05_full_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if w05_full_summary_json is not None and Path(w05_full_summary_json).is_file():
        full_list = json.loads(Path(w05_full_summary_json).read_text(encoding="utf-8"))
        for sc_entry in full_list:
            sc_name = sc_entry["scenario"]
            w05_full_map[sc_name] = {c["client_id"]: c for c in sc_entry.get("clients", [])}

    rows_by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sc = row["scenario"].strip()
            rows_by_scenario.setdefault(sc, []).append(row)

    scenario_reports: List[Dict[str, Any]] = []
    node_rows: List[Dict[str, Any]] = []

    for sc, s_rows in rows_by_scenario.items():
        global_counts = [sum(int(r[c]) for r in s_rows) for c in DEFAULT_CLASSES]
        total_train = sum(global_counts)
        is_core3 = sc in CORE_3_SCENARIOS
        has_full_b2 = sc in w05_full_map
        verification_scope = (
            "FULL_PARTITION_AND_LABEL_VERIFIED"
            if (is_core3 and has_full_b2)
            else "STATISTICS_ONLY_AUDIT"
        )

        client_tvs: List[float] = []
        client_entropies: List[float] = []
        missing_class_clients: List[str] = []
        nk_mismatches = 0

        for r in s_rows:
            cid = r["client_id"].strip()
            n_k = int(r["n_k"])
            cls_counts = [int(r[c]) for c in DEFAULT_CLASSES]
            if sum(cls_counts) != n_k:
                raise ValueError(f"{sc}/{cid}: class sum {sum(cls_counts)} != n_k {n_k}")
            if sc in exp_nk_map and cid in exp_nk_map[sc] and exp_nk_map[sc][cid] != n_k:
                nk_mismatches += 1
            if has_full_b2 and cid in w05_full_map[sc]:
                b2_c = w05_full_map[sc][cid]
                if b2_c["actual_nk"] != n_k or any(b2_c["class_counts"][c] != int(r[c]) for c in DEFAULT_CLASSES):
                    raise ValueError(f"{sc}/{cid}: B1 client_summary.csv disagrees with W05-B2 full validation")

            missing = [c for c, cnt in zip(DEFAULT_CLASSES, cls_counts) if cnt == 0]
            if missing:
                missing_class_clients.append(cid)
            tv = _tv_distance(cls_counts, global_counts)
            ent = _shannon_entropy_multiclass(cls_counts)
            gini = _gini_imbalance(cls_counts)
            atk_ratio = round(float(r["attack_ratio"]), 6)
            weights = [float(r[f"weight_{c}"]) for c in DEFAULT_CLASSES if float(r[f"weight_{c}"]) > 0]
            max_w = round(max(weights), 4) if weights else 0.0

            client_tvs.append(tv)
            client_entropies.append(ent)
            node_rows.append({
                "scenario": sc,
                "client_id": cid,
                "verification_scope": verification_scope,
                "n_k": n_k,
                "normal": cls_counts[0],
                "dos": cls_counts[1],
                "fuzzy": cls_counts[2],
                "gear": cls_counts[3],
                "rpm": cls_counts[4],
                "attack_ratio": atk_ratio,
                "missing_classes": ",".join(missing) if missing else "none",
                "tv_to_global": tv,
                "shannon_entropy_5class": ent,
                "gini_imbalance": gini,
                "max_pos_class_weight": max_w,
            })

        scenario_reports.append({
            "scenario": sc,
            "verification_scope": verification_scope,
            "num_clients": len(s_rows),
            "total_train_rows": total_train,
            "min_nk": min(int(r["n_k"]) for r in s_rows),
            "max_nk": max(int(r["n_k"]) for r in s_rows),
            "mean_tv_to_global": round(sum(client_tvs) / len(client_tvs), 6),
            "max_tv_to_global": max(client_tvs),
            "mean_entropy_5class": round(sum(client_entropies) / len(client_entropies), 6),
            "missing_class_clients": missing_class_clients,
            "nk_mismatches_vs_expected": nk_mismatches,
        })

    return {
        "total_scenarios": len(scenario_reports),
        "core3_full_verified_count": sum(
            1 for s in scenario_reports if s["verification_scope"] == "FULL_PARTITION_AND_LABEL_VERIFIED"
        ),
        "stats_only_count": sum(
            1 for s in scenario_reports if s["verification_scope"] == "STATISTICS_ONLY_AUDIT"
        ),
        "scenarios": scenario_reports,
        "nodes": node_rows,
    }


def _render_tv_svg(scenarios: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    width, height = 760, 340
    left, top, plot_w, plot_h = 220, 45, 480, 240
    n = max(1, len(scenarios))
    bar_h = max(14, int(plot_h / n) - 8)
    max_tv = max([float(s["max_tv_to_global"]) for s in scenarios] + [0.1])

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="25" text-anchor="middle" font-family="Arial" font-size="14" font-weight="bold">W06-B2: Mean &amp; Max TV Distance to Global Across 8 B1 Scenarios</text>',
    ]
    for i, sc in enumerate(scenarios):
        y = top + i * (bar_h + 8)
        mean_w = int((float(sc["mean_tv_to_global"]) / max_tv) * plot_w)
        color = "#1f77b4" if sc["verification_scope"] == "FULL_PARTITION_AND_LABEL_VERIFIED" else "#7f7f7f"
        lines.append(
            f'<text x="{left - 8}" y="{y + bar_h - 3}" text-anchor="end" font-family="Arial" font-size="11">{sc["scenario"]}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y}" width="{max(2, mean_w)}" height="{bar_h}" fill="{color}"/>')
        lines.append(
            f'<text x="{left + mean_w + 6}" y="{y + bar_h - 3}" font-family="Arial" font-size="10">'
            f'mean={sc["mean_tv_to_global"]:.4f} ({sc["verification_scope"][:4]})</text>'
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_w06_distribution_artifacts(
    audit_payload: Mapping[str, Any],
    output_dir: Path | str,
) -> Dict[str, str]:
    """Write reproducible CSV, JSON, Markdown, and SVG distribution comparison artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_p = out / "w06_8scenario_b1_stats_audit.json"
    json_p.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

    node_csv = out / "w06_node_class_distribution.csv"
    nodes = audit_payload["nodes"]
    if nodes:
        with node_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(nodes[0].keys()))
            writer.writeheader()
            writer.writerows(nodes)

    sc_csv = out / "w06_scenario_comparison.csv"
    scenarios = audit_payload["scenarios"]
    if scenarios:
        cols = [k for k in scenarios[0].keys() if k != "missing_class_clients"]
        with sc_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for sc in scenarios:
                writer.writerow({k: sc[k] for k in cols})

    svg_p = out / "w06_8scenario_tv_heterogeneity.svg"
    _render_tv_svg(scenarios, svg_p)

    return {
        "json": str(json_p),
        "node_csv": str(node_csv),
        "scenario_csv": str(sc_csv),
        "svg": str(svg_p),
    }
