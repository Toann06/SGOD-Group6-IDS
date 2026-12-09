"""Client distribution analysis and zero-dependency SVG chart export (SGOD-P2-W04-B2)."""

from __future__ import annotations

import csv
import html
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.federated.contracts import PartitionBundle, PartitionContract


def _shannon_entropy_binary(normal_count: int, attack_count: int) -> float:
    total = normal_count + attack_count
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in (normal_count, attack_count):
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return round(entropy, 6)


def analyze_client_distribution(
    bundle: PartitionBundle,
    contract: Optional[PartitionContract] = None,
) -> Dict[str, Any]:
    """Compute per-client and aggregate class/sample distributions.

    Does not apply any unofficial class imbalance threshold or conclude IID vs. Non-IID
    from a single metric or chart.
    """
    cfg = contract or PartitionContract(data_source_type=bundle.data_source_type)
    clients_list = bundle.clients if isinstance(bundle.clients, list) else []

    raw_client_rows: List[Dict[str, Any]] = []
    global_attack_types: Counter[str] = Counter()
    total_samples_all = 0
    total_normal_all = 0
    total_attack_all = 0
    total_unknown_all = 0
    total_missing_all = 0

    for idx, client_obj in enumerate(clients_list):
        if not isinstance(client_obj, dict):
            continue
        cid = str(client_obj.get("client_id") or f"<invalid_{idx}>")
        samples = client_obj.get("samples")
        if not isinstance(samples, list):
            samples = []

        normal_count = 0
        attack_count = 0
        unknown_label_count = 0
        missing_label_count = 0
        attack_type_counts: Counter[str] = Counter()

        for rec in samples:
            if not isinstance(rec, dict):
                missing_label_count += 1
                continue
            lbl = rec.get("label")
            if lbl is None:
                missing_label_count += 1
            elif isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in cfg.allowed_labels:
                unknown_label_count += 1
            elif lbl == 0:
                normal_count += 1
            elif lbl == 1:
                attack_count += 1

            atype = rec.get("attack_type")
            if isinstance(atype, str) and atype.strip():
                atype_clean = atype.strip()
                attack_type_counts[atype_clean] += 1
                global_attack_types[atype_clean] += 1

        c_total = len(samples)
        valid_labeled = normal_count + attack_count
        normal_ratio = round(normal_count / c_total, 6) if c_total > 0 else 0.0
        attack_ratio = round(attack_count / c_total, 6) if c_total > 0 else 0.0

        missing_classes: List[int] = []
        if normal_count == 0:
            missing_classes.append(0)
        if attack_count == 0:
            missing_classes.append(1)

        if normal_count > 0 and attack_count > 0:
            maj = max(normal_count, attack_count)
            min_c = min(normal_count, attack_count)
            imbalance_ratio: Any = round(maj / min_c, 6)
        elif valid_labeled > 0:
            imbalance_ratio = "SINGLE_CLASS_ONLY"
        else:
            imbalance_ratio = "NO_VALID_LABELS"

        raw_client_rows.append(
            {
                "client_id": cid,
                "total_samples": c_total,
                "normal_count": normal_count,
                "attack_count": attack_count,
                "normal_ratio": normal_ratio,
                "attack_ratio": attack_ratio,
                "attack_type_distribution": dict(sorted(attack_type_counts.items())),
                "unknown_label_count": unknown_label_count,
                "missing_label_count": missing_label_count,
                "missing_classes": missing_classes,
                "class_imbalance_ratio": imbalance_ratio,
                "binary_entropy_bits": _shannon_entropy_binary(normal_count, attack_count),
            }
        )

        total_samples_all += c_total
        total_normal_all += normal_count
        total_attack_all += attack_count
        total_unknown_all += unknown_label_count
        total_missing_all += missing_label_count

    for row in raw_client_rows:
        row["contribution_ratio"] = (
            round(row["total_samples"] / total_samples_all, 6)
            if total_samples_all > 0
            else 0.0
        )

    counts = [r["total_samples"] for r in raw_client_rows]
    if counts:
        mean_cnt = sum(counts) / len(counts)
        var_cnt = sum((c - mean_cnt) ** 2 for c in counts) / len(counts)
        std_cnt = math.sqrt(var_cnt)
        min_cnt = min(counts)
        max_cnt = max(counts)
    else:
        mean_cnt = std_cnt = 0.0
        min_cnt = max_cnt = 0

    aggregate = {
        "total_clients": len(raw_client_rows),
        "total_samples": total_samples_all,
        "total_normal": total_normal_all,
        "total_attack": total_attack_all,
        "global_normal_ratio": (
            round(total_normal_all / total_samples_all, 6) if total_samples_all > 0 else 0.0
        ),
        "global_attack_ratio": (
            round(total_attack_all / total_samples_all, 6) if total_samples_all > 0 else 0.0
        ),
        "global_attack_type_distribution": dict(sorted(global_attack_types.items())),
        "total_unknown_labels": total_unknown_all,
        "total_missing_labels": total_missing_all,
        "min_client_samples": min_cnt,
        "max_client_samples": max_cnt,
        "mean_client_samples": round(mean_cnt, 4),
        "std_client_samples": round(std_cnt, 4),
    }

    return {
        "task_id": "SGOD-P2-W04-B2",
        "data_source_type": cfg.data_source_type,
        "partition_strategy": bundle.partition_strategy,
        "dataset_version": bundle.dataset_version,
        "schema_version": bundle.schema_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Descriptive statistics only. No official class-imbalance threshold "
            "or IID/Non-IID verdict is declared without B1/mentor confirmation."
        ),
        "aggregate": aggregate,
        "clients": raw_client_rows,
    }


def _render_sample_count_svg(dist_report: Dict[str, Any]) -> str:
    data_tag = dist_report["data_source_type"]
    clients = dist_report["clients"]
    width, height = 760, 420
    margin_l, margin_r, margin_t, margin_b = 70, 30, 70, 80
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    max_val = max((c["total_samples"] for c in clients), default=1)
    max_val = max(max_val, 1)

    bars: List[str] = []
    n = max(len(clients), 1)
    slot_w = plot_w / n
    bar_w = min(slot_w * 0.6, 80.0)

    for i, c in enumerate(clients):
        val = c["total_samples"]
        bar_h = (val / max_val) * plot_h
        x = margin_l + i * slot_w + (slot_w - bar_w) / 2
        y = margin_t + plot_h - bar_h
        cid = html.escape(c["client_id"])
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'fill="#2563eb" rx="3" />'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#1e293b">{val}</text>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{margin_t + plot_h + 20}" '
            f'text-anchor="middle" font-size="11" fill="#334155">{cid}</text>'
        )

    title = f"[{data_tag}] Sample Count per FL Client (Unit: rows)"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif">\n'
        f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#0f172a">{html.escape(title)}</text>\n'
        f'  <text x="{width / 2:.1f}" y="48" text-anchor="middle" font-size="12" '
        f'fill="#475569">Strategy: {html.escape(dist_report["partition_strategy"])} | '
        f'Total: {dist_report["aggregate"]["total_samples"]} rows</text>\n'
        f'  <line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>\n'
        f'  <line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>\n'
        f'  <text x="18" y="{margin_t + plot_h / 2:.1f}" transform="rotate(-90 18 {margin_t + plot_h / 2:.1f})" '
        f'text-anchor="middle" font-size="12" fill="#334155">Samples (rows)</text>\n'
        f'  <rect x="{width - 170}" y="12" width="14" height="14" fill="#2563eb" rx="2"/>\n'
        f'  <text x="{width - 150}" y="23" font-size="11" fill="#334155">Total Samples</text>\n'
        + "\n".join(f"  {b}" for b in bars)
        + "\n</svg>\n"
    )


def _render_class_distribution_svg(dist_report: Dict[str, Any]) -> str:
    data_tag = dist_report["data_source_type"]
    clients = dist_report["clients"]
    width, height = 760, 420
    margin_l, margin_r, margin_t, margin_b = 70, 30, 75, 80
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    max_val = max((c["total_samples"] for c in clients), default=1)
    max_val = max(max_val, 1)

    bars: List[str] = []
    n = max(len(clients), 1)
    slot_w = plot_w / n
    bar_w = min(slot_w * 0.6, 80.0)

    for i, c in enumerate(clients):
        norm = c["normal_count"]
        att = c["attack_count"]
        norm_h = (norm / max_val) * plot_h
        att_h = (att / max_val) * plot_h
        x = margin_l + i * slot_w + (slot_w - bar_w) / 2
        y_norm = margin_t + plot_h - norm_h
        y_att = y_norm - att_h
        cid = html.escape(c["client_id"])

        bars.append(
            f'<rect x="{x:.1f}" y="{y_norm:.1f}" width="{bar_w:.1f}" height="{norm_h:.1f}" '
            f'fill="#16a34a" />'
        )
        bars.append(
            f'<rect x="{x:.1f}" y="{y_att:.1f}" width="{bar_w:.1f}" height="{att_h:.1f}" '
            f'fill="#dc2626" />'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y_att - 6:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#1e293b">N:{norm} / A:{att}</text>'
        )
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{margin_t + plot_h + 20}" '
            f'text-anchor="middle" font-size="11" fill="#334155">{cid}</text>'
        )

    title = f"[{data_tag}] Class Distribution per FL Client (Unit: rows)"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Arial,sans-serif">\n'
        f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#0f172a">{html.escape(title)}</text>\n'
        f'  <text x="{width / 2:.1f}" y="48" text-anchor="middle" font-size="12" '
        f'fill="#475569">Normal (label=0) vs Attack (label=1)</text>\n'
        f'  <rect x="{width - 210}" y="12" width="12" height="12" fill="#16a34a"/>\n'
        f'  <text x="{width - 192}" y="22" font-size="11" fill="#334155">Normal (0)</text>\n'
        f'  <rect x="{width - 115}" y="12" width="12" height="12" fill="#dc2626"/>\n'
        f'  <text x="{width - 97}" y="22" font-size="11" fill="#334155">Attack (1)</text>\n'
        f'  <line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>\n'
        f'  <line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#64748b" stroke-width="1.5"/>\n'
        f'  <text x="18" y="{margin_t + plot_h / 2:.1f}" transform="rotate(-90 18 {margin_t + plot_h / 2:.1f})" '
        f'text-anchor="middle" font-size="12" fill="#334155">Samples (rows)</text>\n'
        + "\n".join(f"  {b}" for b in bars)
        + "\n</svg>\n"
    )


def export_distribution_artifacts(
    dist_report: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, str]:
    """Export JSON, CSV, Markdown summary, and SVG charts to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "client_distribution.json"
    csv_path = output_dir / "client_distribution.csv"
    md_path = output_dir / "client_distribution_summary.md"
    class_svg_path = output_dir / "class_distribution.svg"
    count_svg_path = output_dir / "sample_count_per_client.svg"

    json_path.write_text(
        json.dumps(dist_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_fields: Sequence[str] = (
        "client_id",
        "total_samples",
        "normal_count",
        "attack_count",
        "normal_ratio",
        "attack_ratio",
        "contribution_ratio",
        "unknown_label_count",
        "missing_label_count",
        "missing_classes",
        "class_imbalance_ratio",
        "binary_entropy_bits",
        "attack_type_distribution",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in dist_report["clients"]:
            out_row = dict(row)
            out_row["missing_classes"] = json.dumps(row["missing_classes"])
            out_row["attack_type_distribution"] = json.dumps(
                row["attack_type_distribution"], sort_keys=True
            )
            writer.writerow(out_row)

    agg = dist_report["aggregate"]
    md_lines = [
        f"# Client Distribution Summary [{dist_report['data_source_type']}]",
        "",
        f"- **Strategy:** `{dist_report['partition_strategy']}`",
        f"- **Dataset Version:** `{dist_report['dataset_version']}` | **Schema:** `{dist_report['schema_version']}`",
        f"- **Total Clients:** {agg['total_clients']} | **Total Samples:** {agg['total_samples']}",
        f"- **Global Normal / Attack:** {agg['total_normal']} ({agg['global_normal_ratio']:.4f}) / {agg['total_attack']} ({agg['global_attack_ratio']:.4f})",
        "",
        "> Note: Descriptive statistics only; no official imbalance threshold or IID/Non-IID verdict is assumed.",
        "",
        "| Client ID | Samples | Normal | Attack | Normal Ratio | Attack Ratio | Contribution | Imbalance Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dist_report["clients"]:
        md_lines.append(
            f"| `{row['client_id']}` | {row['total_samples']} | {row['normal_count']} | "
            f"{row['attack_count']} | {row['normal_ratio']:.4f} | {row['attack_ratio']:.4f} | "
            f"{row['contribution_ratio']:.4f} | {row['class_imbalance_ratio']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    class_svg_path.write_text(
        _render_class_distribution_svg(dist_report), encoding="utf-8"
    )
    count_svg_path.write_text(
        _render_sample_count_svg(dist_report), encoding="utf-8"
    )

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "class_distribution_svg": str(class_svg_path),
        "sample_count_svg": str(count_svg_path),
    }
