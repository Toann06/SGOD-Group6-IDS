#!/usr/bin/env python3
"""report_partitions.py - aggregate partition_map.json of all scenarios into
reports/partition_stats.csv and reports/partition_label_dist.png.
Usage: python -m src.partition.report_partitions --partitions data/partitions/v1 --out reports"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]
COLORS = ["#9aa5b1", "#d1495b", "#edae49", "#00798c", "#30638e"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--partitions", type=Path, default=Path("data/partitions/v1"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    a = ap.parse_args(argv)
    maps = [json.loads(p.read_text()) for p in sorted(a.partitions.glob("*/partition_map.json"))]
    if not maps:
        raise SystemExit(f"no partition_map.json under {a.partitions}")
    order = {"iid": 0, "label": 1, "time": 2}
    maps.sort(key=lambda m: (order[m["mode"]], m.get("normal_split") or "", -(m.get("alpha") or 0)))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "partition_stats.csv", "w") as fh:
        fh.write("scenario,mode,alpha,normal_split,client_id,rows,attack_rows,attack_ratio,tv_to_global,"
                 + ",".join(CLASSES) + "\n")
        for m in maps:
            for c in m["clients"]:
                fh.write(f"{m['scenario']},{m['mode']},{m['alpha']},{m.get('normal_split')},{c['client_id']},"
                         f"{c['rows']},{c['attack_rows']},{c['attack_ratio']},{c['tv_distance_to_global']},"
                         + ",".join(str(c['rows_by_class'][x]) for x in CLASSES) + "\n")
    n = len(maps); cols = 4; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.9 * rows), squeeze=False)
    for ax, m in zip(axes.flat, maps):
        k = m["num_clients"]
        bottom = [0.0] * k
        for ci, cn in enumerate(CLASSES):
            vals = [c["rows_by_class"][cn] / c["rows"] * 100 for c in m["clients"]]
            ax.bar(range(k), vals, bottom=bottom, color=COLORS[ci], label=cn, width=0.75)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(range(k)); ax.set_xticklabels([str(i + 1) for i in range(k)])
        ax.set_ylim(0, 100); ax.set_xlabel("client")
        ax.set_ylabel("% of client rows")
        for i, c in enumerate(m["clients"]):
            ax.text(i, 101, f"{c['rows']/1e6:.2f}M", ha="center", va="bottom", fontsize=7)
        a_s = f" a={m['alpha']}" if m["alpha"] else ""
        ns = " (normal IID)" if m.get("normal_split") == "iid" else ""
        ax.set_title(f"{m['mode']}{a_s}{ns}\nmean TV={m['mean_tv_distance_to_global']:.3f}", fontsize=9, pad=14)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("W04-B1: class mix per client (train split only, K=5, seed 42). Labels on top = client rows",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(a.out / "partition_label_dist.png", dpi=130)
    print("wrote", a.out / "partition_stats.csv", a.out / "partition_label_dist.png")


if __name__ == "__main__":
    main()
