"""W07-B1: dựng partition_manifest.json (release candidate) + bảng số liệu node + biểu đồ cho demo.
Chỉ đọc file đã kiểm chứng (không cần raw). Chạy từ gốc repo:
    python scripts/w07_b1_build_manifest.py [--scenarios ...] [--out results/w07_b1] [--source-commit <git sha>]
Thay đổi so với bản draft: client_id giữ đúng tên runner W06 (label-0X) nhưng thêm scenario_client_id duy nhất
và client_index_file (node N <-> client_(N-1).npy); thêm role/trạng thái từng kịch bản; thêm checksum kết quả FL SCALED;
biểu đồ không đè chú thích và giữ tên kịch bản đầy đủ."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
ROLE = {"iid_K5_seed42": "LOCKED: CFG-A IID",
        "label_K5_a0.5_nsiid_seed42": "PROPOSED_PRIMARY: Non-IID alpha=0.5, normal chia đều (nsiid)",
        "label_K5_a0.5_seed42": "VARIANT: Dirichlet thuần alpha=0.5 (lệch cỡ client)"}
ap = argparse.ArgumentParser()
ap.add_argument("--scenarios", nargs="+", default=list(ROLE))
ap.add_argument("--out", type=Path, default=Path("results/w07_b1"))
ap.add_argument("--source-commit", default=None, help="git sha của repo dùng để sinh (điền khi commit)")
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

summ = pd.read_csv("results/client_stats/v1/client_summary.csv")
checks = json.load(open("results/client_stats/v1/checks.json"))
exp_man = json.load(open("results/w06_b1/manifests/all_manifests.json"))
glob_eval = json.load(open("results/w06_b1/manifests/global_eval.json"))
CFG = "configs/w06/experiment_config_w06.json"
man = {"manifest_version": "w07-1.0.0-rc1",
       "status": "RELEASE_CANDIDATE_PENDING_A3 — chưa FROZEN: chờ A3 xác nhận (1) nsiid hay Dirichlet thuần, (2) scaler; chốt K và full/thu nhỏ trước 25/12",
       "open_decisions": {"K": "đề xuất 5 (LOCKED DEC-004)", "primary_scenario": "đề xuất label_K5_a0.5_nsiid_seed42, chạy kèm IID",
                          "data_scale": "đề xuất demo trên bản thu nhỏ 2%/10% (SCALED); full ~7 giờ/run/1 CPU",
                          "A3_scaler": "fixed_protocol_scaling (A3) khác train_only_standard_scaler (checkpoint A2)"},
       "source_commit": a.source_commit,
       "K": 5, "seed": 42, "line_offset_c1_minus_b1": checks.get("line_offset"),
       "node_numbering": "node N (1-based) = client_(N-1).npy = clients[N-1] trong partition_map.json",
       "split": {"method": "purged_temporal", "train_val_test": [0.7, 0.15, 0.15], "gap": 0.01, "shared_tail": "exclude"},
       "global_eval": {k: {"rows": v["rows"], "label_counts": v["label_counts"], "sha256_X": v["sha256_X"], "sha256_y": v["sha256_y"]} for k, v in glob_eval.items()},
       "config": {"path": CFG, "sha256": sha(CFG)},
       "c1_frames_csv_sha256": Path("results/w06_b1/manifests/c1_frames_csv.sha256").read_text().split()[0],
       "prelim_fl_scaled": {"label": "SCALED (2% train / 10% val) — KHÔNG phải kết quả chính thức", "doc": "docs/w06/PRELIM_RESULTS_SCALED.md",
                            "fl_comparison_csv_sha256": sha("results/w06_prelim_scaled/fl_comparison_scaled.csv")},
       "scenarios": {}}
rows = []
for s in a.scenarios:
    d = summ[summ.scenario == s].reset_index(drop=True); pm = Path("results/partition/v1") / s
    tot = int(d.n_k.sum()); ck = checks["scenarios"][s]
    man["scenarios"][s] = {"role": ROLE.get(s, "optional"), "partition_map_sha256": sha(pm / "partition_map.json"),
        "client_index_sha256": dict(l.split()[::-1] for l in (pm / "checksums.sha256").read_text().splitlines()),
        "total_train_rows": tot, "verification": ck,
        "all_verification_passed": bool(all(v is True or v == 0 for v in ck.values())),
        "export_checksums": {f"client_{c['client']}": {k: c[k] for k in ("sha256_X", "sha256_y", "sha256_metadata")} for c in exp_man[s]["clients"]} if s in exp_man else "not_exported_in_w06",
        "nodes": []}
    for i, r in d.iterrows():
        cnt = {c: int(r[c]) for c in CLS}; n = int(r.n_k)
        node = {"node": i + 1, "client_id": r.client_id, "scenario_client_id": f"{s}/{r.client_id}", "client_index_file": f"client_{i}.npy",
                "n_k": n, "fedavg_weight": round(n / tot, 6), "class_counts": cnt,
                "attack_ratio": round(1 - cnt["normal"] / n, 4), "missing_attack_classes": [c for c in CLS[1:] if cnt[c] == 0]}
        man["scenarios"][s]["nodes"].append(node)
        rows.append({"scenario": s, "node": i + 1, "client_id": r.client_id, "n_k": n, "fedavg_weight": node["fedavg_weight"], **cnt,
                     "attack_ratio": node["attack_ratio"], "missing_attack_classes": ",".join(node["missing_attack_classes"]) or "-"})
(a.out / "partition_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
df = pd.DataFrame(rows); df.to_csv(a.out / "demo_node_table.csv", index=False)
with (a.out / "demo_node_table.md").open("w", encoding="utf-8") as f:
    for s in a.scenarios:
        f.write(f"### {s} — {ROLE.get(s, 'optional')}\n\n| Node | client_id | n_k | Trọng số FedAvg | normal | dos | fuzzy | gear | rpm | Tỉ lệ attack | Lớp tấn công thiếu |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        for _, r in df[df.scenario == s].iterrows():
            f.write(f"| {r.node} | {r.client_id} | {r.n_k:,} | {r.fedavg_weight:.3f} | {r.normal:,} | {r.dos:,} | {r.fuzzy:,} | {r.gear:,} | {r.rpm:,} | {r.attack_ratio:.3f} | {r.missing_attack_classes} |\n")
        f.write("\n")
COL = ["#9aa0a6", "#d93025", "#f9ab00", "#188038", "#1a73e8"]
fig, axes = plt.subplots(1, len(a.scenarios), figsize=(4.6 * len(a.scenarios), 4.6), sharey=True); axes = np.atleast_1d(axes)
for ax, s in zip(axes, a.scenarios):
    d = df[df.scenario == s]; bot = np.zeros(len(d)); P = d[CLS].to_numpy(float) / d.n_k.to_numpy(float)[:, None]
    for j, c in enumerate(CLS): ax.bar(d.node, P[:, j], bottom=bot, label=c, color=COL[j]); bot += P[:, j]
    for x, n, w in zip(d.node, d.n_k, d.fedavg_weight): ax.text(x, 1.01, f"{n/1e6:.2f}M\nw={w:.2f}", ha="center", fontsize=7)
    ax.set_title(s, fontsize=8, pad=26); ax.set_xlabel("node"); ax.set_ylim(0, 1.12)
axes[0].set_ylabel("tỉ lệ lớp trong train của node")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, frameon=False)
fig.suptitle("Số liệu node cho demo (train, K=5; số trên cột = n_k và trọng số FedAvg)", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 0.97)); fig.savefig(a.out / "demo_node_chart.png", dpi=130, bbox_inches="tight")
print({s: man["scenarios"][s]["all_verification_passed"] for s in a.scenarios})
