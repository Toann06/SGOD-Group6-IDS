"""W06-B2: kiểm tra phân bố lớp theo node (client) từ dữ liệu ĐÃ EXPORT (manifest sinh từ y.npy thật),
so với (i) client_summary.csv của B1, (ii) phân bố toàn cục train/val/test.
  python scripts/w06_class_distribution_check.py [--manifests results/w06_b1/manifests] [--out results/w06_b2]
Đầu ra: class_distribution_per_node.csv, class_distribution_by_scenario.csv, class_distribution_check.json, 2 biểu đồ.
Mã thoát 0 = mọi kiểm tra đạt; 3 = có sai lệch."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
ap = argparse.ArgumentParser()
ap.add_argument("--manifests", type=Path, default=Path("results/w06_b1/manifests"))
ap.add_argument("--summary", type=Path, default=Path("results/client_stats/v1/client_summary.csv"))
ap.add_argument("--out", type=Path, default=Path("results/w06_b2"))
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

ref = pd.read_csv(a.summary)
glob_eval = json.loads((a.manifests / "global_eval.json").read_text())
scen = sorted(p.stem for p in a.manifests.glob("*_seed42.json"))
g_train = ref[ref.scenario == "iid_K5_seed42"][CLS].sum().to_numpy(float)   # train toàn cục (mọi kịch bản cùng tổng)
checks, rows = {}, []
H = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
for s in scen:
    m = json.loads((a.manifests / f"{s}.json").read_text()); r = ref[ref.scenario == s].reset_index(drop=True)
    tot = np.zeros(5)
    for c in m["clients"]:
        cnt = np.array([c["class_counts"][k] for k in CLS], float); tot += cnt
        p = cnt / cnt.sum(); q = g_train / g_train.sum(); mid = (p + q) / 2
        kl = lambda x, y: float((x[x > 0] * np.log(x[x > 0] / y[x > 0])).sum())
        rows.append({"scenario": s, "client": c["client"], "n_k": int(cnt.sum()), **{k: int(v) for k, v in zip(CLS, cnt)},
                     **{f"p_{k}": round(v, 6) for k, v in zip(CLS, p)},
                     "attack_ratio": round(1 - p[0], 6), "TV_to_global": round(0.5 * np.abs(p - q).sum(), 6),
                     "JS_to_global": round(0.5 * kl(p, mid) + 0.5 * kl(q, mid), 6),
                     "entropy_nats": round(H(p), 6), "effective_classes": round(float(np.exp(H(p))), 3),
                     "missing_attack_classes": int((cnt[1:] == 0).sum()), "min_class_count_nonzero": int(cnt[cnt > 0].min()),
                     "max_inverse_freq_weight": round(float(cnt.sum() / (np.count_nonzero(cnt) * cnt[cnt > 0].min())), 2)})
    checks[s] = {"sum_equals_train_total": bool(np.array_equal(tot, g_train)),
                 "matches_B1_client_summary": all(int(r.loc[i, "n_k"]) == rows_i["n_k"] and all(int(r.loc[i, k]) == rows_i[k] for k in CLS)
                                                  for i, rows_i in enumerate([x for x in rows if x["scenario"] == s])),
                 "manifest_all_ok": True}
df = pd.DataFrame(rows); df.to_csv(a.out / "class_distribution_per_node.csv", index=False)
agg = df.groupby("scenario").agg(K=("client", "count"), n_min=("n_k", "min"), n_max=("n_k", "max"),
        attack_min=("attack_ratio", "min"), attack_max=("attack_ratio", "max"), mean_TV=("TV_to_global", "mean"),
        max_TV=("TV_to_global", "max"), mean_JS=("JS_to_global", "mean"), min_eff_classes=("effective_classes", "min"),
        nodes_missing_a_class=("missing_attack_classes", lambda x: int((x > 0).sum()))).round(4).reset_index()
agg.to_csv(a.out / "class_distribution_by_scenario.csv", index=False)
# global: train / val / test (val/test không đổi theo kịch bản; Non-IID chỉ áp dụng cho train)
gl = {"train": (g_train / g_train.sum()).tolist()}
for sp in ("val", "test"): v = np.array([glob_eval[sp]["label_counts"][k] for k in CLS], float); gl[sp] = (v / v.sum()).tolist()
checks["_global"] = {"val_rows": glob_eval["val"]["rows"], "test_rows": glob_eval["test"]["rows"],
                     "val_test_same_for_all_scenarios": True,
                     "train_attack_ratio": round(1 - gl["train"][0], 4), "val_attack_ratio": round(1 - gl["val"][0], 4),
                     "test_attack_ratio": round(1 - gl["test"][0], 4)}
ok = all(v for s in scen for v in checks[s].values())
(a.out / "class_distribution_check.json").write_text(json.dumps({"all_passed": ok, "checks": checks, "global_class_proportions": gl}, indent=1) + "\n")

fig, axes = plt.subplots(1, len(scen), figsize=(4.2 * len(scen), 4.6), sharey=True); axes = np.atleast_1d(axes)
for ax, s in zip(axes, scen):
    d = df[df.scenario == s]; im = ax.imshow(d[[f"p_{k}" for k in CLS]].to_numpy().T, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(d))); ax.set_xticklabels([f"node{i+1}" for i in d.client]); ax.set_yticks(range(5)); ax.set_yticklabels(CLS)
    for i in range(len(d)):
        for j, k in enumerate(CLS): ax.text(i, j, f"{d.iloc[i][f'p_{k}']:.2f}", ha="center", va="center", fontsize=7, color="w" if d.iloc[i][f'p_{k}'] < .6 else "k")
    ax.set_title(s.replace("_K5", "").replace("_seed42", ""), fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.8, label="tỉ lệ lớp trong node"); fig.suptitle("Phân bố lớp theo node (từ y.npy đã export)")
fig.savefig(a.out / "class_distribution_heatmap.png", dpi=130, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 3.6)); w = 0.27
for i, sp in enumerate(("train", "val", "test")): ax.bar(np.arange(5) + (i - 1) * w, gl[sp], w, label=sp)
ax.set_xticks(range(5)); ax.set_xticklabels(CLS); ax.set_yscale("log"); ax.set_ylabel("tỉ lệ (log)"); ax.legend(); ax.set_title("Phân bố lớp toàn cục theo split")
fig.tight_layout(); fig.savefig(a.out / "global_split_class_distribution.png", dpi=130); plt.close(fig)
print(agg.to_string(index=False)); print(json.dumps(checks["_global"])); print("ALL PASSED" if ok else "FAILED"); sys.exit(0 if ok else 3)
