"""W06 (B2/B3): tổng hợp log FL (RunLogger) thành bảng so sánh + biểu đồ sơ bộ, gộp nhiều seed theo kịch bản.
  python scripts/w06_summarize_fl.py RUN_DIR [RUN_DIR ...] --out results/w06_summary
Mỗi RUN_DIR do scripts/w06_run_fl_rounds.py ghi (round_metrics.csv, client_round_metrics.csv, run_config.json, best_round.json).
Nhãn đầu ra: MOCK (mock=1) | SCALED (dữ liệu thu nhỏ) | SMOKE (giới hạn batch/eval); có nhãn = KHÔNG phải kết quả chính thức.
Số "best" = metrics của global model ở round tốt nhất theo macro-F1 val (hòa: val_loss) — đúng giao thức chọn checkpoint của A3."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+", type=Path); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

rounds, clients, rows, tags = [], [], [], set()
for d in a.runs:
    r = pd.read_csv(d / "round_metrics.csv"); c = pd.read_csv(d / "client_round_metrics.csv")
    cfg = json.loads((d / "run_config.json").read_text()) if (d / "run_config.json").exists() else {}
    args = cfg.get("args", {}); seed = args.get("seed", ""); scen = r.scenario.iloc[0]
    mock, smoke, scaled = bool(r["mock"].max()), bool(cfg.get("smoke", False)), bool(args.get("scaled_subsample", False))
    if mock: tags.add("MOCK")
    elif scaled: tags.add("SCALED")
    elif smoke: tags.add("SMOKE")
    r["seed"] = c["seed_run"] = seed; r["scenario"] = scen; c["scenario"] = scen; c["run_seed"] = seed
    rounds.append(r); clients.append(c)
    fl = r[r["round"] > 0]; ok = fl[fl.status == "completed"]
    best = ok.sort_values(["val_macro_f1", "val_loss"], ascending=[False, True]).iloc[0]; r0 = r[r["round"] == 0].iloc[0]; last = fl.iloc[-1]
    lc = c[c["round"] == c["round"].max()]
    rows.append({"scenario": scen, "seed": seed, "rounds_done": int(last["round"]), "failed_rounds": int((fl.status != "completed").sum()),
                 "best_round": int(best["round"]), "macro_f1_round0": round(r0.val_macro_f1, 4), "macro_f1_best": round(best.val_macro_f1, 4),
                 "delta_best_vs_round0": round(best.val_macro_f1 - r0.val_macro_f1, 4), "accuracy_best": round(best.val_accuracy, 4),
                 "attack_recall_best": round(best.val_attack_recall, 4), "fpr_best": round(best.val_false_positive_rate, 4),
                 **{f"f1_{k}_best": round(best[f"val_f1_{k}"], 4) for k in CLS}, "min_class_f1_best": round(min(best[f"val_f1_{k}"] for k in CLS), 4),
                 "client_train_loss_spread_last": round(float(lc.train_loss.max() - lc.train_loss.min()), 4),
                 "client_weight_max": round(float(lc.weight_fraction.max()), 4), "rejected_client_updates": int((c.accepted == 0).sum()),
                 "mean_round_seconds": round(float(fl.round_seconds.mean()), 2)})
tag = "_".join(sorted(tags)).lower(); suffix = f"_{tag}" if tag else ""
banner = (" [" + "/".join(sorted(tags)) + " — KHÔNG phải kết quả chính thức]") if tags else ""
runs_df = pd.DataFrame(rows).sort_values(["scenario", "seed"]); runs_df.to_csv(a.out / f"fl_runs{suffix}.csv", index=False)
num = [c for c in runs_df.columns if c not in ("scenario", "seed")]
g = runs_df.groupby("scenario")[num]; agg = g.mean().round(4).add_suffix("_mean").join(g.std(ddof=0).round(4).add_suffix("_std")).join(runs_df.groupby("scenario").size().rename("n_seeds"))
agg.reset_index().to_csv(a.out / f"fl_comparison{suffix}.csv", index=False)
pd.concat(clients).to_csv(a.out / f"client_round_all{suffix}.csv", index=False)

scens = list(agg.index); colors = plt.cm.tab10(np.arange(len(scens)))
fig, ax = plt.subplots(figsize=(8, 4.5))
for col, s in zip(colors, scens):
    P = pd.concat([r.set_index("round").val_macro_f1.rename(i) for i, r in enumerate(x for x in rounds if x.scenario.iloc[0] == s)], axis=1).ffill()
    ax.plot(P.index, P.mean(axis=1), color=col, label=f"{s} (n={P.shape[1]})"); ax.fill_between(P.index, P.min(axis=1), P.max(axis=1), color=col, alpha=.15)
ax.set_xlabel("round (0 = checkpoint khởi tạo; sau early stopping giữ nguyên giá trị cuối)"); ax.set_ylabel("macro-F1 (global val)"); ax.set_ylim(top=None); ax.grid(alpha=.3); ax.legend(fontsize=7)
ax.set_title("Hội tụ theo round (mean, dải min–max theo seed)" + banner, fontsize=9); fig.tight_layout(); fig.savefig(a.out / f"curve_macro_f1{suffix}.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4)); w = 0.8 / len(scens)
for i, s in enumerate(scens):
    d = runs_df[runs_df.scenario == s]; ax.bar(np.arange(5) + i * w, [d[f"f1_{k}_best"].mean() for k in CLS], w, yerr=[d[f"f1_{k}_best"].std(ddof=0) for k in CLS], capsize=2, label=s)
ax.set_xticks(np.arange(5) + 0.4 - w / 2); ax.set_xticklabels(CLS); ax.set_ylim(0.9, 1.0); ax.set_ylabel("F1 (global val, round tốt nhất)"); ax.legend(fontsize=6)
ax.set_title("F1 theo lớp (mean±std theo seed)" + banner, fontsize=9); fig.tight_layout(); fig.savefig(a.out / f"f1_per_class{suffix}.png", dpi=130); plt.close(fig)

first = [x for x in clients if x.scenario.iloc[0] in scens]; per = {}
for c in first: per.setdefault(c.scenario.iloc[0], c)   # 1 run đại diện mỗi kịch bản
fig, axes = plt.subplots(1, len(per), figsize=(3.6 * len(per), 3.4), sharey=True); axes = np.atleast_1d(axes)
for ax, (s, c) in zip(axes, per.items()):
    for cid, gr in c.groupby("client_id"): ax.plot(gr["round"], gr.train_loss, label=cid)
    ax.set_title(s.replace("_K5", "").replace("_seed42", ""), fontsize=8); ax.set_xlabel("round"); ax.grid(alpha=.3); ax.set_yscale("log")
axes[0].set_ylabel("train loss cục bộ (log)"); axes[0].legend(fontsize=6); fig.suptitle("Loss cục bộ theo client/round (1 run đại diện)" + banner, fontsize=9)
fig.tight_layout(); fig.savefig(a.out / f"client_train_loss{suffix}.png", dpi=130); plt.close(fig)
pd.set_option("display.width", 250); print(agg[[c for c in agg.columns if c.startswith(("macro_f1_best", "best_round", "rounds_done", "attack_recall_best", "fpr_best", "min_class")) or c == "n_seeds"]].to_string())
print("nhãn:", sorted(tags) or "chính thức")
