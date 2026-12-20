"""W06-B1: bảng so sánh kịch bản Non-IID + biểu đồ từ results/client_stats/v1/client_summary.csv.
Chạy: python scripts/w06_b1_make_report.py   (không cần raw data)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path("results/client_stats/v1/client_summary.csv")
OUT = Path("results/w06_b1"); OUT.mkdir(parents=True, exist_ok=True)
CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
df = pd.read_csv(SRC)
order = ["iid_K5_seed42", "time_K5_seed42",
         "label_K5_a1.0_nsiid_seed42", "label_K5_a0.5_nsiid_seed42", "label_K5_a0.1_nsiid_seed42",
         "label_K5_a1.0_seed42", "label_K5_a0.5_seed42", "label_K5_a0.1_seed42"]
role = {"iid_K5_seed42": "reference (IID)", "time_K5_seed42": "drift theo thời gian",
        "label_K5_a1.0_nsiid_seed42": "Non-IID nhẹ", "label_K5_a0.5_nsiid_seed42": "PRIMARY đề xuất (α=0.5, DEC-004)",
        "label_K5_a0.1_nsiid_seed42": "Non-IID mạnh (stress)",
        "label_K5_a1.0_seed42": "Dirichlet thuần (lệch cỡ)", "label_K5_a0.5_seed42": "Dirichlet thuần (lệch cỡ)",
        "label_K5_a0.1_seed42": "stress cực đoan (gần suy biến)"}
rows = []
for s in order:
    d = df[df.scenario == s]
    P = d[CLS].to_numpy(float); P = P / P.sum(1, keepdims=True)
    g = d[CLS].sum().to_numpy(float); g /= g.sum()
    tv = 0.5 * np.abs(P - g).sum(1)
    rows.append(dict(scenario=s, role=role[s], K=len(d), n_min=int(d.n_k.min()), n_max=int(d.n_k.max()),
                     size_ratio_max_min=round(d.n_k.max() / d.n_k.min(), 2),
                     attack_ratio_min=round(d.attack_ratio.min(), 4), attack_ratio_max=round(d.attack_ratio.max(), 4),
                     mean_TV=round(tv.mean(), 4), max_TV=round(tv.max(), 4),
                     clients_missing_a_class=int((d[CLS[1:]] == 0).any(axis=1).sum())))
cmp = pd.DataFrame(rows); cmp.to_csv(OUT / "scenario_comparison.csv", index=False)

# Fig 1: phân bố lớp theo client (tỉ lệ) cho 8 kịch bản
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
cols = ["#9aa0a6", "#d93025", "#f9ab00", "#188038", "#1a73e8"]
for ax, s in zip(axes.ravel(), order):
    d = df[df.scenario == s]
    P = d[CLS].to_numpy(float); P = P / P.sum(1, keepdims=True)
    bot = np.zeros(len(d))
    for j, c in enumerate(CLS):
        ax.bar(range(len(d)), P[:, j], bottom=bot, color=cols[j], label=c); bot += P[:, j]
    ax.set_title(s.replace("_K5", "").replace("_seed42", ""), fontsize=9)
    ax.set_xticks(range(len(d))); ax.set_xticklabels([f"c{i+1}" for i in range(len(d))])
axes[0, 0].set_ylabel("tỉ lệ lớp"); axes[1, 0].set_ylabel("tỉ lệ lớp")
axes[0, 0].legend(fontsize=7, loc="lower left")
fig.suptitle("W06-B1: phân bố lớp theo client (train only, K=5, seed 42)"); fig.tight_layout()
fig.savefig(OUT / "class_mix_by_client.png", dpi=130); plt.close(fig)

# Fig 2: kích thước client (n_k)
fig, ax = plt.subplots(figsize=(11, 4.5)); w = 0.8 / 5
for i in range(5):
    ax.bar(np.arange(len(order)) + i * w, [df[(df.scenario == s)].n_k.iloc[i] / 1e6 for s in order], w, label=f"client {i+1}")
ax.set_xticks(np.arange(len(order)) + 2 * w)
ax.set_xticklabels([s.replace("_K5", "").replace("_seed42", "").replace("label_", "") for s in order], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("n_k (triệu dòng)"); ax.set_title("Kích thước client theo kịch bản (FedAvg trọng số theo n_k)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "client_sizes.png", dpi=130); plt.close(fig)
print(cmp.to_string(index=False))
