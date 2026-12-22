"""W06: tạo bản THU NHỎ của dữ liệu export để chạy thử nghiệm sơ bộ trên máy yếu (KHÔNG phải kết quả chính thức).
Với mỗi client (và global val): theo từng lớp, lấy ngẫu nhiên (seed) một tỉ lệ f các KHỐI `block` dòng liên tiếp của lớp đó
(lớp hiếm luôn giữ >= 1 khối), rồi sắp lại theo thứ tự gốc. Giữ xấp xỉ tỉ lệ n_k giữa client, phân bố lớp theo client
và thứ tự thời gian cục bộ; lớp hiếm bị thổi phồng nhẹ (ghi trong report.json).
  python scripts/w06_make_subsample.py EXPORT_ROOT SCENARIO OUT_ROOT [--f 0.02] [--block 200] [--seed 42] [--val-f 0.10]"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", type=Path); ap.add_argument("scenario"); ap.add_argument("out", type=Path)
ap.add_argument("--f", type=float, default=0.02); ap.add_argument("--val-f", type=float, default=0.10)
ap.add_argument("--block", type=int, default=200); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]

def pick(y, f, block, rng):
    keep = np.zeros(len(y), bool)
    for c in np.unique(y):
        pos = np.flatnonzero(y == c); nb = -(-len(pos) // block)
        for b in rng.choice(nb, size=max(1, int(round(nb * f))), replace=False):
            keep[pos[b * block:(b + 1) * block]] = True
    return np.flatnonzero(keep)

def sub(src: Path, dst: Path, f, rng, tag):
    y = np.load(src / "y.npy"); X = np.load(src / "X.npy", mmap_mode="r"); idx = pick(y, f, a.block, rng)
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "X.npy", np.ascontiguousarray(X[idx])); np.save(dst / "y.npy", y[idx])
    meta = pd.read_csv(src / "metadata.csv", dtype={"timestamp": str}); meta.iloc[idx].to_csv(dst / "metadata.csv", index=False)
    rep = json.loads((src / "report.json").read_text()); cnt = np.bincount(y[idx], minlength=5)
    rep.update({"rows": int(len(idx)), "X_shape": [int(len(idx)), 18], "y_shape": [int(len(idx))],
                "label_counts": {c: int(cnt[i]) for i, c in enumerate(CLS)},
                "subsample": {"tag": tag, "fraction": f, "block": a.block, "seed": a.seed, "source_rows": int(len(y)), "official": False}})
    (dst / "report.json").write_text(json.dumps(rep, indent=2) + "\n"); return len(y), len(idx)

rng = np.random.default_rng(a.seed); s = a.root / a.scenario
for k in sorted(p for p in s.glob("client_*")):
    print(k.name, sub(k / "train", a.out / a.scenario / k.name / "train", a.f, rng, "client"))
v = a.out / "global" / "val"
if not v.exists() and (a.root / "global" / "val").exists():
    print("global/val", sub(a.root / "global" / "val", v, a.val_f, np.random.default_rng(a.seed), "val"))
