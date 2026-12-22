"""W06: kiểm chứng dữ liệu client đã export (B2/B3 tự chạy, không cần hỏi B1).
Đọc OUT/<scenario>/client_i/train/{X,y}.npy, tính SHA256 + phân bố lớp từng node, so với
results/client_stats/v1/client_summary.csv (và manifest đã commit nếu có).
  python scripts/w06_verify_export.py EXPORT_ROOT SCENARIO [--manifest results/w06_b1/export_manifest.json] [--write OUT.json]
Mã thoát 0 = khớp hoàn toàn; 3 = có sai lệch."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("scenario")
ap.add_argument("--summary", type=Path, default=Path("results/client_stats/v1/client_summary.csv"))
ap.add_argument("--manifest", type=Path); ap.add_argument("--write", type=Path)
a = ap.parse_args()

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

exp = pd.read_csv(a.summary); exp = exp[exp.scenario == a.scenario].reset_index(drop=True)
out = {"scenario": a.scenario, "clients": []}; ok = True
for k in range(len(exp)):
    d = a.root / a.scenario / f"client_{k}" / "train"
    y = np.load(d / "y.npy", mmap_mode="r"); X = np.load(d / "X.npy", mmap_mode="r")
    cnt = np.bincount(np.asarray(y), minlength=5).tolist()
    want = [int(exp.loc[k, c]) for c in CLS]
    row = {"client": k, "n": int(len(y)), "x_shape": list(X.shape), "class_counts": dict(zip(CLS, cnt)),
           "matches_client_summary": cnt == want and len(y) == int(exp.loc[k, "n_k"]) and X.shape == (len(y), 18),
           "sha256_X": sha(d / "X.npy"), "sha256_y": sha(d / "y.npy"), "sha256_metadata": sha(d / "metadata.csv")}
    ok &= row["matches_client_summary"]; out["clients"].append(row)
if a.manifest and a.manifest.exists():
    data = json.loads(a.manifest.read_text()); ref = data.get(a.scenario) or (data if data.get("scenario") == a.scenario else None)
    if ref is None: print("manifest không có kịch bản này"); ok = False
    else:
        same = all(r[h] == q[h] for r, q in zip(out["clients"], ref["clients"]) for h in ("sha256_X", "sha256_y", "sha256_metadata"))
        out["matches_committed_manifest"] = same; ok &= same
out["all_ok"] = bool(ok)
if a.write: a.write.parent.mkdir(parents=True, exist_ok=True); a.write.write_text(json.dumps(out, indent=1) + "\n")
for r in out["clients"]: print(f"client_{r['client']}: n={r['n']:>8} {r['class_counts']} match={r['matches_client_summary']}")
print("ALL OK" if ok else "MISMATCH"); sys.exit(0 if ok else 3)
