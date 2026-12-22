"""W06-B1: xuất val/test TOÀN CỤC (dùng để đánh giá global model sau mỗi round) cùng layout với client.

OUT/global/{val,test}/{X.npy,y.npy,metadata.csv,report.json}; thứ tự = thứ tự nguồn rồi source_line tăng dần.
Cần: feature cache (client_train_stats extract), frames.csv của C1, index.npz (split B2, seed 42).
  python -m src.partition.export_global_eval CLEAN OUT
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from src.c1_cleaner import SOURCES
from src.partition.client_train_stats import CLASSES, FEATURES, locate

clean, out = Path(sys.argv[1]), Path(sys.argv[2])
idx = np.load("data/partitions/_cache/index.npz")
i_src, i_line, i_split = idx["src"], idx["line"], idx["split"]
NAMES = {1: "val", 2: "test"}
xs = {s: [] for s in NAMES.values()}; ys = {s: [] for s in NAMES.values()}; meta = {s: [] for s in NAMES.values()}
reader = pd.read_csv(clean / "frames.csv", usecols=["timestamp", "source_line"], dtype={"timestamp": str}, iterator=True)
for sid, source in enumerate(SOURCES):
    z = np.load(Path("data/partitions/_cache/features") / f"{source}.npz")
    lines, cls, x = z["line"], z["cls"], z["x"]
    rows = reader.get_chunk(len(lines)); assert np.array_equal(rows.source_line.to_numpy(), lines)
    ts = rows.timestamp.to_numpy()
    for code, name in NAMES.items():
        m = (i_src == sid) & (i_split == code)
        p = locate(lines, np.sort(i_line[m]))
        xs[name].append(x[p].astype(np.float32)); ys[name].append(cls[p].astype(np.int64))
        meta[name].append(pd.DataFrame({"timestamp": ts[p], "source_file": source, "source_line": lines[p],
                                        "attack_type": np.array(CLASSES)[cls[p]],
                                        "label_provenance": "inferred_from_source" if source.endswith(".txt") else "observed_flag",
                                        "mapped_label": cls[p]}))
    print("done", source, flush=True)
for name in NAMES.values():
    d = out / "global" / name; d.mkdir(parents=True, exist_ok=True)
    X, y = np.concatenate(xs[name]), np.concatenate(ys[name])
    np.save(d / "X.npy", X); np.save(d / "y.npy", y)
    pd.concat(meta[name]).to_csv(d / "metadata.csv", index=False)
    cnt = np.bincount(y, minlength=5)
    (d / "report.json").write_text(json.dumps({
        "schema_version": "1.0.0", "profile": "hcrl_frame_18", "split": name, "rows": int(len(y)),
        "feature_order": FEATURES, "n_features": 18, "label_mode": "multiclass",
        "label_mapping": {"mode": "multiclass", "source_column": "attack_type",
                          "mapping": {c: i for i, c in enumerate(CLASSES)}},
        "label_counts": {c: int(cnt[i]) for i, c in enumerate(CLASSES)},
        "X_dtype": "float32", "X_shape": list(X.shape), "y_dtype": "int64"}, indent=2) + "\n")
    print(name, len(y), cnt.tolist())
