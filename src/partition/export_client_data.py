"""W05-B1: write each client's train data in the W3-C1 layout read by CANFrameDataset.

OUT/<scenario>/client_<i>/train/{X.npy,y.npy,metadata.csv,report.json}
Needs the feature cache (client_train_stats extract) and the C1 cleaner output.
  python -m src.partition.export_client_data CLEAN OUT SCENARIO
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from src.c1_cleaner import SOURCES
from src.partition.client_io import decode_keys, load_client_keys, load_partition_map
from src.partition.client_train_stats import CLASSES, FEATURES, locate

clean, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
scen = Path("data/partitions/v1") / name
keys = [load_client_keys(scen, k) for k in range(load_partition_map(scen)["num_clients"])]
folders = [out / name / f"client_{k}" / "train" for k in range(len(keys))]
xs, ys, counts, pos_at = [], [], [], [0] * len(keys)
for f, key in zip(folders, keys):
    f.mkdir(parents=True)
    xs.append(np.lib.format.open_memmap(f / "X.npy", "w+", np.float32, (len(key), 18)))
    ys.append(np.lib.format.open_memmap(f / "y.npy", "w+", np.int64, (len(key),)))
    counts.append(np.zeros(5, np.int64))
reader = pd.read_csv(clean / "frames.csv", usecols=["timestamp", "source_line"],
                     dtype={"timestamp": str}, iterator=True)
for sid, source in enumerate(SOURCES):
    z = np.load(Path("data/partitions/_cache/features") / f"{source}.npz")
    lines, cls, x = z["line"], z["cls"], z["x"]
    rows = reader.get_chunk(len(lines))
    assert np.array_equal(rows.source_line.to_numpy(), lines), "frames.csv differs from cache"
    ts = rows.timestamp.to_numpy()
    for k, key in enumerate(keys):
        src, b1 = decode_keys(key)
        p = locate(lines, b1[src == sid])
        a, b = pos_at[k], pos_at[k] + len(p)
        xs[k][a:b], ys[k][a:b] = x[p], cls[p]
        counts[k] += np.bincount(cls[p], minlength=5)
        pd.DataFrame({
            "timestamp": ts[p], "source_file": source, "source_line": lines[p],
            "attack_type": np.array(CLASSES)[cls[p]],
            "label_provenance": "inferred_from_source" if source.endswith(".txt") else "observed_flag",
            "mapped_label": cls[p],
        }).to_csv(folders[k] / "metadata.csv", index=False, mode="a", header=sid == 0)
        pos_at[k] = b
    print("done", source, flush=True)
for k, f in enumerate(folders):
    xs[k].flush(); ys[k].flush()
    n = len(keys[k])
    assert pos_at[k] == n
    (f / "report.json").write_text(json.dumps({
        "schema_version": "1.0.0", "profile": "hcrl_frame_18", "rows": n,
        "feature_order": FEATURES, "n_features": 18, "label_mode": "multiclass",
        "label_mapping": {"mode": "multiclass", "source_column": "attack_type",
                          "mapping": {c: i for i, c in enumerate(CLASSES)}},
        "label_counts": {c: int(counts[k][i]) for i, c in enumerate(CLASSES)},
        "X_dtype": "float32", "X_shape": [n, 18], "y_dtype": "int64", "y_shape": [n],
    }, indent=2) + "\n")
    print(f"client_{k}", n, counts[k].tolist())
