"""W06: kiểm tra thư mục export có thỏa hợp đồng load_partition() của B3 (src/w05_b3/real_data_client.py),
KHÔNG cần torch. Dùng cho client_*/train và global/{val,test}.
  python scripts/w06_check_loader_contract.py DIR [DIR ...]"""
import csv, json, sys
from pathlib import Path
import numpy as np
CLASS_ORDER = ("normal", "dos", "fuzzy", "gear", "rpm")
FEATURE_ORDER = ("can_id_int", "dlc", *[f"data_{i}" for i in range(8)], *[f"payload_mask_{i}" for i in range(8)])
bad = 0
for d in map(Path, sys.argv[1:]):
    try:
        r = json.loads((d / "report.json").read_text()); rows = int(r["rows"])
        assert r.get("profile") == "hcrl_frame_18" and r.get("n_features") == 18, "profile"
        assert tuple(r["feature_order"]) == FEATURE_ORDER, "feature_order"
        assert r["label_mapping"]["mapping"] == {n: i for i, n in enumerate(CLASS_ORDER)}, "label_mapping"
        x = np.load(d / "X.npy", mmap_mode="r"); y = np.load(d / "y.npy", mmap_mode="r")
        assert x.dtype == np.float32 and x.shape == (rows, 18), f"X {x.dtype} {x.shape}"
        assert y.dtype == np.int64 and y.shape == (rows,), f"y {y.dtype} {y.shape}"
        assert np.isin(y[::97], np.arange(5)).all() and np.isfinite(x[::97]).all(), "values (sampled)"
        with (d / "metadata.csv").open(encoding="utf-8") as f:
            rd = csv.DictReader(f); assert {"timestamp", "source_file", "source_line", "mapped_label"} <= set(rd.fieldnames), "metadata cols"
            n = 0
            for i, row in enumerate(rd):
                n += 1
                if i < 3: float(row["timestamp"])
        assert n == rows, f"metadata rows {n} != {rows}"
        print("OK  ", d)
    except Exception as e:
        bad += 1; print("FAIL", d, "->", e)
sys.exit(3 if bad else 0)
