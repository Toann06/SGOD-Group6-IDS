"""W05-B1: compare W3-C1 split assignment with the W04-B1 index, row by row.

Needs the C1 cleaner output: python -m src.c1_cleaner --input-dir RAW --output-dir CLEAN
Then: python -m src.partition.verify_c1_split CLEAN [index.npz]
"""
import json, sys
from pathlib import Path
import numpy as np
from src.w3_c1 import plan_splits

clean = Path(sys.argv[1])
idx = np.load(sys.argv[2] if len(sys.argv) > 2 else "data/partitions/_cache/index.npz")
files = json.loads((clean / "summary.json").read_text())["files"]
plans, _, _ = plan_splits(clean / "frames.csv", files)
result = {}
for sid, (info, plan) in enumerate(zip(files, plans)):
    mine = idx["split"][idx["src"] == sid]
    codes = plan.split
    diff = int((codes != mine).sum()) if len(codes) == len(mine) else -1
    result[info["source_file"]] = {"rows": len(codes), "train": int((codes == 0).sum()), "different_rows": diff}
total = sum(r["train"] for r in result.values())
ok = all(r["different_rows"] == 0 for r in result.values())
print(json.dumps({"sources": result, "c1_train_rows": total, "all_equal": ok}, indent=2))
sys.exit(0 if ok else 3)
