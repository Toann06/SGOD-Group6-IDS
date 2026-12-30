"""Run the existing CAN preprocessing pipeline and validate its DataLoader output."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "tests/fixtures/raw")
    parser.add_argument("--output-dir", type=Path, help="New output directory; default is a unique directory under data/processed/w8_c1_demo")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--strict", action="store_true", help="Fail if any raw line is rejected")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    try:
        import numpy as np
        import torch
        from src.dataloader import create_dataloader
        from src.w3_c1 import SPLITS, run_pipeline
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing dependency {exc.name!r}. Install requirements_w02_b2.txt and torch from requirements.txt.\n")

    output = args.output_dir or ROOT / "data/processed/w8_c1_demo" / f"run-{uuid4().hex}"
    try:
        summary = run_pipeline(args.input_dir, output, batch_size=args.batch_size, strict=args.strict)
        results = {}
        for split in SPLITS:
            loader = create_dataloader(output, split, batch_size=args.batch_size, shuffle=False)
            folder = output / split
            x = np.load(folder / "X.npy", allow_pickle=False)
            y = np.load(folder / "y.npy", allow_pickle=False)
            offset = 0
            labels = Counter()
            for features, targets in loader:
                end = offset + len(targets)
                if (features.dtype != torch.float32 or targets.dtype != torch.int64
                        or tuple(features.shape) != (len(targets), 18)
                        or not np.array_equal(features.numpy(), x[offset:end])
                        or not np.array_equal(targets.numpy(), y[offset:end])):
                    raise ValueError(f"{split}: DataLoader output disagrees with exported tensors")
                labels.update(targets.tolist())
                offset = end
            if offset != summary["splits"][split] or offset != len(y):
                raise ValueError(f"{split}: DataLoader sample count mismatch")
            results[split] = {"samples": offset, "features": 18, "X_shape": list(x.shape),
                              "X_dtype": str(x.dtype), "y_shape": list(y.shape), "y_dtype": str(y.dtype),
                              "label_counts": dict(sorted(labels.items()))}
        print(json.dumps({"status": "PASS", "output_dir": str(output),
                          "clean": summary["clean"], "splits": results}, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"W8-C1 demo error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
