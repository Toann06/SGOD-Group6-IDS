from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from src.w04_b3.local_client import ClientSpec, LocalSoftmaxClient


parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
rng = np.random.default_rng(42)
x = rng.normal(size=(32, 18)).astype(np.float32)
y = (x[:, 0] + x[:, 1] > 0).astype(np.int64)
client = LocalSoftmaxClient(x, y, ClientSpec("demo-01"))
before = client.evaluate()
_, num_examples, fit_metrics = client.fit(config={"local_epochs": 2})
after = client.evaluate()
args.output_dir.mkdir(parents=True, exist_ok=True)
(args.output_dir / "local_training_report.json").write_text(json.dumps({"fixture": "synthetic; not a B1 partition", "num_examples": num_examples, "before_loss": before[0], "after_loss": after[0], "fit_metrics": fit_metrics, "evaluate_metrics": after[2]}, indent=2) + "\n", encoding="utf-8")
