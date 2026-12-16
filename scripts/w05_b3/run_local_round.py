from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from src.w05_b3.real_data_client import TorchLocalClient, load_partition


def load_a1_checkpoint(a1_root: Path):
    module_path = a1_root / "models" / "w04_a2" / "mlp_baseline.py"
    spec = importlib.util.spec_from_file_location("sgod_a1_mlp", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load A model module: {module_path}")
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    checkpoint = a1_root / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt"
    model, meta = module.verify_checkpoint(checkpoint, require_frozen=True)
    if meta["feature_profile"] != "hcrl_frame_18" or meta["n_features"] != 18 or meta["num_classes"] != 5:
        raise ValueError("A checkpoint is not compatible with B1 18f/5-class partition")
    return model, meta


parser = argparse.ArgumentParser(description="Run verified W05 B3 local clients on B1 partitions.")
parser.add_argument("--a1-root", type=Path, required=True)
parser.add_argument("--train-root", type=Path, required=True)
parser.add_argument("--val-dir", type=Path, required=True)
parser.add_argument("--client-ids", default="0,1,2,3,4")
parser.add_argument("--local-epochs", type=int, default=1)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--learning-rate", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-train-batches", type=int)
parser.add_argument("--max-eval-batches", type=int)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()

validation = load_partition(args.val_dir)
report = {"scenario": args.train_root.name, "seed": args.seed, "local_epochs": args.local_epochs, "batch_size": args.batch_size, "max_train_batches": args.max_train_batches, "max_eval_batches": args.max_eval_batches, "clients": []}
for client_number in [item.strip() for item in args.client_ids.split(",") if item.strip()]:
    model, meta = load_a1_checkpoint(args.a1_root)
    train = load_partition(args.train_root / f"client_{client_number}" / "train")
    client = TorchLocalClient(model, train, f"label-{int(client_number)+1:02d}", args.learning_rate, args.seed)
    _, num_examples, fit_metrics = client.fit(local_epochs=args.local_epochs, batch_size=args.batch_size, max_batches=args.max_train_batches)
    val_loss, val_examples, val_metrics = client.evaluate(validation, batch_size=args.batch_size, max_batches=args.max_eval_batches)
    report["clients"].append({"client_id": client.client_id, "num_examples": num_examples, "fit": fit_metrics, "validation": {"loss": val_loss, "processed_examples": val_examples, "metrics": val_metrics}, "model_signature": meta["model_signature"], "checkpoint_state_dict_sha256": meta["state_dict_sha256"]})
args.output_dir.mkdir(parents=True, exist_ok=True)
(args.output_dir / "local_round_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
