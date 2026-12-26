"""Run one W05 FL round through A2 profile conversion, C3 transport and C2 FedAvg."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from src.w05_b3.b1_stream import load_b1_client_stream


def import_bridge():
    """Keep PR #38 independent; the bridge is supplied by A2 PR #42/main after merge."""
    try:
        from src.integration.fl_e2e_bridge import ClientStreamInput, run_fl_e2e_round
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "W05 E2E bridge is unavailable. Merge/install A2 PR #42 "
            "(src/integration/fl_e2e_bridge.py) before running this script."
        ) from exc
    return ClientStreamInput, run_fl_e2e_round


parser = argparse.ArgumentParser(description="Run W05 B3 real client fit through A2/C3/C2.")
parser.add_argument("--train-root", type=Path, required=True)
parser.add_argument("--client-ids", default="0,1,2,3,4")
parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt")
parser.add_argument("--task-id", default="sgod-w05-b3-real-round")
parser.add_argument("--local-epochs", type=int, default=1)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--learning-rate", type=float, default=1e-3)
parser.add_argument("--min-fit-clients", type=int, default=2)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-train-batches", type=int)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--round-log", type=Path, help="Optional JSONL path for C2 round audit logs.")
args = parser.parse_args()

ClientStreamInput, run_fl_e2e_round = import_bridge()
clients = []
for value in [item.strip() for item in args.client_ids.split(",") if item.strip()]:
    client_id = f"label-{int(value) + 1:02d}"
    stream = load_b1_client_stream(args.train_root / f"client_{value}" / "train", client_id)
    clients.append(
        ClientStreamInput(
            client_id=stream.client_id,
            x_18=stream.partition.x,
            y=stream.partition.y,
            timestamps=stream.timestamps,
            source_files=stream.source_files,
        )
    )

summary = run_fl_e2e_round(
    args.checkpoint,
    clients,
    task_id=args.task_id,
    local_epochs=args.local_epochs,
    batch_size=args.batch_size,
    learning_rate=args.learning_rate,
    min_fit_clients=args.min_fit_clients,
    seed=args.seed,
    max_train_batches=args.max_train_batches,
    round_log_path=args.round_log,
)
summary["scenario"] = args.train_root.name
summary["seed"] = args.seed
summary["max_train_batches"] = args.max_train_batches
summary["round_log_path"] = str(args.round_log) if args.round_log else None
summary["bridge_dependency"] = "A2 PR #42: src/integration/fl_e2e_bridge.py"
args.output_dir.mkdir(parents=True, exist_ok=True)
(args.output_dir / "local_round_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
