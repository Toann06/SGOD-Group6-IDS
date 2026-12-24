from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts.w06_run_fl_rounds import main
from src.w05_b3.real_data_client import CLASS_ORDER, FEATURE_ORDER


ROOT = Path(__file__).resolve().parents[2]
CNN_CHECKPOINT = ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"


def _write_partition(directory: Path, rows: int, seed: int) -> None:
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    features = np.zeros((rows, 18), dtype=np.float32)
    features[:, 0] = rng.choice([16.0, 256.0, 512.0, 768.0], size=rows)
    features[:, 1] = 8.0
    features[:, 2:10] = rng.integers(0, 256, size=(rows, 8)).astype(np.float32)
    features[:, 10:18] = 1.0
    labels = rng.integers(0, 5, size=rows, dtype=np.int64)
    np.save(directory / "X.npy", features)
    np.save(directory / "y.npy", labels)
    (directory / "report.json").write_text(
        json.dumps(
            {
                "profile": "hcrl_frame_18",
                "n_features": 18,
                "rows": rows,
                "feature_order": list(FEATURE_ORDER),
                "label_mapping": {
                    "mapping": {name: index for index, name in enumerate(CLASS_ORDER)}
                },
            }
        ),
        encoding="utf-8",
    )
    with (directory / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["timestamp", "source_file", "source_line", "mapped_label"],
        )
        writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow(
                {
                    "timestamp": index * 0.1,
                    "source_file": "synthetic-trace.csv",
                    "source_line": index + 1,
                    "mapped_label": int(label),
                }
            )


def test_w06_runner_executes_cnn_sequence_round_and_tests_best_checkpoint(tmp_path: Path) -> None:
    export_root = tmp_path / "export"
    scenario_name = "cnn_smoke_seed42"
    scenario = export_root / scenario_name
    _write_partition(scenario / "client_0" / "train", rows=16, seed=1)
    _write_partition(scenario / "client_1" / "train", rows=20, seed=2)
    _write_partition(export_root / "global" / "val", rows=18, seed=3)
    _write_partition(export_root / "global" / "test", rows=14, seed=4)

    config_path = tmp_path / "experiment.json"
    config_path.write_text(
        json.dumps(
            {
                "fl": {
                    "rounds": 1,
                    "local_epochs": 1,
                    "batch_size": 8,
                    "learning_rate": 0.001,
                    "min_fit_clients": 2,
                    "early_stopping_patience": 0,
                    "init": "checkpoint",
                },
                "model": {"checkpoint": str(CNN_CHECKPOINT)},
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "run"

    main(
        [
            "--config",
            str(config_path),
            "--scenario",
            scenario_name,
            "--export-root",
            str(export_root),
            "--checkpoint",
            str(CNN_CHECKPOINT),
            "--rounds",
            "1",
            "--max-train-batches",
            "1",
            "--eval-max-rows",
            "6",
            "--final-test",
            "--out-dir",
            str(output_dir),
        ]
    )

    run_config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    final_test = json.loads((output_dir / "final_test.json").read_text(encoding="utf-8"))
    assert run_config["model_id"] == "cnn1d_seq"
    assert run_config["input_mode"] == "sequence_3d"
    assert run_config["smoke"] is True
    assert str(tmp_path) not in json.dumps(run_config)
    assert final_test["checkpoint_round"] == 1
    assert final_test["smoke"] is True
