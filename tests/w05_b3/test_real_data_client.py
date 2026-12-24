import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[2]; sys.path.insert(0, str(ROOT))
from src.w05_b3.real_data_client import CLASS_ORDER, FEATURE_ORDER, TorchLocalClient, canonical_weight_sha256, load_partition
from src.w05_b3.b1_stream import load_b1_client_stream


def write_partition(path: Path, x: np.ndarray, y: np.ndarray):
    path.mkdir(parents=True); np.save(path / "X.npy", x); np.save(path / "y.npy", y)
    (path / "report.json").write_text(json.dumps({"profile": "hcrl_frame_18", "n_features": 18, "rows": len(y), "feature_order": list(FEATURE_ORDER), "label_mapping": {"mapping": {name: i for i, name in enumerate(CLASS_ORDER)}}}))
    rows = "\n".join(f"{index + 1}.0,fixture.csv,{index + 1},normal,observed_flag,{int(label)}" for index, label in enumerate(y))
    (path / "metadata.csv").write_text("timestamp,source_file,source_line,attack_type,label_provenance,mapped_label\n" + rows + "\n")


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.path = Path(self.tmp.name)
        self.x = np.arange(72, dtype=np.float32).reshape(4, 18) / 255; self.y = np.array([0, 1, 2, 4], dtype=np.int64)
        write_partition(self.path / "train", self.x, self.y); self.partition = load_partition(self.path / "train")
        self.model = torch.nn.Linear(18, 5); self.client = TorchLocalClient(self.model, self.partition, "label-01")

    def tearDown(self):
        self.client = None; self.partition = None; gc.collect(); self.tmp.cleanup()

    def test_load_partition_contract(self): self.assertEqual(self.partition.rows, 4)
    def test_load_b1_stream_metadata_contract(self):
        stream = load_b1_client_stream(self.path / "train", "label-01")
        self.assertEqual(stream.timestamps.dtype, np.float64)
        self.assertEqual(stream.source_files[0], "fixture.csv")
        self.assertEqual(stream.source_lines.tolist(), [1, 2, 3, 4])
    def test_fit_evaluate_and_hash(self):
        parameters, n, metrics = self.client.fit(local_epochs=1, batch_size=2); self.assertEqual(n, 4); self.assertEqual(len(metrics["weight_sha256"]), 64)
        loss, processed, _ = self.client.evaluate(self.partition, batch_size=2); self.assertGreaterEqual(loss, 0); self.assertEqual(processed, 4); self.client.set_parameters(parameters); self.assertEqual(len(canonical_weight_sha256(self.model)), 64)
    def test_capped_fit_returns_exact_unique_nk(self):
        _, num_examples, metrics = self.client.fit(local_epochs=2, batch_size=2, max_batches=1)
        self.assertEqual(num_examples, 2)
        self.assertEqual(metrics["unique_samples_trained"], 2)
        self.assertEqual(metrics["processed_examples"], 4)
    def test_reject_bad_parameter(self):
        params = self.client.get_parameters(); params[0] = params[0].astype(np.float64)
        with self.assertRaises(ValueError): self.client.set_parameters(params)
    def test_reject_bad_label(self):
        write_partition(self.path / "bad", self.x, np.array([0, 1, 2, 5], dtype=np.int64))
        with self.assertRaises(ValueError): load_partition(self.path / "bad")
    def test_flower_dependency_is_explicit(self):
        from src.w05_b3.flower_adapter import build_flower_client, fl
        if fl is None:
            with self.assertRaisesRegex(RuntimeError, "Flower is not installed"):
                build_flower_client(self.client, self.partition)

    def test_seed_reproduces_dropout_update(self):
        state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        model_two = torch.nn.Linear(18, 5); model_two.load_state_dict(state)
        other = TorchLocalClient(model_two, self.partition, "label-01", seed=42)
        self.client.fit(local_epochs=1, batch_size=2)
        other.fit(local_epochs=1, batch_size=2)
        self.assertEqual(canonical_weight_sha256(self.model), canonical_weight_sha256(model_two))


if __name__ == "__main__": unittest.main()
