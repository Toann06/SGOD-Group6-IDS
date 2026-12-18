import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from src.w04_b3.local_client import ClientSpec, LocalSoftmaxClient, decode_partition_keys


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(72, dtype=np.float32).reshape(4, 18) / 20
        self.y = np.array([0, 1, 1, 0], dtype=np.int64)
        self.client = LocalSoftmaxClient(self.x, self.y, ClientSpec("fixture-01"))

    def test_fit_changes_weights_and_returns_contract(self):
        before = self.client.get_parameters()
        weights, num_examples, metrics = self.client.fit(config={"local_epochs": 2})
        self.assertEqual(num_examples, 4)
        self.assertEqual(weights[0].dtype, np.float32)
        self.assertFalse(np.array_equal(before[0], weights[0]))
        self.assertEqual(metrics["client_id"], "fixture-01")

    def test_evaluate_and_weight_round_trip(self):
        weights = self.client.get_parameters()
        loss, num_examples, metrics = self.client.evaluate(weights)
        self.assertGreaterEqual(loss, 0)
        self.assertEqual(num_examples, 4)
        self.assertIn("accuracy", metrics)

    def test_reject_invalid_contract(self):
        with self.assertRaises(ValueError):
            LocalSoftmaxClient(self.x.astype(np.float64), self.y, ClientSpec("bad"))
        with self.assertRaises(ValueError):
            self.client.set_parameters([np.zeros((18, 2), dtype=np.float64), np.zeros(2, dtype=np.float32)])

    def test_decode_partition_keys(self):
        keys = np.array([(3 << 32) | 17, (1 << 32) | 9], dtype=np.int64)
        sources, lines = decode_partition_keys(keys)
        self.assertEqual(sources.tolist(), [3, 1])
        self.assertEqual(lines.tolist(), [17, 9])

    def test_flower_adapter_reports_missing_optional_dependency(self):
        from src.w04_b3.flower_adapter import build_flower_client, fl
        if fl is None:
            with self.assertRaisesRegex(RuntimeError, "Flower is not installed"):
                build_flower_client(self.client)


if __name__ == "__main__":
    unittest.main()
