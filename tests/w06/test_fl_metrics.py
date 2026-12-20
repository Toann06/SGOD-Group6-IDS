import csv, json, tempfile, unittest
from pathlib import Path
import numpy as np
from src.w06.fl_metrics import confusion_matrix, summarize
from src.w06.fl_log import RunLogger, ROUND_COLUMNS, CLIENT_COLUMNS


class TestMetrics(unittest.TestCase):
    def test_against_sklearn_if_available(self):
        rng = np.random.default_rng(0); y = rng.integers(0, 5, 5000); p = np.where(rng.random(5000) < .7, y, rng.integers(0, 5, 5000))
        s = summarize(confusion_matrix(y, p))
        try:
            from sklearn.metrics import f1_score, accuracy_score
        except ImportError:
            self.skipTest("no sklearn")
        self.assertAlmostEqual(s["macro_f1"], f1_score(y, p, average="macro"), places=9)
        self.assertAlmostEqual(s["accuracy"], accuracy_score(y, p), places=9)

    def test_hand_computed(self):
        cm = confusion_matrix([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 2)
        self.assertEqual(cm.tolist(), [[1, 1], [1, 2]])
        s = summarize(cm, ("a", "b"))
        self.assertAlmostEqual(s["precision_a"], .5); self.assertAlmostEqual(s["recall_b"], 2 / 3)

    def test_absent_class_excluded_from_macro(self):
        cm = confusion_matrix([0, 0, 1], [0, 0, 1], 5)
        s = summarize(cm); self.assertEqual(s["macro_f1"], 1.0); self.assertEqual(s["support_rpm"], 0)

    def test_rejects_bad_labels(self):
        with self.assertRaises(ValueError): confusion_matrix([0, 5], [0, 1], 5)
        with self.assertRaises(ValueError): confusion_matrix([0, 1], [0], 5)

    def test_attack_rates(self):
        cm = confusion_matrix([0, 0, 0, 0, 1, 2], [0, 0, 0, 1, 1, 0], 5)
        s = summarize(cm); self.assertAlmostEqual(s["false_positive_rate"], .25); self.assertAlmostEqual(s["attack_recall"], .5)


class TestLogger(unittest.TestCase):
    def test_roundtrip_and_unknown_column(self):
        with tempfile.TemporaryDirectory() as d:
            lg = RunLogger(d, "iid_K5_seed42", mock=True)
            lg.round(round=0, status="initial", val_macro_f1=0.9); lg.client(round=1, client_id="iid-01", num_samples=10)
            rows = list(csv.DictReader((Path(d) / "round_metrics.csv").open())); self.assertEqual(rows[0]["mock"], "1")
            self.assertEqual(list(rows[0]), ROUND_COLUMNS)
            with self.assertRaises(KeyError): lg.round(round=1, bogus=1)
            lg.confusion(0, np.eye(5, dtype=int), ["a"] * 5); self.assertTrue((Path(d) / "confusion/round_000.json").exists())

if __name__ == "__main__":
    unittest.main()
