import tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.partition import client_train_stats as s
from src.preprocessing.feature_extraction import extract_frame_features

LINES = "1.0,0316,8,05,21,68,09,21,21,00,6f,R\r\nbad line\r\n3.0,018f,2,fe,5b,T\r\n"


class ClientTrainStats(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "DoS_dataset.csv"
        self.path.write_bytes(LINES.encode())

    def test_extract_uses_one_based_lines_and_skips_bad(self):
        line, cls, x, bad = s.extract_source(self.path)
        self.assertEqual((line.tolist(), cls.tolist(), bad), ([1, 3], [0, 1], 1))
        self.assertEqual(x.shape, (2, 18))

    def test_offset_maps_b1_key_to_same_row(self):
        line = s.extract_source(self.path)[0]
        self.assertEqual(s.locate(line, [0, 2]).tolist(), [0, 1])

    def test_missing_row_is_rejected(self):
        line = s.extract_source(self.path)[0]
        for key in ([1], [99]):
            with self.assertRaises(ValueError):
                s.locate(line, key)

    def test_features_match_b2_extractor(self):
        x = s.extract_source(self.path)[2]
        df = pd.DataFrame({"can_id": ["0316", "018f"], "dlc": [8, 2]})
        rows = [["05", "21", "68", "09", "21", "21", "00", "6f"], ["fe", "5b"] + [None] * 6]
        for i in range(8):
            # same decoding as W3-C1: hex -> int BEFORE calling the B2 extractor
            df[f"data_{i}"] = [None if r[i] is None else int(r[i], 16) for r in rows]
        ref = extract_frame_features(df)
        self.assertEqual(list(ref.columns), s.FEATURES)
        np.testing.assert_array_equal(x, ref.to_numpy().astype(np.int32))

    def test_invalid_rows_detected(self):
        x = s.extract_source(self.path)[2]
        self.assertEqual(s.invalid_rows(x), 0)
        x[1, 5] = 7  # payload outside DLC
        self.assertEqual(s.invalid_rows(x), 1)

    def test_class_weights_absent_class_is_zero(self):
        w = s.class_weights([30, 10, 0, 0, 0])
        np.testing.assert_allclose(w, [2 / 3, 2, 0, 0, 0])

    def test_reported_num_samples_mock(self):
        exp = {"a": 10, "b": 20}
        self.assertEqual(s.compare_reported(exp, dict(exp)), [])
        self.assertEqual(len(s.compare_reported(exp, {"a": 10})), 1)
        self.assertEqual(len(s.compare_reported(exp, {"a": 10, "b": 19})), 1)


if __name__ == "__main__":
    unittest.main()
