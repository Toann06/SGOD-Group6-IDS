"""Test preprocess.py tren FIXTURE tong hop (tests/fixtures/raw), khong phai du lieu HCRL."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "preprocess.py"
RAW = ROOT / "tests" / "fixtures" / "raw"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class PreprocessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        self.before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.iterdir()}
        r = run("--data-dir", str(RAW), "--output-dir", str(self.out))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.summary = json.loads((self.out / "preprocess_summary.json").read_text(encoding="utf-8"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_totals_and_errors_logged_not_fixed(self):
        self.assertEqual(self.summary["totals"], {"read": 15, "written": 12, "malformed": 3})
        errors = read(self.out / "errors.csv")
        self.assertEqual({(e["source_file"], e["source_line"], e["reason"]) for e in errors}, {
            ("DoS_dataset.csv", "4", "csv_field_count_does_not_match_dlc"),
            ("Fuzzy_dataset.csv", "3", "invalid_flag"),
            ("normal_run_data.txt", "3", "invalid_normal_format"),
        })

    def test_dlc_nulls_and_schema(self):
        rows = read(self.out / "Fuzzy_dataset.csv.normalized.csv")
        self.assertEqual(len(rows), 2)
        dlc5 = rows[0]
        self.assertEqual((dlc5["dlc"], dlc5["data_4"], dlc5["data_5"], dlc5["data_7"]), ("5", "55", "", ""))
        self.assertEqual((rows[1]["label"], rows[1]["attack_type"], rows[1]["flag_raw"]), ("1", "fuzzy", "T"))
        self.assertEqual(list(rows[0].keys()), [
            "timestamp", "can_id", "dlc", "data_0", "data_1", "data_2", "data_3", "data_4", "data_5", "data_6",
            "data_7", "flag_raw", "label", "attack_type", "source_file", "source_line", "label_provenance",
            "segment_id"])

    def test_gap_marked_not_cut(self):
        rows = read(self.out / "DoS_dataset.csv.normalized.csv")
        self.assertEqual([r["segment_id"] for r in rows], ["0", "0", "0", "1"])
        self.assertEqual(len(rows), 4)  # khong bi cat
        dos = next(r for r in self.summary["per_source"] if r["source_file"] == "DoS_dataset.csv")
        self.assertEqual(dos["gaps"], [{"source_line": 5, "gap_seconds": 19.999}])

    def test_normal_txt_label_inferred(self):
        rows = read(self.out / "normal_run_data.txt.normalized.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual({(r["label"], r["flag_raw"], r["label_provenance"]) for r in rows},
                         {("0", "", "inferred_from_source")})
        self.assertEqual(rows[0]["source_line"], "1")

    def test_raw_untouched(self):
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.iterdir()}
        self.assertEqual(self.before, after)

    def test_output_dir_must_differ_from_data_dir(self):
        r = run("--data-dir", str(RAW), "--output-dir", str(RAW))
        self.assertNotEqual(r.returncode, 0)

    def test_missing_input_fails(self):
        r = run("--data-dir", self.tmp.name, "--output-dir", str(Path(self.tmp.name) / "o2"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing required raw files", r.stderr)


if __name__ == "__main__":
    unittest.main()
