"""Test tren FIXTURE tong hop (khong phai du lieu HCRL)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "analyze_tail_overlap.py"
sys.path.insert(0, str(ROOT / "scripts"))
from can_parser import ParseError, parse_csv_row, parse_normal_line  # noqa: E402

TAIL = [
    ("100.000000", "0316", "2", "aa", "bb"),
    ("100.500000", "0350", "2", "cc", "dd"),
    ("101.000000", "043f", "2", "ee", "ff"),
]


def write_csv(path, pre, tail, flags):
    lines = [",".join(r) + ",R" for r in pre]
    lines += [",".join(r) + "," + f for r, f in zip(tail, flags)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_dir(root, *, mutate_gear=False, normal=True):
    for i, name in enumerate(["DoS_dataset.csv", "Fuzzy_dataset.csv", "gear_dataset.csv", "RPM_dataset.csv"]):
        pre = [(f"{1 + i}.000000", "0001", "2", "00", "01"), (f"{1 + i}.500000", "0002", "2", "02", "03")]
        tail = list(TAIL)
        if mutate_gear and name == "gear_dataset.csv":
            tail[1] = ("100.500000", "0350", "2", "cc", "99")
        write_csv(root / name, pre, tail, ["R", "T" if i == 0 else "R", "R"])
    if normal:
        (root / "normal_run_data.txt").write_text(
            "Timestamp: 100.500000 ID: 0350 000 DLC: 2 cc dd\n"
            "Timestamp: 200.000000 ID: 0001 000 DLC: 2 00 01\n"
            "Timestamp: broken\n", encoding="utf-8")


def run(data, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--data-dir", str(data), "--output-dir", str(out), *extra],
                          capture_output=True, text=True, check=False)


class ParserTest(unittest.TestCase):
    def test_csv_dlc_and_flag(self):
        rec = parse_csv_row(["1.0", "00DF", "2", "AA", "bb", "T"], "Fuzzy_dataset.csv", 7)
        self.assertEqual((rec.can_id, rec.dlc, rec.label, rec.attack_type, rec.source_line), ("00df", 2, 1, "fuzzy", 7))

    def test_csv_errors_are_reported_not_fixed(self):
        for row, reason in [(["1.0", "001", "2", "aa", "R"], "csv_field_count_does_not_match_dlc"),
                            (["1.0", "001", "9", "aa", "R"], "dlc_out_of_range"),
                            (["1.0", "001", "2", "aa", "zz", "R"], "invalid_payload_byte"),
                            (["1.0", "001", "2", "aa", "bb", "X"], "invalid_flag")]:
            with self.assertRaises(ParseError) as ctx:
                parse_csv_row(row, "DoS_dataset.csv", 1)
            self.assertEqual(str(ctx.exception), reason)

    def test_normal_line(self):
        rec = parse_normal_line("Timestamp: 10.5 ID: 0350 000 DLC: 2 aa bb", 1)
        self.assertEqual((rec.label, rec.flag_raw, rec.label_provenance), (0, None, "inferred_from_source"))
        with self.assertRaises(ParseError):
            parse_normal_line("Timestamp: 10.5", 2)


class TailTest(unittest.TestCase):
    def test_identical_tails_detected(self):
        with tempfile.TemporaryDirectory() as t:
            data, out = Path(t) / "raw", Path(t) / "out"
            data.mkdir()
            make_dir(data)
            result = run(data, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            r = json.loads((out / "tail_overlap.json").read_text(encoding="utf-8"))
            self.assertTrue(r["core_digest_identical_across_files"])
            self.assertEqual(r["rows_core_identical_in_all_4_files"], 3)
            self.assertEqual(r["files"]["DoS_dataset.csv"]["tail_start_line"], 3)
            self.assertEqual(r["files"]["DoS_dataset.csv"]["tail_labels"], {"0": 2, "1": 1})
            self.assertEqual(r["flag_combinations_when_core_identical"], {"RRRR": 2, "TRRR": 1})
            self.assertFalse(r["core_plus_flag_digest_identical_across_files"])
            self.assertEqual(r["normal_vs_tail"], {"timestamp_matches": 1, "core_matches": 1})
            self.assertEqual(r["normal_txt"]["malformed"], 1)

    def test_mismatch_detected(self):
        with tempfile.TemporaryDirectory() as t:
            data, out = Path(t) / "raw", Path(t) / "out"
            data.mkdir()
            make_dir(data, mutate_gear=True)
            self.assertEqual(run(data, out).returncode, 0)
            r = json.loads((out / "tail_overlap.json").read_text(encoding="utf-8"))
            self.assertFalse(r["core_digest_identical_across_files"])
            self.assertEqual(r["rows_not_identical"], 1)
            self.assertEqual(len(r["mismatch_examples"]), 1)

    def test_missing_input_fails(self):
        with tempfile.TemporaryDirectory() as t:
            result = run(t, Path(t) / "out")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing required raw files", result.stderr)


if __name__ == "__main__":
    unittest.main()
