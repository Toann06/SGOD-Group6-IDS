"""Kiem tra cac so suy ra trong outputs/eda_real khop so goc cua B3/B1 (inputs/)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class BuildOutputsTest(unittest.TestCase):
    def test_derived_numbers(self):
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_eda_outputs.py"), "--output-dir", t],
                               capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            s = pd.read_csv(Path(t) / "tables" / "eda_summary_by_file.csv").set_index("source_file")
            self.assertEqual(int(s.valid.sum()), 17_558_346)
            self.assertEqual(int(s.label1_attack.sum()), 2_331_517)
            self.assertEqual(int(s.label0_normal.sum()), 15_226_829)
            csvs = s.loc[[i for i in s.index if i.endswith(".csv")]]
            self.assertTrue((csvs.derived_tail_rows == 891_068).all())
            self.assertTrue((csvs.derived_pre_gap_rows + csvs.derived_tail_rows == csvs.records).all())
            self.assertEqual(int(s.loc["normal_run_data.txt", "malformed"]), 1)
            self.assertTrue((csvs.tail_T_measured == 0).all())
            self.assertTrue((csvs.tail_R_measured == 891_068).all())
            self.assertEqual(list(csvs.derived_pre_gap_attack_pct), [21.17, 16.69, 16.81, 17.55])
            d = pd.read_csv(Path(t) / "tables" / "dedup_totals.csv").set_index("scope")
            self.assertEqual(int(d.loc["4 file CSV", "valid_dedup"]), 13_896_271)
            self.assertEqual(int(d.loc["4 file CSV + normal TXT", "valid_dedup"]), 14_885_142)
            self.assertEqual(d.loc["4 file CSV + normal TXT", "attack_pct_dedup"], 15.66)
            for name in ["label_distribution", "label_composition", "dlc_distribution", "gap_segments", "attack_id_vs_normal"]:
                self.assertTrue((Path(t) / "figures" / f"{name}.png").stat().st_size > 5000)


if __name__ == "__main__":
    unittest.main()
