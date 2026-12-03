#!/usr/bin/env python3
"""REM-006: Multi-source real-data leakage coverage (4 CSVs + normal_run_data.txt + shared-tail)."""
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd

DATA_DIR = Path(os.environ.get("SGOD_DATA_DIR", r"D:\SGOD\SGOD-B2"))
REPO = Path(__file__).resolve().parents[3]

from src.preprocessing.pipeline import parse_txt_row, NORMAL_SOURCE
from src.preprocessing.split_strategy import (
    assign_split_groups,
    SHARED_TAIL_TS_START,
    SHARED_TAIL_TS_END,
)
from src.preprocessing.tools.leakage_audit import run_leakage_audit

COLS = [
    "timestamp", "can_id", "dlc",
    "data_0", "data_1", "data_2", "data_3",
    "data_4", "data_5", "data_6", "data_7", "flag_raw",
]
SOURCES = {
    "DoS_dataset.csv": 10000,
    "Fuzzy_dataset.csv": 10000,
    "gear_dataset.csv": 10000,
    "RPM_dataset.csv": 10000,
}


def load_normal_txt_sample(fp: Path, nrows: int = 10000) -> pd.DataFrame:
    rows = []
    with fp.open("r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f, start=1):
            if len(rows) >= nrows:
                break
            parsed = parse_txt_row(line, source_line=idx, source_file=NORMAL_SOURCE)
            if parsed is not None:
                rows.append(parsed)
    return pd.DataFrame(rows)


def load_dos_tail_sample(fp: Path, max_tail_rows: int = 5000) -> pd.DataFrame:
    """Read tail lines of DoS_dataset.csv to capture real shared-tail timestamps."""
    tail_lines: list[str] = []
    # Read last ~150k bytes (~2500-3000 rows) efficiently without loading whole 190MB file
    file_size = fp.stat().st_size
    seek_pos = max(0, file_size - 400_000)
    with fp.open("r", encoding="utf-8", errors="replace") as f:
        if seek_pos > 0:
            f.seek(seek_pos)
            f.readline()  # discard partial line
        for line in f:
            tail_lines.append(line)
    tail_lines = tail_lines[-max_tail_rows:]
    import io
    df = pd.read_csv(
        io.StringIO("".join(tail_lines)),
        header=None, names=COLS, dtype={"can_id": str, "flag_raw": str},
    )
    df["source_file"] = "DoS_dataset.csv"
    # Offset source_line so observation identities do not collide with head rows 1..10000
    df["source_line"] = range(3_600_000, 3_600_000 + len(df))
    df["label"] = df["flag_raw"].str.strip().str.upper().map({"R": 0, "T": 1}).fillna(-1).astype(int)
    df["attack_type"] = df["flag_raw"].str.strip().str.upper().map({"R": "normal", "T": "attack"}).fillna("unknown")
    return df


def main():
    from src.preprocessing.tools.split_manifest import load_hcrl_csv_sample
    dfs = []
    for fname, nrows in SOURCES.items():
        fp = DATA_DIR / fname
        if not fp.exists():
            print(f"SKIP: {fname} not found")
            continue
        df = load_hcrl_csv_sample(fp, source_file=fname, nrows=nrows)
        dfs.append(df)
        print(f"  Loaded {len(df)} head rows from {fname}")

    # Load DoS shared-tail region sample
    dos_fp = DATA_DIR / "DoS_dataset.csv"
    dos_tail = load_dos_tail_sample(dos_fp, max_tail_rows=5000)
    tail_in_range = int(
        ((dos_tail["timestamp"] >= SHARED_TAIL_TS_START) & (dos_tail["timestamp"] <= SHARED_TAIL_TS_END)).sum()
    )
    print(f"  Loaded {len(dos_tail)} tail rows from DoS_dataset.csv (shared-tail range rows={tail_in_range})")
    dfs.append(dos_tail)

    # Load normal_run_data.txt sample
    txt_fp = DATA_DIR / "normal_run_data.txt"
    if txt_fp.exists():
        df_txt = load_normal_txt_sample(txt_fp, nrows=10000)
        print(f"  Loaded {len(df_txt)} rows from normal_run_data.txt")
        dfs.append(df_txt)

    df_all = pd.concat(dfs, ignore_index=True)
    print(f"Total: {len(df_all)} rows across all 5 dataset files")

    df_split = assign_split_groups(df_all, shared_tail_policy="exclude")
    train = df_split[df_split["split"] == "train"]
    val   = df_split[df_split["split"] == "val"]
    test  = df_split[df_split["split"] == "test"]
    excl_tail_count = int((df_split["split"] == "excluded_shared_tail").sum())
    print(f"  excluded_shared_tail rows isolated: {excl_tail_count}")

    EXCL = {
        "label", "attack_type", "flag_raw", "source_file", "source_line",
        "label_provenance", "segment_id", "split", "timestamp",
    }
    feat_cols = [c for c in df_split.columns if c not in EXCL]
    feature_df = df_split[feat_cols]

    report = run_leakage_audit(
        train, val, test, full_df=df_split,
        feature_df=feature_df, sample_size=10000,
    )
    report["scope"]["sources_covered"] = (
        "DoS (10k head + 5k tail), Fuzzy (10k), gear (10k), RPM (10k), normal_run_data.txt (10k)"
    )
    report["scope"]["multi_source"] = True
    report["scope"]["shared_tail_rows_tested"] = tail_in_range
    report["scope"]["excluded_shared_tail_count"] = excl_tail_count

    print("Multi-source leakage audit:")
    for c in report["checks"]:
        icon = {"PASS": "OK", "FAIL": "FAIL", "NOT_VERIFIED": "??", "PROVISIONAL": "~"}.get(c["status"], "?")
        print(f"  [{icon}] {c['check_id']}: {c['status']} - {c['description'][:50]}")

    out = REPO / "results/preprocessing/week03/leakage_audit_multisource.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
