#!/usr/bin/env python3
"""Preprocessing HCRL Car-Hacking -> schema v1 (B2) + 2 cot de xuat. Chi dung thu vien chuan.

Moi file nguon -> <output-dir>/<ten_file>.normalized.csv voi cot:
  timestamp, can_id, dlc, data_0..data_7, flag_raw, label, attack_type, source_file, source_line  (15 cot cua B2)
  label_provenance : observed_flag | inferred_from_source        (DE XUAT, cho B2 dong y)
  segment_id       : 0,1,... tang them 1 sau moi khoang timestamp > --gap-seconds trong cung file
                     (DE XUAT; chi DANH DAU, khong cat bo gi - quyet dinh cat chua duoc mentor chot, D3)
Du lieu goc chi duoc doc. Dong loi khong tu sua: ghi vao errors.csv va loai khoi file dau ra.
Cung ghi preprocess_summary.json (so luong, ly do loi, so segment) de lam bang chung.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from can_parser import CSV_SOURCES, NORMAL_SOURCE, REQUIRED_FILES, ParseError, parse_csv_row, parse_normal_line  # noqa: E402

COLUMNS = ["timestamp", "can_id", "dlc", *[f"data_{i}" for i in range(8)], "flag_raw", "label",
           "attack_type", "source_file", "source_line", "label_provenance", "segment_id"]
ERROR_COLUMNS = ["source_file", "source_line", "reason", "raw_text"]
RAW_TEXT_LIMIT = 200


def to_row(rec, segment_id: int) -> list:
    data = rec.data + [""] * (8 - len(rec.data))  # byte thieu do DLC < 8 de trong (null), khong phai loi
    return [rec.timestamp, rec.can_id, rec.dlc, *data, rec.flag_raw or "", rec.label, rec.attack_type,
            rec.source_file, rec.source_line, rec.label_provenance, segment_id]


def iter_source(path: Path):
    """Yield (line_number, raw_text, record_or_exception)."""
    name = path.name
    if name in CSV_SOURCES:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            for n, row in enumerate(csv.reader(f), start=1):
                try:
                    yield n, ",".join(row), parse_csv_row(row, name, n)
                except ParseError as e:
                    yield n, ",".join(row), e
    else:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, start=1):
                try:
                    yield n, line.rstrip("\r\n"), parse_normal_line(line, n, name)
                except ParseError as e:
                    yield n, line.rstrip("\r\n"), e


def process_file(path: Path, out_dir: Path, err_writer, gap_seconds: float, max_rows: int | None) -> dict:
    stats = {"source_file": path.name, "read": 0, "written": 0, "malformed": 0, "reasons": Counter(),
             "labels": Counter(), "segments": 0, "gaps": [], "timestamp_decreases": 0}
    out_path = out_dir / f"{path.name}.normalized.csv"
    prev_ts, segment = None, 0
    with out_path.open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(COLUMNS)
        for n, raw, item in iter_source(path):
            if max_rows is not None and n > max_rows:
                break
            stats["read"] += 1
            if isinstance(item, ParseError):
                stats["malformed"] += 1
                stats["reasons"][str(item)] += 1
                err_writer.writerow([path.name, n, str(item), raw[:RAW_TEXT_LIMIT]])
                continue
            ts = float(item.timestamp)
            if prev_ts is not None:
                if ts < prev_ts:
                    stats["timestamp_decreases"] += 1
                elif ts - prev_ts > gap_seconds:
                    segment += 1
                    stats["gaps"].append({"source_line": n, "gap_seconds": round(ts - prev_ts, 6)})
            prev_ts = ts
            w.writerow(to_row(item, segment))
            stats["written"] += 1
            stats["labels"][item.label] += 1
    stats["segments"] = segment + 1 if stats["written"] else 0
    stats["reasons"], stats["labels"] = dict(stats["reasons"]), {str(k): v for k, v in sorted(stats["labels"].items())}
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gap-seconds", type=float, default=1.0)
    ap.add_argument("--max-rows", type=int, default=None, help="chi xu ly N dong dau moi file (chay thu nhanh)")
    args = ap.parse_args()
    missing = [n for n in REQUIRED_FILES if not (args.data_dir / n).is_file()]
    if missing:
        ap.error("missing required raw files: " + ", ".join(missing))
    if args.output_dir.resolve() == args.data_dir.resolve():
        ap.error("output-dir phai khac data-dir de khong ghi de du lieu goc")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.output_dir / "errors.csv").open("w", encoding="utf-8", newline="") as ef:
        ew = csv.writer(ef)
        ew.writerow(ERROR_COLUMNS)
        for name in REQUIRED_FILES:
            r = process_file(args.data_dir / name, args.output_dir, ew, args.gap_seconds, args.max_rows)
            results.append(r)
            print(f"{name}: read={r['read']} written={r['written']} malformed={r['malformed']} segments={r['segments']}")
    summary = {"gap_seconds": args.gap_seconds, "max_rows": args.max_rows, "columns": COLUMNS,
               "totals": {k: sum(r[k] for r in results) for k in ("read", "written", "malformed")},
               "per_source": results,
               "note": "segment_id chi danh dau gap, khong cat du lieu; label_provenance va segment_id la cot de xuat"}
    (args.output_dir / "preprocess_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
