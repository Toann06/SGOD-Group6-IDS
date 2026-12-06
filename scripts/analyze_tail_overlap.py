#!/usr/bin/env python3
"""Kiem tra gia thuyet: doan duoi sau khoang gap la CUNG MOT doan ghi trong ca 4 file CSV.

Boi canh (B3 EDA v1): moi file CSV co dung 1 gap > 1s; sau gap ca 4 file bat dau o cung
timestamp 1478200727.419470, ket thuc o 1478201209.058944 va co cung 891.068 dong.

Script nay (chi doc, khong ghi/sua file goc, chi dung thu vien chuan):
  1. Tim gap lon nhat trong tung file CSV -> vi tri bat dau doan duoi.
  2. Duyet song song 4 doan duoi, so sanh tung dong theo (timestamp, can_id, dlc, data).
  3. Dem nhan T/R trong doan duoi tung file va xem khi noi dung frame giong nhau thi Flag co khac nhau khong.
  4. Neu co normal_run_data.txt: doi chieu khoang thoi gian va timestamp voi doan duoi.
Ket qua: tail_overlap.json, tables/*.csv, report.md trong --output-dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import islice, zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from can_parser import CSV_SOURCES, NORMAL_SOURCE, ParseError, parse_csv_row, parse_normal_line  # noqa: E402

MAX_MISMATCH_EXAMPLES = 20
NAMES = list(CSV_SOURCES)


def open_csv(path: Path):
    return path.open("r", encoding="utf-8-sig", errors="replace", newline="")


def find_gaps(path: Path, gap_seconds: float) -> dict:
    """Tong so dong va danh sach gap (line_number = dong dau tien SAU gap)."""
    gaps, previous, total = [], None, 0
    with open_csv(path) as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            total = line_number
            try:
                ts = float(row[0])
            except (ValueError, IndexError):
                continue
            if previous is not None and ts - previous > gap_seconds:
                gaps.append({"line_number": line_number, "previous_timestamp": previous,
                             "timestamp": ts, "gap_seconds": ts - previous})
            previous = ts
    return {"total_lines": total, "gaps": gaps}


def iter_tail(path: Path, start_line: int):
    with open_csv(path) as file:
        yield from enumerate(islice(csv.reader(file), start_line - 1, None), start=start_line)


def read_normal(path: Path, lo: float | None = None, hi: float | None = None):
    """Doc normal TXT. Tra ve (thong tin khoang thoi gian, dict ts->hash noi dung trong [lo, hi])."""
    first = last = None
    count = bad = 0
    hashes: dict[str, int] = {}
    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                rec = parse_normal_line(line, line_number)
            except ParseError:
                bad += 1
                continue
            ts = float(rec.timestamp)
            first = ts if first is None else min(first, ts)
            last = ts if last is None else max(last, ts)
            count += 1
            if lo is not None and lo <= ts <= hi:
                hashes[rec.timestamp] = hash(rec.core())
    return {"valid": count, "malformed": bad, "min_ts": first, "max_ts": last}, hashes


def analyse(data_dir: Path, gap_seconds: float) -> dict:
    located = {n: find_gaps(data_dir / n, gap_seconds) for n in NAMES}
    starts = {}
    for n, info in located.items():
        if not info["gaps"]:
            raise SystemExit(f"{n}: khong co gap > {gap_seconds}s, khong the tach doan duoi")
        info["gap_count"] = len(info["gaps"])
        info["chosen_gap"] = max(info["gaps"], key=lambda g: g["gap_seconds"])
        starts[n] = info["chosen_gap"]["line_number"]

    # Normal TXT: chi nap hash neu khoang thoi gian co the chong lan doan duoi.
    tail_lo = min(located[n]["chosen_gap"]["timestamp"] for n in NAMES)
    normal_info, normal_hashes = None, {}
    normal_path = data_dir / NORMAL_SOURCE
    if normal_path.is_file():
        normal_info, _ = read_normal(normal_path)
        if normal_info["max_ts"] is not None and normal_info["max_ts"] >= tail_lo:
            _, normal_hashes = read_normal(normal_path, tail_lo, normal_info["max_ts"])

    per = {n: {"rows": 0, "malformed": 0, "labels": Counter(), "first_ts": None, "last_ts": None,
               "core_sha": hashlib.sha256(), "full_sha": hashlib.sha256()} for n in NAMES}
    rows_total = all_equal = length_mismatch = 0
    flag_combo: Counter = Counter()
    mismatches: list[dict] = []
    normal_ts_match = normal_core_match = 0

    for group in zip_longest(*[iter_tail(data_dir / n, starts[n]) for n in NAMES]):
        rows_total += 1
        if any(item is None for item in group):
            length_mismatch += 1
            continue
        cores, flags, ok = [], [], True
        for n, (line_number, row) in zip(NAMES, group):
            p = per[n]
            p["rows"] += 1
            try:
                rec = parse_csv_row(row, n, line_number)
            except ParseError as error:
                p["malformed"] += 1
                ok = False
                cores.append(("MALFORMED", str(error)))
                flags.append("?")
                continue
            p["labels"][rec.label] += 1
            if p["first_ts"] is None:
                p["first_ts"] = rec.timestamp
            p["last_ts"] = rec.timestamp
            text = "|".join([rec.timestamp, rec.can_id, str(rec.dlc), *rec.data])
            p["core_sha"].update(text.encode() + b"\n")
            p["full_sha"].update((text + "|" + rec.flag_raw).encode() + b"\n")
            cores.append(rec.core())
            flags.append(rec.flag_raw)
        if ok and len(set(cores)) == 1:
            all_equal += 1
            flag_combo["".join(flags)] += 1
        elif len(mismatches) < MAX_MISMATCH_EXAMPLES:
            mismatches.append({"tail_row": rows_total,
                               **{f"{n}_line": starts[n] + rows_total - 1 for n in NAMES},
                               **{f"{n}_core": "|".join(map(str, c)) for n, c in zip(NAMES, cores)}})
        if normal_hashes and ok and cores[0][0] in normal_hashes:
            normal_ts_match += 1
            normal_core_match += int(normal_hashes[cores[0][0]] == hash(cores[0]))

    files = {}
    for n in NAMES:
        p = per[n]
        files[n] = {
            "total_lines": located[n]["total_lines"], "gap_count": located[n]["gap_count"],
            "gap": located[n]["chosen_gap"], "pre_gap_rows": starts[n] - 1,
            "tail_start_line": starts[n], "tail_rows": p["rows"], "tail_malformed": p["malformed"],
            "tail_labels": {str(k): v for k, v in sorted(p["labels"].items())},
            "tail_first_ts": p["first_ts"], "tail_last_ts": p["last_ts"],
            "tail_core_sha256": p["core_sha"].hexdigest(), "tail_full_sha256": p["full_sha"].hexdigest(),
        }
    return {
        "gap_seconds_threshold": gap_seconds,
        "file_order": NAMES,
        "files": files,
        "tail_rows_compared": rows_total,
        "rows_core_identical_in_all_4_files": all_equal,
        "rows_not_identical": rows_total - all_equal - length_mismatch,
        "length_mismatch_rows": length_mismatch,
        "flag_combinations_when_core_identical": dict(flag_combo),
        "core_digest_identical_across_files": len({v["tail_core_sha256"] for v in files.values()}) == 1,
        "core_plus_flag_digest_identical_across_files": len({v["tail_full_sha256"] for v in files.values()}) == 1,
        "mismatch_examples": mismatches,
        "normal_txt": normal_info,
        "normal_vs_tail": ({"timestamp_matches": normal_ts_match, "core_matches": normal_core_match}
                           if normal_info else None),
    }


def write_outputs(result: dict, out: Path) -> None:
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (out / "tail_overlap.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (tables / "tail_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_file", "total_lines", "gap_line", "gap_seconds", "pre_gap_rows", "tail_rows",
                    "tail_first_ts", "tail_last_ts", "tail_T", "tail_R", "tail_malformed", "tail_core_sha256"])
        for n, v in result["files"].items():
            w.writerow([n, v["total_lines"], v["gap"]["line_number"], f"{v['gap']['gap_seconds']:.6f}",
                        v["pre_gap_rows"], v["tail_rows"], v["tail_first_ts"], v["tail_last_ts"],
                        v["tail_labels"].get("1", 0), v["tail_labels"].get("0", 0), v["tail_malformed"],
                        v["tail_core_sha256"]])
    with (tables / "tail_mismatch_examples.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tail_row", *[f"{n}_line" for n in NAMES], *[f"{n}_core" for n in NAMES]])
        for m in result["mismatch_examples"]:
            w.writerow([m["tail_row"], *[m[f"{n}_line"] for n in NAMES], *[m[f"{n}_core"] for n in NAMES]])
    lines = [
        "# Tail overlap report (B1-W02)", "",
        f"- Gap threshold: {result['gap_seconds_threshold']} s",
        f"- Dong doan duoi da so sanh: {result['tail_rows_compared']}",
        f"- Dong co noi dung frame giong nhau o ca 4 file: {result['rows_core_identical_in_all_4_files']}",
        f"- Dong khong giong nhau: {result['rows_not_identical']}; lech do dai: {result['length_mismatch_rows']}",
        f"- Digest noi dung (khong gom Flag) giong nhau o ca 4 file: **{result['core_digest_identical_across_files']}**",
        f"- Digest gom ca Flag giong nhau o ca 4 file: **{result['core_plus_flag_digest_identical_across_files']}**",
        f"- To hop Flag khi noi dung giong nhau (thu tu {', '.join(NAMES)}): {result['flag_combinations_when_core_identical']}",
    ]
    if result["normal_vs_tail"]:
        lines += [f"- normal_run_data.txt: {result['normal_txt']}", f"- So voi doan duoi: {result['normal_vs_tail']}"]
    lines += ["", "Gioi han: ket qua chi dung cho dung 5 file raw da cung cap (doi chieu SHA-256 voi B1).", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--gap-seconds", type=float, default=1.0)
    args = ap.parse_args()
    missing = [n for n in NAMES if not (args.data_dir / n).is_file()]
    if missing:
        ap.error("missing required raw files: " + ", ".join(missing))
    result = analyse(args.data_dir, args.gap_seconds)
    write_outputs(result, args.output_dir)
    print(f"Tail analysis complete: {args.output_dir}")
    print("core digest identical across 4 files:", result["core_digest_identical_across_files"])


if __name__ == "__main__":
    main()
