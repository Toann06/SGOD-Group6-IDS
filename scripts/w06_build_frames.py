"""W06: dựng frames.csv của C1 theo từng nguồn (resumable), cho môi trường giới hạn thời gian/lệnh.
Kết quả giống hệt `python -m src.c1_cleaner` (dùng lại clean_source/COLUMNS, cùng thứ tự SOURCES).
  python scripts/w06_build_frames.py RAW OUT_DIR SOURCE [SOURCE ...]   # nối vào OUT_DIR/frames.csv
  python scripts/w06_build_frames.py RAW OUT_DIR --reset
"""
import csv, json, sys
from pathlib import Path
from src.c1_cleaner import COLUMNS, SOURCES, clean_source

raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
if sys.argv[3:] == ["--reset"]:
    for n in ("frames.csv", "errors.csv", "stats.jsonl"): (out / n).unlink(missing_ok=True)
    raise SystemExit(0)
done = [json.loads(l)["source_file"] for l in (out / "stats.jsonl").read_text().splitlines()] if (out / "stats.jsonl").exists() else []
want = sys.argv[3:]
for s in want:
    exp = SOURCES[len(done)] if len(done) < len(SOURCES) else None
    if s != exp: raise SystemExit(f"thứ tự sai: cần {exp}, nhận {s} (đã xong: {done})")
    new = not (out / "frames.csv").exists()
    with (out / "frames.csv").open("a", encoding="utf-8", newline="") as fo, (out / "errors.csv").open("a", encoding="utf-8", newline="") as fe:
        fr, er = csv.writer(fo), csv.writer(fe)
        if new:
            fr.writerow(COLUMNS); er.writerow(("source_file", "source_line", "reason", "raw_line"))
        st = clean_source(raw / s, fr, er)
    with (out / "stats.jsonl").open("a") as f: f.write(json.dumps(st) + "\n")
    done.append(s); print(s, st["valid"], "valid", st["invalid"], "invalid", flush=True)
