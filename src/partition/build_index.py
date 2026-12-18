#!/usr/bin/env python3
"""
build_index.py - SGOD-P2-W04-B1
Stream raw HCRL files -> compact observation index with split assignment.

Reuses the W02-B2 / W03-B2 split algorithm (src.preprocessing.split_strategy.
assign_split_groups: purged_temporal, seed 42, 70/15/15, gap 1%, shared_tail
policy 'exclude') per source file. Output holds ONLY identity + label + split,
never payloads (identity = (source_id, source_line), source_line is 0-based,
identical to can_parser.py).

PROVISIONAL: DEC-002 (shared tail) and DEC-008 (fractions/gap) are not yet
mentor-approved. DEC-003 (binary vs multiclass) pending: both label and
attack_type are kept.

Usage:
  python -m src.partition.build_index --raw-dir D:/SGOD/SGOD-B1-raw-data \
      --repo-root . --out data/partitions/_cache/index.npz
"""
from __future__ import annotations
import argparse, json, logging, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

LOG = logging.getLogger("build_index")

SOURCES = ["DoS_dataset.csv", "Fuzzy_dataset.csv", "gear_dataset.csv",
           "RPM_dataset.csv", "normal_run_data.txt"]
ATTACK_BY_SOURCE = {"DoS_dataset.csv": "dos", "Fuzzy_dataset.csv": "fuzzy",
                    "gear_dataset.csv": "gear", "RPM_dataset.csv": "rpm"}
# class ids used everywhere downstream
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]
SPLITS = ["train", "val", "test", "purged", "excluded_shared_tail"]
NORMAL_RE = re.compile(r"Timestamp:\s*([0-9]+(?:\.[0-9]+)?)\s+ID:\s*([0-9A-Fa-f]+)\s+\S+\s+DLC:\s*([0-9]+)")


def _scan_csv(path: Path):
    ts, flags, lines = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for i, line in enumerate(fh):
            s = line.rstrip("\r\n")
            if not s:
                continue
            j = s.find(",")
            try:
                t = float(s[:j])
            except ValueError:
                continue
            f = s[-1]
            if f not in "RT":
                continue
            ts.append(t); flags.append(1 if f == "T" else 0); lines.append(i)
    return (np.asarray(lines, np.int64), np.asarray(ts, np.float64),
            np.asarray(flags, np.uint8))


def _scan_txt(path: Path):
    ts, lines = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            m = NORMAL_RE.search(line)
            if not m:
                if line.strip():
                    LOG.warning("%s line %d unrecognized, skipped", path.name, i)
                continue
            ts.append(float(m.group(1))); lines.append(i)
    n = len(lines)
    return (np.asarray(lines, np.int64), np.asarray(ts, np.float64),
            np.zeros(n, np.uint8))


def build(raw_dir: Path, repo_root: Path, out: Path, seed: int = 42,
          shared_tail_policy: str = "exclude", only: list[str] | None = None):
    sys.path.insert(0, str(repo_root))
    from src.preprocessing.split_strategy import (assign_split_groups,
        TRAIN_FRAC, VAL_FRAC, TEST_FRAC, GAP_FRAC)

    parts = {}
    meta = {"seed": seed, "train_frac": TRAIN_FRAC, "val_frac": VAL_FRAC,
            "test_frac": TEST_FRAC, "gap_frac": GAP_FRAC,
            "shared_tail_policy": shared_tail_policy, "sources": {}}
    for sid, name in enumerate(SOURCES):
        if only and name not in only:
            continue
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"raw file missing: {path}")
        t0 = time.time()
        lines, ts, flag = _scan_txt(path) if name.endswith(".txt") else _scan_csv(path)
        df = pd.DataFrame({"timestamp": ts, "source_file": name, "line": lines})
        df = assign_split_groups(df, strategy="purged_temporal", seed=seed,
                                 shared_tail_policy=shared_tail_policy)
        split = pd.Categorical(df["split"], categories=SPLITS).codes.astype(np.uint8)
        atk = ATTACK_BY_SOURCE.get(name, "normal")
        cls = np.where(flag == 1, CLASSES.index(atk), 0).astype(np.uint8)
        parts[sid] = dict(src=np.full(len(lines), sid, np.uint8),
                          line=lines.astype(np.int32), label=flag,
                          cls=cls, split=split)
        counts = {s: int((split == k).sum()) for k, s in enumerate(SPLITS)}
        meta["sources"][name] = {"source_id": sid, "rows": int(len(lines)),
                                 "attack": int(flag.sum()), "split_counts": counts}
        LOG.info("%s: rows=%d attack=%d splits=%s (%.1fs)", name, len(lines),
                 int(flag.sum()), counts, time.time() - t0)
        del df
    out.parent.mkdir(parents=True, exist_ok=True)
    cat = {k: np.concatenate([p[k] for p in parts.values()]) for k in
           ("src", "line", "label", "cls", "split")}
    np.savez_compressed(out, **cat)
    meta["sources_order"] = SOURCES
    meta["classes"] = CLASSES
    meta["splits"] = SPLITS
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    LOG.info("saved %s (%d rows)", out, len(cat["src"]))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("data/partitions/_cache/index.npz"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shared-tail-policy", default="exclude")
    ap.add_argument("--only", nargs="*", help="process only these source files")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build(a.raw_dir, a.repo_root, a.out, a.seed, a.shared_tail_policy, a.only)


if __name__ == "__main__":
    main()
