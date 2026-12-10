"""SGOD-P2-W05-B1: statistics of the TRAIN data each FL client will load.

Rows are re-parsed from raw files with the C1 cleaner (src.c1_cleaner.parse_frame,
1-based source_line) and joined to the W04-B1 client keys (0-based source_line).

  python -m src.partition.client_train_stats extract --raw-dir RAW
  python -m src.partition.client_train_stats stats
Exit codes: 0 all checks pass, 2 bad input, 3 a check failed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from array import array
from pathlib import Path
import numpy as np

from src.c1_cleaner import SOURCES, RowError, parse_frame
from src.partition.client_io import decode_keys

VERSION = "1.0.0"
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]
FEATURES = (["can_id_int", "dlc"] + [f"data_{i}" for i in range(8)]
            + [f"payload_mask_{i}" for i in range(8)])
LINE_OFFSET = 1  # C1 source_line = B1 source_line + 1


def features_from_frame(frame):
    """C1 parse_frame tuple -> 18 integers (hcrl_frame_18)."""
    dlc = frame[2]
    data = [int(b, 16) if b else 0 for b in frame[3:11]]
    return [int(frame[1], 16), dlc, *data, *[int(i < dlc) for i in range(8)]]


def extract_source(path: Path):
    """Return (c1_line, class_id, X int32 (N,18), rejected_count)."""
    lines, cls, x, bad = array("q"), array("b"), array("i"), 0
    with path.open("rb") as fh:
        for number, raw in enumerate(fh, 1):
            try:
                frame = parse_frame(raw.decode("utf-8"), path.name, number)
            except (UnicodeDecodeError, RowError):
                bad += 1
                continue
            lines.append(number)
            cls.append(CLASSES.index(frame[13]))
            x.extend(features_from_frame(frame))
    return (np.array(lines, np.int64), np.array(cls, np.int8),
            np.array(x, np.int32).reshape(-1, 18), bad)


def locate(c1_lines, b1_lines):
    """Positions of B1 (0-based) lines inside the sorted C1 (1-based) lines."""
    want = np.asarray(b1_lines, np.int64) + LINE_OFFSET
    pos = np.searchsorted(c1_lines, want)
    if want.size and (pos.max() >= len(c1_lines) or not np.array_equal(c1_lines[pos], want)):
        raise ValueError("client key has no matching C1 row")
    return pos


def class_weights(counts):
    """Inverse frequency over classes present; absent class -> 0 (fl_contract 4.1)."""
    counts = np.asarray(counts, float)
    present = counts > 0
    w = np.zeros_like(counts)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return w


def compare_reported(expected: dict, reported: dict):
    """Compare n_k computed here with num_samples reported by the FL clients."""
    return [{"client_id": c, "expected": expected.get(c), "reported": reported.get(c)}
            for c in sorted(set(expected) | set(reported))
            if expected.get(c) != reported.get(c)]


def invalid_rows(x):
    dlc, data, mask = x[:, 1], x[:, 2:10], x[:, 10:18]
    exp = np.arange(8)[None, :] < dlc[:, None]
    bad = ((x[:, 0] < 0) | (x[:, 0] > 0x1FFFFFFF) | (dlc < 0) | (dlc > 8)
           | ((data < 0) | (data > 255)).any(1) | (mask != exp).any(1)
           | ((data != 0) & ~exp).any(1))
    return int(bad.sum())


class Acc:
    def __init__(self):
        self.n, self.bad, self.mismatch = 0, 0, 0
        self.cls = np.zeros(5, np.int64)
        self.src = {}
        self.dlc = np.zeros(9, np.int64)
        self.min = np.full(18, np.inf)
        self.max = np.full(18, -np.inf)
        self.sum = np.zeros(18)
        self.sq = np.zeros(18)
        self.ids = np.empty(0, np.int32)

    def add(self, source, x, cls, idx_cls):
        if not len(x):
            return
        self.n += len(x)
        self.src[source] = len(x)
        self.bad += invalid_rows(x)
        self.mismatch += int((cls != idx_cls).sum())
        self.cls += np.bincount(cls, minlength=5)
        self.dlc += np.bincount(x[:, 1], minlength=9)
        for j in range(18):
            col = x[:, j].astype(np.float64)
            self.min[j] = min(self.min[j], col.min())
            self.max[j] = max(self.max[j], col.max())
            self.sum[j] += col.sum()
            self.sq[j] += np.dot(col, col)
        self.ids = np.union1d(self.ids, x[:, 0])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_stats(a):
    idx = np.load(a.index)
    i_src, i_line, i_cls, i_split = (idx[k] for k in ("src", "line", "cls", "split"))
    scen = sorted(p for p in a.partitions.iterdir() if (p / "partition_map.json").is_file())
    if not scen:
        raise FileNotFoundError(f"no scenarios in {a.partitions}")
    keys, accs, checks = {}, {}, {}
    for s in scen:
        pm = json.loads((s / "partition_map.json").read_text())
        files = [s / c["file"] for c in pm["clients"]]
        keys[s.name] = [np.load(f) for f in files]
        accs[s.name] = [Acc() for _ in files]
        ref = dict(l.split()[::-1] for l in (a.reference / s.name / "checksums.sha256").read_text().splitlines())
        joined = np.concatenate(keys[s.name])
        train = (i_split == 0)
        train_keys = (i_src[train].astype(np.int64) << 32) | i_line[train]
        checks[s.name] = {
            "files_match_committed_sha256": all(sha256_file(f) == ref[f.name] for f in files),
            "no_duplicate_or_overlap": bool(len(np.unique(joined)) == len(joined)),
            "union_equals_train": bool(np.array_equal(np.sort(joined), np.sort(train_keys))),
        }
    for sid, source in enumerate(SOURCES):
        z = np.load(a.cache / f"{source}.npz")
        c1_lines, cls, x = z["line"], z["cls"], z["x"]
        m = i_src == sid
        if len(c1_lines) != m.sum():
            raise ValueError(f"{source}: C1 rows {len(c1_lines)} != index rows {m.sum()}")
        idx_cls = i_cls[m][locate(c1_lines, i_line[m])]  # index is in line order
        for name in keys:
            for k, key in enumerate(keys[name]):
                src_ids, b1 = decode_keys(key)
                pos = locate(c1_lines, b1[src_ids == sid])
                accs[name][k].add(source, x[pos], cls[pos], idx_cls[pos])
        print("done", source, flush=True)

    summary, feats, n_k = [], [], {}
    for name, clients in accs.items():
        with (a.reference / name / "partition_stats.csv").open(encoding="utf-8") as fh:
            ref = list(csv.DictReader(fh))
        same = len(ref) == len(clients)
        n_k[name] = {}
        for acc, r in zip(clients, ref):
            cid = r["client_id"]
            same &= acc.n == int(r["rows"]) and all(acc.cls[j] == int(r[c]) for j, c in enumerate(CLASSES))
            n_k[name][cid] = acc.n
            w = class_weights(acc.cls)
            summary.append({
                "scenario": name, "client_id": cid, "n_k": acc.n,
                **{c: int(acc.cls[j]) for j, c in enumerate(CLASSES)},
                "attack_ratio": round(1 - acc.cls[0] / acc.n, 6),
                **{f"weight_{c}": round(float(w[j]), 6) for j, c in enumerate(CLASSES)},
                **{f"rows_{s.split('_')[0]}": acc.src.get(s, 0) for s in SOURCES},
                "unique_can_ids": len(acc.ids),
                **{f"dlc_{d}": int(acc.dlc[d]) for d in range(9)},
            })
            for j, f in enumerate(FEATURES):
                mean = acc.sum[j] / acc.n
                feats.append({"scenario": name, "client_id": cid, "feature": f,
                              "min": int(acc.min[j]), "max": int(acc.max[j]), "mean": round(mean, 6),
                              "std": round(float(np.sqrt(max(acc.sq[j] / acc.n - mean ** 2, 0))), 6)})
        checks[name].update({
            "invalid_feature_rows": sum(c.bad for c in clients),
            "label_mismatch_c1_vs_index": sum(c.mismatch for c in clients),
            "matches_w04_partition_stats": bool(same),
        })
    ok = all(v is True or (type(v) is int and v == 0) for c in checks.values() for v in c.values())
    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "client_summary.csv", summary)
    write_csv(a.out / "feature_stats.csv", feats)
    (a.out / "expected_num_samples.json").write_text(json.dumps(n_k, indent=2) + "\n")
    (a.out / "checks.json").write_text(json.dumps(
        {"version": VERSION, "line_offset": LINE_OFFSET, "all_passed": ok, "scenarios": checks}, indent=2) + "\n")
    print(json.dumps(checks, indent=1), "\nALL PASSED" if ok else "\nFAILED")
    return 0 if ok else 3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "stats"])
    p.add_argument("--raw-dir", type=Path)
    p.add_argument("--sources", nargs="*", default=list(SOURCES))
    p.add_argument("--cache", type=Path, default=Path("data/partitions/_cache/features"))
    p.add_argument("--index", type=Path, default=Path("data/partitions/_cache/index.npz"))
    p.add_argument("--partitions", type=Path, default=Path("data/partitions/v1"))
    p.add_argument("--reference", type=Path, default=Path("results/partition/v1"))
    p.add_argument("--out", type=Path, default=Path("results/client_stats/v1"))
    a = p.parse_args(argv)
    try:
        if a.command == "stats":
            return run_stats(a)
        if not a.raw_dir:
            p.error("extract needs --raw-dir")
        a.cache.mkdir(parents=True, exist_ok=True)
        for source in a.sources:
            line, cls, x, bad = extract_source(a.raw_dir / source)
            np.savez(a.cache / f"{source}.npz", line=line, cls=cls, x=x)
            print(f"{source}: valid={len(line)} rejected={bad}", flush=True)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
