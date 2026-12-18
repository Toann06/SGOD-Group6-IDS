#!/usr/bin/env python3
"""
partition_data.py - SGOD-P2-W04-B1  (REQ-05)
Partition the TRAIN split into K simulated FL clients (IID / Non-IID).

Input : index.npz from build_index.py (identity + label + split only).
Output: per scenario directory
          client_<i>.npy        sorted int64 keys  (source_id << 32) | source_line
          partition_map.json    parameters, per-client counts, hashes, checks
          partition_stats.csv   counts per client x class
          checksums.sha256      sha256 of every .npy
Only rows with split == 'train' are ever partitioned. val/test/purged/
excluded_shared_tail rows are never written to any client file.

Modes
  iid     seeded stratified round-robin per class (counts differ by <= 1)
  label   Dirichlet(alpha) label-skew over 5 classes (normal,dos,fuzzy,gear,rpm);
          --normal-split iid keeps the normal class equal per client
  time    per-source contiguous windows (temporal / source skew)

"Client" is a SIMULATED experiment id; no source file is an official client
(DEC-004 pending). Exit codes: 0 ok, 2 invalid config/input, 3 check failed.
"""
from __future__ import annotations
import argparse, hashlib, json, logging, platform, sys
from pathlib import Path
import numpy as np

__version__ = "1.0.0"
LOG = logging.getLogger("partition")
MODES = ("iid", "label", "time")
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]
SPLITS = ["train", "val", "test", "purged", "excluded_shared_tail"]
REQUIRED = ("src", "line", "label", "cls", "split")


class PartitionError(Exception):
    """Invalid config or input (exit 2)."""


class CheckError(Exception):
    """A post-partition integrity check failed (exit 3)."""


# ------------------------------------------------------------------ loading
def load_index(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise PartitionError(f"index file not found: {path}")
    try:
        z = np.load(path)
        idx = {k: z[k] for k in z.files}
    except Exception as e:                      # corrupt / not an npz
        raise PartitionError(f"cannot read index {path}: {e}") from e
    missing = [k for k in REQUIRED if k not in idx]
    if missing:
        raise PartitionError(f"index missing arrays: {missing} (need {list(REQUIRED)})")
    n = len(idx["src"])
    if n == 0:
        raise PartitionError("index is empty")
    if any(len(idx[k]) != n for k in REQUIRED):
        raise PartitionError("index arrays have different lengths")
    if idx["split"].max() >= len(SPLITS):
        raise PartitionError("index has unknown split code")
    if idx["cls"].max() >= len(CLASSES):
        raise PartitionError("index has unknown class code")
    if (idx["line"] < 0).any():
        raise PartitionError("index has negative source_line")
    return idx


def index_fingerprint(idx: dict) -> str:
    h = hashlib.sha256()
    for k in ("src", "line", "split", "cls"):
        h.update(np.ascontiguousarray(idx[k]).tobytes())
    return h.hexdigest()


def make_keys(src, line) -> np.ndarray:
    return (src.astype(np.int64) << 32) | line.astype(np.int64)


# --------------------------------------------------------------- validation
def validate_args(mode, k, alpha, seed, min_per_client, min_attack, n_train, normal_split="dirichlet"):
    if mode not in MODES:
        raise PartitionError(f"unknown mode {mode!r}; choose one of {MODES}")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 2:
        raise PartitionError(f"num_clients must be an integer >= 2, got {k!r}")
    if k > n_train:
        raise PartitionError(f"num_clients={k} exceeds train rows={n_train}")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise PartitionError(f"seed must be a non-negative integer, got {seed!r}")
    if normal_split not in ("dirichlet", "iid"):
        raise PartitionError(f"normal_split must be 'dirichlet' or 'iid', got {normal_split!r}")
    if mode == "label":
        if alpha is None or not np.isfinite(alpha) or alpha <= 0:
            raise PartitionError(f"alpha must be a finite number > 0 for mode 'label', got {alpha!r}")
    if min_per_client < 0 or min_attack < 0:
        raise PartitionError("min_per_client / min_attack must be >= 0")


# ------------------------------------------------------------- partitioners
def _assign_iid(cls, k, rng):
    assign = np.empty(len(cls), np.uint8)
    for c in range(len(CLASSES)):
        pos = np.flatnonzero(cls == c)
        if len(pos) == 0:
            continue
        perm = rng.permutation(pos)
        off = int(rng.integers(k))
        assign[perm] = (np.arange(len(perm)) + off) % k
    return assign


def _split_counts(n, p):
    """Largest-remainder rounding so counts sum to n exactly."""
    raw = p * n
    cnt = np.floor(raw).astype(np.int64)
    rem = n - cnt.sum()
    if rem > 0:
        order = np.argsort(-(raw - cnt), kind="stable")[:rem]
        cnt[order] += 1
    return cnt


def _assign_label(cls, label, k, alpha, rng, min_per_client, min_attack, max_tries=2000,
                  normal_split="dirichlet"):
    present = [c for c in range(len(CLASSES)) if (cls == c).any()]
    pos_by_class = {c: rng.permutation(np.flatnonzero(cls == c)) for c in present}
    for attempt in range(1, max_tries + 1):
        props = {c: rng.dirichlet(np.full(k, alpha)) for c in present}
        if normal_split == "iid" and 0 in props:      # equal share of normal traffic per client
            props[0] = np.full(k, 1.0 / k)
        tot = np.zeros(k, np.int64); atk = np.zeros(k, np.int64)
        counts = {c: _split_counts(len(pos_by_class[c]), props[c]) for c in present}
        for c in present:
            tot += counts[c]
            if c != 0:
                atk += counts[c]
        if tot.min() >= min_per_client and atk.min() >= min_attack:
            assign = np.empty(len(cls), np.uint8)
            for c in present:
                bounds = np.concatenate([[0], np.cumsum(counts[c])])
                for j in range(k):
                    assign[pos_by_class[c][bounds[j]:bounds[j + 1]]] = j
            return assign, attempt
    raise PartitionError(
        f"no Dirichlet draw met min_per_client={min_per_client} and "
        f"min_attack={min_attack} in {max_tries} tries (alpha={alpha}, K={k}); "
        "lower the minimums, raise alpha or reduce K")


def _assign_time(src, k, rng):
    assign = np.empty(len(src), np.uint8)
    offsets = {}
    for s in np.unique(src):
        pos = np.flatnonzero(src == s)          # already in line (= time) order
        off = int(rng.integers(k)); offsets[int(s)] = off
        for j, block in enumerate(np.array_split(pos, k)):
            assign[block] = (j + off) % k
    return assign, offsets


# ----------------------------------------------------------------- checks
def check_partition(idx, client_keys, train_keys, min_per_client, min_attack):
    """Raise CheckError on any violation. Returns dict of results."""
    res = {}
    allk = np.concatenate(client_keys)
    res["total_assigned"] = int(len(allk))
    res["train_rows"] = int(len(train_keys))
    if len(allk) != len(train_keys):
        raise CheckError(f"assigned {len(allk)} != train rows {len(train_keys)}")
    su = np.sort(allk)
    if (su[1:] == su[:-1]).any():
        raise CheckError("duplicate observation across/within clients")
    res["pairwise_disjoint"] = True
    if not np.array_equal(su, np.sort(train_keys)):
        raise CheckError("union of clients != train set")
    res["union_equals_train"] = True
    other = ~(idx["split"] == 0)
    okeys = np.sort(make_keys(idx["src"][other], idx["line"][other]))
    pos = np.searchsorted(okeys, su)
    pos[pos == len(okeys)] = len(okeys) - 1
    leak = int((okeys[pos] == su).sum())
    if leak:
        raise CheckError(f"{leak} client rows belong to val/test/purged/excluded")
    res["rows_in_non_train_splits"] = 0
    return res


def membership_hash(keys: np.ndarray) -> str:
    return hashlib.sha256(np.sort(keys).astype("<i8").tobytes()).hexdigest()


def tv_to_global(counts: np.ndarray) -> list[float]:
    g = counts.sum(0) / counts.sum()
    out = []
    for row in counts:
        p = row / row.sum() if row.sum() else g
        out.append(float(0.5 * np.abs(p - g).sum()))
    return out


# ------------------------------------------------------------------- main
def run(index_path, out_dir, mode, k, alpha=None, seed=42,
        min_per_client=10_000, min_attack=1_000, dry_run=False, source_names=None,
        normal_split="dirichlet", summary_dir=None):
    idx = load_index(index_path)
    train = idx["split"] == 0
    n_train = int(train.sum())
    if n_train == 0:
        raise PartitionError("index has no rows with split == 'train'")
    validate_args(mode, k, alpha, seed, min_per_client, min_attack, n_train, normal_split)

    src, line = idx["src"][train], idx["line"][train]
    cls, lab = idx["cls"][train], idx["label"][train]
    keys = make_keys(src, line)
    rng = np.random.default_rng(seed)
    extra = {}
    if mode == "iid":
        assign = _assign_iid(cls, k, rng)
    elif mode == "label":
        assign, tries = _assign_label(cls, lab, k, alpha, rng, min_per_client, min_attack,
                                      normal_split=normal_split)
        extra["dirichlet_draw_attempts"] = tries
    else:
        assign, offs = _assign_time(src, k, rng)
        extra["source_block_offsets"] = offs

    client_keys = [np.sort(keys[assign == j]) for j in range(k)]
    sizes = np.array([len(c) for c in client_keys])
    atk = np.array([int((lab[assign == j] == 1).sum()) for j in range(k)])
    if sizes.min() < min_per_client or (mode == "label" and atk.min() < min_attack):
        raise CheckError(f"client too small: sizes={sizes.tolist()} attack={atk.tolist()}")
    checks = check_partition(idx, client_keys, keys, min_per_client, min_attack)

    counts = np.zeros((k, len(CLASSES)), np.int64)
    for j in range(k):
        counts[j] = np.bincount(cls[assign == j], minlength=len(CLASSES))
    per_source = {}
    for j in range(k):
        per_source[j] = {int(s): int(((assign == j) & (src == s)).sum()) for s in np.unique(src)}
    tv = tv_to_global(counts)

    tag = {"iid": f"iid_K{k}_seed{seed}", "time": f"time_K{k}_seed{seed}",
           "label": f"label_K{k}_a{alpha}{'_nsiid' if normal_split == 'iid' else ''}_seed{seed}"}[mode]
    pmap = {
        "tool": "partition_data.py", "tool_version": __version__,
        "scenario": tag, "mode": mode, "num_clients": k, "alpha": alpha, "seed": seed,
        "rng": f"numpy.random.default_rng (PCG64), numpy {np.__version__}, python {platform.python_version()}",
        "normal_split": normal_split if mode == "label" else None,
        "min_per_client": min_per_client, "min_attack_per_client": min_attack,
        "input_index": str(index_path), "input_index_fingerprint_sha256": index_fingerprint(idx),
        "train_rows": n_train, "classes": CLASSES, "sources": source_names,
        "assumptions": {
            "client_definition": "simulated experiment id (DEC-004 PENDING); no source file is an official client",
            "task_target": "both binary label and 5-class attack_type kept (DEC-003 PENDING)",
            "shared_tail": "excluded upstream (DEC-002 provisional)",
            "split": "purged temporal 70/15/15, gap 1% (DEC-008 provisional)",
        },
        "extra": extra, "checks": checks,
        "clients": [{
            "client_id": f"{mode}-{j + 1:02d}", "file": f"client_{j}.npy",
            "rows": int(sizes[j]), "attack_rows": int(atk[j]),
            "attack_ratio": round(float(atk[j] / sizes[j]), 6),
            "rows_by_class": {c: int(counts[j, i]) for i, c in enumerate(CLASSES)},
            "rows_by_source_id": per_source[j],
            "tv_distance_to_global": round(tv[j], 6),
            "membership_hash_sha256": membership_hash(client_keys[j]),
        } for j in range(k)],
        "mean_tv_distance_to_global": round(float(np.mean(tv)), 6),
        "train_membership_hash_sha256": membership_hash(keys),
        "key_encoding": "int64 = (source_id << 32) | source_line (0-based); source_id order in 'sources'",
    }
    LOG.info("%s: sizes=%s attack=%s mean_TV=%.4f checks=OK", tag, sizes.tolist(),
             atk.tolist(), pmap["mean_tv_distance_to_global"])
    if dry_run:
        return pmap
    out = Path(out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for j, ck in enumerate(client_keys):
        f = out / f"client_{j}.npy"
        np.save(f, ck)
        sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}")
    (out / "checksums.sha256").write_text("\n".join(sums) + "\n")
    (out / "partition_map.json").write_text(json.dumps(pmap, indent=2))
    with open(out / "partition_stats.csv", "w") as fh:
        fh.write("scenario,client_id,rows,attack_rows,attack_ratio,tv_to_global," + ",".join(CLASSES) + "\n")
        for c in pmap["clients"]:
            fh.write(f"{tag},{c['client_id']},{c['rows']},{c['attack_rows']},{c['attack_ratio']},"
                     f"{c['tv_distance_to_global']}," + ",".join(str(c['rows_by_class'][x]) for x in CLASSES) + "\n")
    if summary_dir:                       # light, git-friendly copy (no .npy)
        sd = Path(summary_dir) / tag
        sd.mkdir(parents=True, exist_ok=True)
        for f in ("partition_map.json", "partition_stats.csv", "checksums.sha256"):
            (sd / f).write_bytes((out / f).read_bytes())
    return pmap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", type=Path, default=Path("data/partitions/_cache/index.npz"))
    ap.add_argument("--output", type=Path, default=Path("data/partitions/v1"))
    ap.add_argument("--mode", default=None, help=f"one of {MODES}")
    ap.add_argument("--num_clients", "--num-clients", dest="k", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--normal-split", choices=("dirichlet", "iid"), default="dirichlet",
                    help="mode label: split normal class by Dirichlet or equally (keeps client sizes balanced)")
    ap.add_argument("--min-per-client", type=int, default=10_000)
    ap.add_argument("--min-attack", type=int, default=1_000)
    ap.add_argument("--config", type=Path, help="JSON config with 'scenarios'; runs all of them")
    ap.add_argument("--summary-dir", type=Path, default=None,
                    help="also copy partition_map.json/stats/checksums here (commit this, not the .npy)")
    ap.add_argument("--dry-run", action="store_true", help="compute + check, write nothing")
    ap.add_argument("--log-file", type=Path)
    a = ap.parse_args(argv)
    handlers = [logging.StreamHandler()]
    if a.log_file:
        a.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(a.log_file))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        meta_p = a.index.with_suffix(".meta.json")
        names = json.loads(meta_p.read_text()).get("sources_order") if meta_p.is_file() else None
        if a.config:
            try:
                cfg = json.loads(a.config.read_text())
                scen = cfg["scenarios"]
            except Exception as e:
                raise PartitionError(f"bad config {a.config}: {e}") from e
            common = {kk: cfg.get(kk) for kk in ("seed", "min_per_client", "min_attack") if kk in cfg}
            for s in scen:
                run(a.index, a.output, s["mode"], s.get("num_clients", cfg.get("num_clients", 5)),
                    s.get("alpha"), s.get("seed", common.get("seed", 42)),
                    common.get("min_per_client", a.min_per_client),
                    common.get("min_attack", a.min_attack), a.dry_run, names,
                    s.get("normal_split", "dirichlet"), a.summary_dir)
        else:
            if not a.mode:
                raise PartitionError("--mode is required (or use --config)")
            run(a.index, a.output, a.mode, a.k, a.alpha if a.mode == "label" else None,
                a.seed, a.min_per_client, a.min_attack, a.dry_run, names, a.normal_split,
                a.summary_dir)
    except PartitionError as e:
        LOG.error("INVALID INPUT: %s", e); return 2
    except CheckError as e:
        LOG.error("CHECK FAILED: %s", e); return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
