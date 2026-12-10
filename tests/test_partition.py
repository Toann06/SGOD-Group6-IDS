"""Tests for src/partition/partition_data.py (SGOD-P2-W04-B1). Run: pytest -v tests/test_partition.py"""
import hashlib, json
from pathlib import Path
import numpy as np
import pytest

from src.partition import partition_data as pd_
from src.partition.partition_data import PartitionError, CheckError

REAL_INDEX = Path("data/partitions/_cache/index.npz")


def make_index(tmp_path, n_per_source=6000, seed=0, name="idx.npz", with_nontrain=True):
    """Synthetic index: 5 sources, ~12% attacks, splits 70/10/10/5/5, time order == line order."""
    rng = np.random.default_rng(seed)
    parts = {k: [] for k in ("src", "line", "label", "cls", "split")}
    for sid in range(5):
        n = n_per_source
        line = np.arange(n, dtype=np.int32)
        label = np.zeros(n, np.uint8)
        if sid < 4:
            label[rng.random(n) < 0.12] = 1
        cls = np.where(label == 1, sid + 1 if sid < 4 else 0, 0).astype(np.uint8)
        split = np.zeros(n, np.uint8)
        if with_nontrain:
            b = np.cumsum([0.70, 0.10, 0.10, 0.05, 0.05]) * n
            split = np.searchsorted(b, np.arange(n), side="right").clip(0, 4).astype(np.uint8)
        parts["src"].append(np.full(n, sid, np.uint8)); parts["line"].append(line)
        parts["label"].append(label); parts["cls"].append(cls); parts["split"].append(split)
    arrs = {k: np.concatenate(v) for k, v in parts.items()}
    p = tmp_path / name
    np.savez_compressed(p, **arrs)
    return p, arrs


def run(p, tmp_path, mode="iid", k=4, alpha=None, seed=42, **kw):
    kw.setdefault("min_per_client", 100); kw.setdefault("min_attack", 10)
    return pd_.run(p, tmp_path / "out", mode, k, alpha, seed, **kw)


def load_clients(tmp_path, pmap):
    d = tmp_path / "out" / pmap["scenario"]
    return [np.load(d / c["file"]) for c in pmap["clients"]]


# ------------------------------------------------------------ success paths
@pytest.mark.parametrize("mode,alpha", [("iid", None), ("label", 0.5), ("time", None)])
def test_cover_train_exactly_and_disjoint(tmp_path, mode, alpha):
    p, a = make_index(tmp_path)
    pm = run(p, tmp_path, mode, 4, alpha)
    cl = load_clients(tmp_path, pm)
    allk = np.concatenate(cl)
    train = a["split"] == 0
    tk = pd_.make_keys(a["src"][train], a["line"][train])
    assert len(allk) == len(np.unique(allk)) == train.sum()
    assert np.array_equal(np.sort(allk), np.sort(tk))
    assert pm["checks"]["pairwise_disjoint"] and pm["checks"]["rows_in_non_train_splits"] == 0


@pytest.mark.parametrize("mode,alpha", [("iid", None), ("label", 0.5), ("time", None)])
def test_no_val_test_rows_leak(tmp_path, mode, alpha):
    p, a = make_index(tmp_path)
    pm = run(p, tmp_path, mode, 4, alpha)
    allk = np.concatenate(load_clients(tmp_path, pm))
    other = a["split"] != 0
    ok = pd_.make_keys(a["src"][other], a["line"][other])
    assert not np.isin(allk, ok).any()


def test_iid_balanced_per_class(tmp_path):
    p, a = make_index(tmp_path)
    pm = run(p, tmp_path, "iid", 4)
    for cname in pm["classes"]:
        counts = [c["rows_by_class"][cname] for c in pm["clients"]]
        assert max(counts) - min(counts) <= 1
    assert pm["mean_tv_distance_to_global"] < 0.001


def test_label_skew_greater_than_iid_and_monotonic_in_alpha(tmp_path):
    p, _ = make_index(tmp_path)
    tv = {al: np.mean([run(p, tmp_path, "label", 4, al, seed=s, min_per_client=1, min_attack=1)
                       ["mean_tv_distance_to_global"] for s in range(6)]) for al in (0.1, 1.0, 10.0)}
    assert tv[0.1] > tv[1.0] > tv[10.0] > run(p, tmp_path, "iid", 4)["mean_tv_distance_to_global"]


def test_label_min_constraints_respected(tmp_path):
    p, _ = make_index(tmp_path)
    pm = run(p, tmp_path, "label", 5, 0.3, min_per_client=500, min_attack=50)
    assert min(c["rows"] for c in pm["clients"]) >= 500
    assert min(c["attack_rows"] for c in pm["clients"]) >= 50


def test_normal_split_iid_balances_normal(tmp_path):
    p, _ = make_index(tmp_path)
    pm = run(p, tmp_path, "label", 4, 0.1, normal_split="iid", min_per_client=1, min_attack=1)
    n = [c["rows_by_class"]["normal"] for c in pm["clients"]]
    assert max(n) - min(n) <= 1 and "_nsiid" in pm["scenario"]


def test_time_mode_contiguous_windows_per_source(tmp_path):
    p, a = make_index(tmp_path)
    pm = run(p, tmp_path, "time", 4)
    for cl in load_clients(tmp_path, pm):
        for sid in range(5):
            lines = np.sort(cl[(cl >> 32) == sid] & 0xFFFFFFFF)
            assert lines.size and (np.diff(lines) == 1).all(), "window must be one contiguous run"


def test_deterministic_same_seed_and_differs_across_seeds(tmp_path):
    p, _ = make_index(tmp_path)
    h1 = [c["membership_hash_sha256"] for c in run(p, tmp_path, "label", 4, 0.5, seed=7)["clients"]]
    h2 = [c["membership_hash_sha256"] for c in run(p, tmp_path, "label", 4, 0.5, seed=7)["clients"]]
    h3 = [c["membership_hash_sha256"] for c in run(p, tmp_path, "label", 4, 0.5, seed=8)["clients"]]
    assert h1 == h2 and h1 != h3


def test_output_files_and_checksums(tmp_path):
    p, _ = make_index(tmp_path)
    pm = run(p, tmp_path, "iid", 3)
    d = tmp_path / "out" / pm["scenario"]
    for f in ("partition_map.json", "partition_stats.csv", "checksums.sha256", "client_0.npy", "client_2.npy"):
        assert (d / f).is_file()
    for line in (d / "checksums.sha256").read_text().strip().splitlines():
        h, name = line.split("  ")
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h
    m = json.loads((d / "partition_map.json").read_text())
    assert m["assumptions"]["client_definition"].startswith("simulated")
    assert m["train_rows"] == sum(c["rows"] for c in m["clients"])


def test_summary_dir_has_only_light_files(tmp_path):
    p, _ = make_index(tmp_path)
    pm = run(p, tmp_path, "iid", 3, summary_dir=tmp_path / "sum")
    names = sorted(f.name for f in (tmp_path / "sum" / pm["scenario"]).iterdir())
    assert names == ["checksums.sha256", "partition_map.json", "partition_stats.csv"]


def test_dry_run_writes_nothing(tmp_path):
    p, _ = make_index(tmp_path)
    run(p, tmp_path, "iid", 3, dry_run=True)
    assert not (tmp_path / "out").exists()


def test_cli_exit_codes_ok(tmp_path):
    p, _ = make_index(tmp_path)
    assert pd_.main(["--index", str(p), "--output", str(tmp_path / "o"), "--mode", "iid",
                     "--num_clients", "3", "--min-per-client", "10", "--min-attack", "1"]) == 0


# ------------------------------------------------------- bad input / format
@pytest.mark.parametrize("k", [0, 1, -3, 2.5, True, None])
def test_bad_num_clients(tmp_path, k):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError):
        run(p, tmp_path, "iid", k)


def test_k_larger_than_train_rows(tmp_path):
    p, _ = make_index(tmp_path, n_per_source=5)
    with pytest.raises(PartitionError):
        run(p, tmp_path, "iid", 10_000)


@pytest.mark.parametrize("mode", ["", "IID", "dirichlet", None])
def test_unknown_mode(tmp_path, mode):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError):
        run(p, tmp_path, mode)


@pytest.mark.parametrize("alpha", [0, -1.0, float("nan"), float("inf"), None])
def test_bad_alpha(tmp_path, alpha):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError):
        run(p, tmp_path, "label", 4, alpha)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_bad_seed(tmp_path, seed):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError):
        run(p, tmp_path, "iid", 4, seed=seed)


def test_bad_normal_split(tmp_path):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError):
        run(p, tmp_path, "label", 4, 0.5, normal_split="weird")


def test_missing_index_file(tmp_path):
    with pytest.raises(PartitionError):
        run(tmp_path / "nope.npz", tmp_path)


def test_corrupt_index_file(tmp_path):
    bad = tmp_path / "bad.npz"; bad.write_bytes(b"not a zip at all")
    with pytest.raises(PartitionError):
        run(bad, tmp_path)


def test_index_missing_columns(tmp_path):
    _, a = make_index(tmp_path)
    a.pop("label"); a.pop("cls")
    bad = tmp_path / "miss.npz"; np.savez(bad, **a)
    with pytest.raises(PartitionError, match="missing"):
        run(bad, tmp_path)


def test_index_unequal_lengths(tmp_path):
    _, a = make_index(tmp_path)
    a["label"] = a["label"][:-1]
    bad = tmp_path / "len.npz"; np.savez(bad, **a)
    with pytest.raises(PartitionError, match="different lengths"):
        run(bad, tmp_path)


def test_index_empty_and_no_train_rows(tmp_path):
    empty = tmp_path / "e.npz"
    np.savez(empty, **{k: np.array([], np.uint8) for k in pd_.REQUIRED})
    with pytest.raises(PartitionError):
        run(empty, tmp_path)
    _, a = make_index(tmp_path)
    a["split"] = np.full_like(a["split"], 1)           # everything 'val'
    nt = tmp_path / "nt.npz"; np.savez(nt, **a)
    with pytest.raises(PartitionError, match="no rows with split"):
        run(nt, tmp_path)


def test_index_unknown_split_code(tmp_path):
    _, a = make_index(tmp_path)
    a["split"][0] = 9
    bad = tmp_path / "code.npz"; np.savez(bad, **a)
    with pytest.raises(PartitionError):
        run(bad, tmp_path)


def test_infeasible_minimums_raise(tmp_path):
    p, _ = make_index(tmp_path)
    with pytest.raises(PartitionError, match="no Dirichlet draw"):
        run(p, tmp_path, "label", 4, 0.01, min_per_client=10**7, min_attack=1)


def test_cli_returns_2_on_bad_input(tmp_path):
    p, _ = make_index(tmp_path)
    base = ["--index", str(p), "--output", str(tmp_path / "o")]
    assert pd_.main(base + ["--mode", "bogus"]) == 2
    assert pd_.main(base + ["--mode", "iid", "--num_clients", "0"]) == 2
    assert pd_.main(base) == 2                                    # no mode
    assert pd_.main(["--index", str(tmp_path / "x.npz"), "--mode", "iid"]) == 2
    cfg = tmp_path / "c.json"; cfg.write_text("{ not json")
    assert pd_.main(base + ["--config", str(cfg)]) == 2


# --------------------------------------------- integrity checker catches bugs
def test_check_detects_duplicate_and_val_leak(tmp_path):
    p, a = make_index(tmp_path)
    idx = pd_.load_index(p)
    tr = idx["split"] == 0
    tk = pd_.make_keys(idx["src"][tr], idx["line"][tr])
    half = len(tk) // 2
    good = [tk[:half], tk[half:]]
    assert pd_.check_partition(idx, good, tk, 1, 1)["pairwise_disjoint"]
    with pytest.raises(CheckError):                                  # duplicate row
        pd_.check_partition(idx, [tk[:half], tk[half - 1:]], tk, 1, 1)
    vk = pd_.make_keys(idx["src"][idx["split"] == 1][:1], idx["line"][idx["split"] == 1][:1])
    with pytest.raises(CheckError):                                  # val row swapped in
        pd_.check_partition(idx, [tk[:half], np.concatenate([tk[half + 1:], vk, tk[:1]])], tk, 1, 1)
    with pytest.raises(CheckError):                                  # missing rows
        pd_.check_partition(idx, [tk[:half], tk[half + 1:]], tk, 1, 1)


# -------------------------------------------- real data (skipped if no cache)
@pytest.mark.skipif(not REAL_INDEX.is_file(), reason="real index cache not built")
def test_real_index_matches_upstream_counts():
    idx = pd_.load_index(REAL_INDEX)
    assert len(idx["src"]) == 17_558_346                    # W03-B2 preprocess_summary 'written'
    assert int((idx["label"] == 1).sum()) == 587521 + 491847 + 597252 + 654897   # b3 label_distribution
    assert int(((idx["split"] == 4)).sum()) == 4 * 891_068  # excluded shared tail (4 CSVs)


def test_client_io_roundtrip(tmp_path):
    from src.partition import client_io
    p, a = make_index(tmp_path)
    pm = run(p, tmp_path, "iid", 3)
    d = tmp_path / "out" / pm["scenario"]
    keys = client_io.load_client_keys(d, 1)
    sid, ln = client_io.decode_keys(keys)
    train = {(int(s), int(l)) for s, l, sp in zip(a["src"], a["line"], a["split"]) if sp == 0}
    assert {(int(s), int(l)) for s, l in zip(sid, ln)} <= train
    assert len(keys) == pm["clients"][1]["rows"]
    with pytest.raises(IndexError):
        client_io.load_client_keys(d, 3)
