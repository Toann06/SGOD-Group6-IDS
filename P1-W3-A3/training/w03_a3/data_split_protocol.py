"""Split protocol (Purged Temporal Split + Stratified Group Split) & FL Client Allocation (W03 A3)."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

try:
    from .config_loader import load_experiment_config
except ImportError:
    from config_loader import load_experiment_config


def purged_temporal_split(
    records: Sequence[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_gap_frac: float = 0.01,
    shared_tail_policy: str = "exclude",
    min_window_seconds: float = 1.0,
) -> dict[str, Any]:
    """Chronologically split CAN records per source_file with purge buffers and shared-tail control.

    Each record requires: `timestamp` (float >= 0), `source_file` (str), `source_line` (int),
    `label` (int). Optional: `is_shared_tail` (bool, default False).

    Implements the A2/B2/A3 W03 Purged Temporal Split contract:
    - Handles `shared_tail_policy` in {"exclude", "isolate", "keep"}.
    - Emits explicit K2 warning if `shared_tail_policy == "keep"` is used with temporal split.
    - Guarantees zero `(source_file, source_line)` overlap and strict temporal monotonicity
      `max_ts(train) < min_ts(val) <= max_ts(val) < min_ts(test)` per source_file.
    """
    if not records:
        raise ValueError("records must not be empty")
    if not all(math.isfinite(r) and 0 < r < 1 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Each split ratio must be finite and in (0, 1)")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if not math.isfinite(purge_gap_frac) or not 0.0 <= purge_gap_frac < 0.25:
        raise ValueError("purge_gap_frac must be in [0.0, 0.25)")
    if shared_tail_policy not in ("exclude", "isolate", "keep"):
        raise ValueError(f"Unknown shared_tail_policy: {shared_tail_policy!r}")

    warnings_list: list[str] = []
    if shared_tail_policy == "keep":
        warnings_list.append(
            "K2_WARNING: shared_tail_policy='keep' with temporal split can push all attacks into Train, "
            "leaving 0.00% attacks in Test and empty Validation on HCRL CSVs (B1 W03 finding K2)."
        )

    # Check unique observation identities globally
    seen_obs: set[tuple[str, int]] = set()
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    isolated_tail: list[dict[str, Any]] = []
    excluded_tail_count = 0

    for idx, rec in enumerate(records):
        for req in ("timestamp", "source_file", "source_line", "label"):
            if req not in rec:
                raise ValueError(f"Record {idx} missing required field: {req}")
        ts = float(rec["timestamp"])
        if not math.isfinite(ts) or ts < 0:
            raise ValueError(f"Invalid timestamp at record {idx}: {rec['timestamp']!r}")
        obs_key = (str(rec["source_file"]), int(rec["source_line"]))
        if obs_key in seen_obs:
            raise ValueError(f"Duplicate observation identity (source_file, source_line): {obs_key}")
        seen_obs.add(obs_key)

        is_tail = bool(rec.get("is_shared_tail", False))
        if is_tail:
            if shared_tail_policy == "exclude":
                excluded_tail_count += 1
                continue
            if shared_tail_policy == "isolate":
                isolated_tail.append(rec)
                continue
        by_source[str(rec["source_file"])].append(rec)

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
        "purged": [],
        "shared_tail_isolated": isolated_tail,
    }
    per_source_audit: dict[str, dict[str, Any]] = {}

    for src_name in sorted(by_source):
        rows = sorted(by_source[src_name], key=lambda r: (float(r["timestamp"]), int(r["source_line"])))
        t_min = float(rows[0]["timestamp"])
        t_max = float(rows[-1]["timestamp"])
        span = t_max - t_min
        if span <= 0:
            raise ValueError(f"Source {src_name!r} has non-positive timestamp span")

        half_gap = 0.5 * purge_gap_frac * span
        cut1 = t_min + train_ratio * span
        cut2 = t_min + (train_ratio + val_ratio) * span

        s_train: list[dict[str, Any]] = []
        s_val: list[dict[str, Any]] = []
        s_test: list[dict[str, Any]] = []
        s_purged: list[dict[str, Any]] = []

        for r in rows:
            ts = float(r["timestamp"])
            if ts < cut1 - half_gap:
                s_train.append(r)
            elif ts <= cut1 + half_gap:
                s_purged.append(r)
            elif ts < cut2 - half_gap:
                s_val.append(r)
            elif ts <= cut2 + half_gap:
                s_purged.append(r)
            else:
                s_test.append(r)

        gap_tv = (
            float(s_val[0]["timestamp"]) - float(s_train[-1]["timestamp"])
            if s_train and s_val
            else None
        )
        gap_vt = (
            float(s_test[0]["timestamp"]) - float(s_val[-1]["timestamp"])
            if s_val and s_test
            else None
        )
        temporal_ok = True
        if gap_tv is not None and gap_tv <= 0:
            temporal_ok = False
        if gap_vt is not None and gap_vt <= 0:
            temporal_ok = False

        min_observed_gap = min(
            [g for g in (gap_tv, gap_vt) if g is not None],
            default=0.0,
        )
        purge_covers_window = (
            bool(s_train and s_val and s_test) and min_observed_gap >= min_window_seconds
        )

        per_source_audit[src_name] = {
            "total_after_tail_policy": len(rows),
            "train_count": len(s_train),
            "validation_count": len(s_val),
            "test_count": len(s_test),
            "purged_count": len(s_purged),
            "gap_train_val_sec": gap_tv,
            "gap_val_test_sec": gap_vt,
            "temporal_order_ok": temporal_ok,
            "purge_covers_min_window": purge_covers_window,
            "test_attack_count": sum(1 for r in s_test if int(r["label"]) != 0),
        }

        splits["train"].extend(s_train)
        splits["validation"].extend(s_val)
        splits["test"].extend(s_test)
        splits["purged"].extend(s_purged)

    # Cross-split observation identity leakage verification
    train_obs = {(str(r["source_file"]), int(r["source_line"])) for r in splits["train"]}
    val_obs = {(str(r["source_file"]), int(r["source_line"])) for r in splits["validation"]}
    test_obs = {(str(r["source_file"]), int(r["source_line"])) for r in splits["test"]}
    overlap_count = len(train_obs & val_obs) + len(train_obs & test_obs) + len(val_obs & test_obs)
    if overlap_count != 0:
        raise AssertionError("Observation identity leakage across temporal splits")

    return {
        "method": "purged_temporal_split",
        "shared_tail_policy": shared_tail_policy,
        "excluded_shared_tail_count": excluded_tail_count,
        "isolated_shared_tail_count": len(isolated_tail),
        "purge_gap_frac": purge_gap_frac,
        "min_window_seconds": min_window_seconds,
        "counts": {k: len(v) for k, v in splits.items()},
        "observation_overlap_count": overlap_count,
        "all_sources_temporal_order_ok": all(a["temporal_order_ok"] for a in per_source_audit.values()),
        "all_sources_purge_covers_window": all(a["purge_covers_min_window"] for a in per_source_audit.values()),
        "warnings": warnings_list,
        "per_source_audit": per_source_audit,
        "splits": splits,
    }


def stratified_group_split(
    group_labels: dict[Any, int],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Any]]:
    """Split independent groups into train/validation/test with per-class stratification."""
    if not all(math.isfinite(r) and 0 < r < 1 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Each split ratio must be finite and in (0, 1)")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if not group_labels:
        raise ValueError("group_labels must not be empty")

    rng = random.Random(seed)
    by_class: dict[int, list[Any]] = defaultdict(list)
    for gid, label in group_labels.items():
        by_class[label].append(gid)

    splits: dict[str, list[Any]] = {"train": [], "validation": [], "test": []}
    for label in sorted(by_class):
        ids = sorted(by_class[label])
        rng.shuffle(ids)
        n = len(ids)
        if n >= 3:
            n_val = max(1, round(n * val_ratio))
            n_test = max(1, round(n * test_ratio))
            while n_val + n_test >= n:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
            n_train = n - n_val - n_test
        else:
            n_train = n
            n_val = 0
            n_test = 0

        splits["train"].extend(ids[:n_train])
        splits["validation"].extend(ids[n_train : n_train + n_val])
        splits["test"].extend(ids[n_train + n_val :])

    for key in splits:
        rng.shuffle(splits[key])
    validate_splits(splits, group_labels)
    return splits


def validate_splits(
    splits: dict[str, list[Any]], group_labels: dict[Any, int]
) -> dict[str, Any]:
    """Verify disjoint splits, full group coverage, and class coverage in val/test."""
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split names")
    for name, ids in splits.items():
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty split or duplicate group IDs: {name}")
    train_set = set(splits["train"])
    val_set = set(splits["validation"])
    test_set = set(splits["test"])

    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Data leakage detected: splits share group IDs")

    all_ids = train_set | val_set | test_set
    if all_ids != set(group_labels.keys()):
        raise ValueError("Split groups do not match input group_labels")

    expected_classes = set(group_labels.values())
    missing_by_split = {}
    for split_name, ids in splits.items():
        present = {group_labels[gid] for gid in ids}
        missing = sorted(expected_classes - present)
        missing_by_split[split_name] = missing

    return {"valid": True, "missing_classes": missing_by_split}


def check_cross_split_duplicate_rate(
    train_vectors: list[tuple[Any, ...]], eval_vectors: list[tuple[Any, ...]]
) -> dict[str, Any]:
    """Measure exact feature-row overlap rate between train and an evaluation split."""
    if not eval_vectors:
        return {"overlap_count": 0, "eval_total": 0, "overlap_rate": 0.0}
    train_unique = set(train_vectors)
    overlap_count = sum(1 for row in eval_vectors if row in train_unique)
    return {
        "overlap_count": overlap_count,
        "eval_total": len(eval_vectors),
        "overlap_rate": overlap_count / len(eval_vectors),
    }


def _sample_dirichlet(alpha: float, k: int, rng: random.Random) -> list[float]:
    gammas = [rng.gammavariate(alpha, 1.0) for _ in range(k)]
    total = sum(gammas)
    if total <= 0:
        return [1.0 / k] * k
    return [g / total for g in gammas]


def allocate_clients(
    train_group_ids: list[Any],
    group_labels: dict[Any, int],
    num_clients: int = 5,
    mode: str = "iid",
    dirichlet_alpha: float = 0.5,
    seed: int = 42,
    group_size: dict[Any, int] | None = None,
    min_samples_per_client: int = 1,
) -> list[list[Any]]:
    """Allocate train groups across clients under IID, label-shard, or Dirichlet Non-IID."""
    if len(train_group_ids) != len(set(train_group_ids)):
        raise ValueError("Duplicate train group IDs")
    if num_clients < 2:
        raise ValueError("num_clients must be >= 2")
    if len(train_group_ids) < num_clients:
        raise ValueError("Not enough train groups for all clients")

    sizes = group_size if group_size is not None else {g: 1 for g in train_group_ids}
    if any(type(sizes.get(g)) is not int or sizes[g] < 1 for g in train_group_ids):
        raise ValueError("Invalid group size")
    if type(min_samples_per_client) is not int or min_samples_per_client < 1:
        raise ValueError("Invalid minimum samples")
    rng = random.Random(seed)
    clients: list[list[Any]] = [[] for _ in range(num_clients)]

    if mode == "iid":
        by_class: dict[int, list[Any]] = defaultdict(list)
        for gid in train_group_ids:
            by_class[group_labels[gid]].append(gid)
        for label in sorted(by_class):
            ids = list(by_class[label])
            rng.shuffle(ids)
            for gid in ids:
                cid = min(
                    range(num_clients),
                    key=lambda i: (
                        sum(sizes[g] for g in clients[i] if group_labels[g] == label),
                        sum(sizes[g] for g in clients[i]),
                        i,
                    ),
                )
                clients[cid].append(gid)
    elif mode == "non_iid_shard":
        sorted_ids = sorted(train_group_ids, key=lambda gid: (group_labels[gid], gid))
        for idx in range(num_clients):
            start = idx * len(sorted_ids) // num_clients
            end = (idx + 1) * len(sorted_ids) // num_clients
            clients[idx] = sorted_ids[start:end]
    elif mode == "non_iid_dirichlet":
        if not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be > 0")
        by_class = defaultdict(list)
        for gid in train_group_ids:
            by_class[group_labels[gid]].append(gid)

        remaining: dict[int, list[Any]] = {}
        pool = list(train_group_ids)
        rng.shuffle(pool)
        reserved = set(pool[:num_clients])
        for idx, gid in enumerate(pool[:num_clients]):
            clients[idx].append(gid)

        for label, ids in by_class.items():
            left = [gid for gid in ids if gid not in reserved]
            rng.shuffle(left)
            remaining[label] = left

        for label in sorted(remaining):
            ids = remaining[label]
            if not ids:
                continue
            probs = _sample_dirichlet(dirichlet_alpha, num_clients, rng)
            counts = [int(p * len(ids)) for p in probs]
            remainder = len(ids) - sum(counts)
            order = sorted(range(num_clients), key=lambda i: probs[i], reverse=True)
            for i in range(remainder):
                counts[order[i]] += 1
            pos = 0
            for cid, cnt in enumerate(counts):
                clients[cid].extend(ids[pos : pos + cnt])
                pos += cnt
    else:
        raise ValueError(f"Unknown allocation mode: {mode}")

    if any(sum(sizes[g] for g in c) < min_samples_per_client for c in clients):
        raise ValueError("Minimum sample count not met; revise allocation or seed")
    assigned = [gid for client_ids in clients for gid in client_ids]
    if sorted(assigned) != sorted(train_group_ids):
        raise AssertionError("Client allocation does not partition train_group_ids")
    return clients


def client_class_histogram(
    clients: list[list[Any]],
    group_labels: dict[Any, int],
    num_classes: int,
    group_size: dict[Any, int] | None = None,
) -> list[dict[int, int]]:
    """Compute per-client class counts for verifying IID vs Non-IID distribution."""
    histograms = []
    for client_ids in clients:
        counts = {c: 0 for c in range(num_classes)}
        for gid in client_ids:
            counts[group_labels[gid]] += 1 if group_size is None else group_size[gid]
        histograms.append(counts)
    return histograms


def validate_sample_ids(splits: dict[str, list[Any]], group_samples: dict[Any, list[Any]]) -> bool:
    """Check unique source sample IDs within and across group splits."""
    seen: set[Any] = set()
    for name, groups in splits.items():
        ids = [sid for g in groups for sid in group_samples[g]]
        if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"Sample ID leakage or empty split: {name}")
        seen.update(ids)
    return True


def build_synthetic_hcrl_stream(n_per_source: int = 200, n_tail: int = 40) -> list[dict[str, Any]]:
    """Build deterministic synthetic 4-source HCRL-like chronological stream with shared tail."""
    sources = [
        ("DoS_dataset.csv", 1),
        ("Fuzzy_dataset.csv", 2),
        ("gear_dataset.csv", 3),
        ("RPM_dataset.csv", 4),
    ]
    records: list[dict[str, Any]] = []
    base_ts = 1478198000.0
    for s_idx, (fname, atk_cls) in enumerate(sources):
        src_start = base_ts + s_idx * 1000.0
        for i in range(n_per_source):
            is_attack = (i % 5 == 0)
            records.append({
                "timestamp": round(src_start + i * 2.0, 6),
                "source_file": fname,
                "source_line": i + 1,
                "label": atk_cls if is_attack else 0,
                "binary_label": 1 if is_attack else 0,
                "label_provenance": "observed_flag",
                "is_shared_tail": False,
            })
        # Append identical shared tail after a 600s gap
        tail_start = src_start + n_per_source * 2.0 + 600.0
        for j in range(n_tail):
            records.append({
                "timestamp": round(tail_start + j * 1.0, 6),
                "source_file": fname,
                "source_line": n_per_source + j + 1,
                "label": 0,
                "binary_label": 0,
                "label_provenance": "observed_flag",
                "is_shared_tail": True,
            })
    return records


def run_demo(output_path: Path | None = None) -> dict[str, Any]:
    """Run reproducible W03 Purged Temporal Split + Client Allocation smoke demonstration."""
    cfg = load_experiment_config()
    sp_cfg = cfg["split"]
    records = build_synthetic_hcrl_stream(n_per_source=200, n_tail=40)
    res_exclude = purged_temporal_split(
        records,
        train_ratio=sp_cfg["train"],
        val_ratio=sp_cfg["validation"],
        test_ratio=sp_cfg["test"],
        purge_gap_frac=sp_cfg["purge_gap_frac"],
        shared_tail_policy="exclude",
        min_window_seconds=sp_cfg["min_window_seconds"],
    )
    res_keep = purged_temporal_split(
        records,
        train_ratio=sp_cfg["train"],
        val_ratio=sp_cfg["validation"],
        test_ratio=sp_cfg["test"],
        purge_gap_frac=sp_cfg["purge_gap_frac"],
        shared_tail_policy="keep",
        min_window_seconds=sp_cfg["min_window_seconds"],
    )

    # Partition train split ONLY into K=5 clients via contiguous group blocks
    train_rows = res_exclude["splits"]["train"]
    block_size = 10
    group_labels: dict[str, int] = {}
    group_sizes: dict[str, int] = {}
    for b_idx in range(0, len(train_rows), block_size):
        chunk = train_rows[b_idx : b_idx + block_size]
        gid = f"blk_{b_idx // block_size:04d}"
        # Dominant attack class if any, else 0
        non_zero = [int(r["label"]) for r in chunk if int(r["label"]) != 0]
        group_labels[gid] = non_zero[0] if non_zero else 0
        group_sizes[gid] = len(chunk)

    train_gids = sorted(group_labels)
    k = cfg["clients"]
    alpha = cfg["non_iid"]["dirichlet_alpha"]
    seed = cfg["seeds"][0]
    allocations = {}
    for mode in ("iid", "non_iid_dirichlet"):
        c_alloc = allocate_clients(
            train_gids, group_labels, k, mode, alpha, seed, group_sizes, cfg["non_iid"]["min_samples_per_client"]
        )
        hist = client_class_histogram(c_alloc, group_labels, 5, group_sizes)
        allocations[mode] = [
            {
                "client_id": i,
                "block_count": len(c),
                "sample_count": sum(group_sizes[g] for g in c),
                "class_histogram": hist[i],
            }
            for i, c in enumerate(c_alloc)
        ]

    manifest = {
        "task": "SGOD-P1-W03-A3",
        "is_mock_or_sample": True,
        "scope_note": "Synthetic 4-source chronological stream validating Purged Temporal Split & FL client partitioning; NOT full HCRL.",
        "schema_version": cfg["active_schema_version"],
        "seed": seed,
        "exclude_policy_audit": {
            "counts": res_exclude["counts"],
            "excluded_shared_tail_count": res_exclude["excluded_shared_tail_count"],
            "observation_overlap_count": res_exclude["observation_overlap_count"],
            "all_sources_temporal_order_ok": res_exclude["all_sources_temporal_order_ok"],
            "all_sources_purge_covers_window": res_exclude["all_sources_purge_covers_window"],
            "per_source_audit": res_exclude["per_source_audit"],
        },
        "keep_policy_k2_comparison": {
            "counts": res_keep["counts"],
            "warnings": res_keep["warnings"],
            "test_attack_total": sum(a["test_attack_count"] for a in res_keep["per_source_audit"].values()),
        },
        "train_client_allocations": allocations,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "results" / "w03_a3" / "purged_split_manifest_mock.json"
    print(json.dumps(run_demo(out), indent=2))
