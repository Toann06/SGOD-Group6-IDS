"""W10-B1 / REQ-08. Freeze W06 inputs without changing the FL or ledger implementation.

A reference plan is not evidence that dataset bytes are present. A verified snapshot
requires every expected file, matching the committed W06 references. No pickle loading.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath

import numpy as np

VERSION = "w10-b1.2"
CLASSES = ("normal", "dos", "fuzzy", "gear", "rpm")
FEATURES = ("can_id_int", "dlc", *[f"data_{i}" for i in range(8)],
            *[f"payload_mask_{i}" for i in range(8)])
CHUNK = 1 << 20
BLOCK_ROWS = 100_000


class SnapshotError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise SnapshotError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects a previous experiment from accidental overwrite.
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def relative(value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value,
            f"invalid relative path: {value!r}")
    p = PurePosixPath(value)
    require(not p.is_absolute() and ".." not in p.parts and p.as_posix() == value and value != ".",
            f"invalid relative path: {value}")
    return value


def file_at(root, name):
    root = Path(root).resolve()
    path = (root / relative(name)).resolve()
    require(path.is_relative_to(root), f"path escapes root: {name}")
    require(path.is_file(), f"missing file: {path}")
    return path


def sha_file(path, mode="bytes"):
    h = hashlib.sha256()
    if mode == "text-lf":
        # Only small tracked text inputs: normalize checkout CRLF, not dataset bytes.
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    else:
        require(mode == "bytes", f"unknown hash mode {mode}")
        with path.open("rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
    return h.hexdigest()


def valid_hash(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
            f"invalid SHA-256: {value!r}")
    return value


def counts(value, n):
    require(type(n) is int and n > 0, "invalid row count")
    require(isinstance(value, dict) and set(value) == set(CLASSES) and
            all(type(v) is int and v >= 0 for v in value.values()) and sum(value.values()) == n,
            "invalid class distribution")
    return value


def build_plan(repo, config_path, scenario):
    """Build expected inputs from tracked W06 evidence; no external dataset needed."""
    repo = Path(repo)
    cfg = read_json(file_at(repo, config_path))
    require(cfg["version"] == VERSION, "snapshot config version mismatch")
    require(scenario in cfg["scenarios"] and re.fullmatch(r"[A-Za-z0-9_.-]+", scenario),
            f"scenario not configured: {scenario}")
    exp = read_json(file_at(repo, cfg["experiment_config"]))
    pc = read_json(file_at(repo, cfg["partition_config"]))
    ref = relative(cfg["partition_reference_root"]) + "/" + scenario
    eref = relative(cfg["export_reference_root"])
    map_name, sum_name = ref + "/partition_map.json", ref + "/checksums.sha256"
    export_name, global_name = eref + "/" + scenario + ".json", eref + "/global_eval.json"
    pm = read_json(file_at(repo, map_name))
    exported = read_json(file_at(repo, export_name))
    global_eval = read_json(file_at(repo, global_name))
    k, seed = pm["num_clients"], pm["seed"]
    require(type(k) is int and k >= 2 and k == pc["num_clients"] == exp["partition"]["K"], "client count mismatch")
    require(type(seed) is int and seed == pc["seed"] == exp["partition"]["seed"], "partition seed mismatch")
    require(pm["scenario"] == exported["scenario"] == scenario and exported["all_ok"] is True,
            "reference scenario mismatch or unverified export reference")
    require(pm["classes"] == list(CLASSES), "class order mismatch")
    require(pm["checks"]["pairwise_disjoint"] is True and pm["checks"]["union_equals_train"] is True and
            pm["checks"]["rows_in_non_train_splits"] == 0, "W06 partition checks failed")
    require(len(pm["clients"]) == len(exported["clients"]) == k, "client reference count mismatch")
    checksums = {}
    for line in file_at(repo, sum_name).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, name = line.split()
        require(name not in checksums, f"duplicate checksum: {name}")
        checksums[name] = valid_hash(h)
    require(set(checksums) == {f"client_{i}.npy" for i in range(k)}, "checksum file set mismatch")
    checkpoint = relative(exp["model"]["checkpoint"])
    meta_name = str(PurePosixPath(checkpoint).with_suffix(".meta.json"))
    model_meta = read_json(file_at(repo, meta_name))
    for key in ("model_id", "model_version", "feature_profile"):
        require(model_meta[key] == exp["model"][key], f"checkpoint metadata mismatch: {key}")
    ck_hash = sha_file(file_at(repo, checkpoint))
    require(ck_hash == valid_hash(model_meta["checkpoint_sha256"]), "checkpoint SHA-256 mismatch")
    fl = exp["fl"]
    seeds = fl["seeds"]
    require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
            and len(set(seeds)) == len(seeds), "invalid experiment seeds")
    require(fl["init"] == "checkpoint", "this snapshot protocol requires checkpoint initialization")
    entries = []
    tracked = set(cfg["repository_inputs"] + [config_path, cfg["experiment_config"], cfg["partition_config"],
                  map_name, sum_name, export_name, global_name, meta_name])
    for name in sorted(tracked):
        path = file_at(repo, name)
        entries.append({"root": "repo", "path": name, "mode": "text-lf", "sha256": sha_file(path, "text-lf")})
    entries.append({"root": "repo", "path": checkpoint, "mode": "bytes", "sha256": ck_hash})
    clients, splits = [], []
    ids = set()

    def add_export(base, n, dist, ref_row):
        dist = counts(dist, n)
        for filename, key in [("X.npy", "sha256_X"), ("y.npy", "sha256_y"), ("metadata.csv", "sha256_metadata")]:
            entries.append({"root": "export", "path": f"{base}/{filename}", "mode": "bytes",
                            "sha256": valid_hash(ref_row[key])})
        # W06 references do not hash report.json. Validate loader contract and bind its actual digest at capture.
        splits.append({"path": base, "rows": n, "class_counts": dist})

    for i, (m, e) in enumerate(zip(pm["clients"], exported["clients"])):
        name = f"client_{i}.npy"
        n = m["rows"]
        require(m["file"] == name and e["client"] == i and m["client_id"] not in ids,
                "client identity/order mismatch")
        ids.add(m["client_id"])
        require(n == e["n"] and e["x_shape"] == [n, 18] and e["matches_client_summary"] is True and
                counts(m["rows_by_class"], n) == e["class_counts"], f"reference mismatch: client {i}")
        entries.append({"root": "partition", "path": f"{scenario}/{name}", "mode": "bytes", "sha256": checksums[name]})
        clients.append({"client_id": m["client_id"], "file": name, "rows": n,
                        "class_counts": m["rows_by_class"], "membership_sha256": valid_hash(m["membership_hash_sha256"])})
        add_export(f"{scenario}/client_{i}/train", n, e["class_counts"], e)
    require(sum(c["rows"] for c in clients) == pm["train_rows"] == pm["checks"]["total_assigned"] ==
            pm["checks"]["train_rows"], "train coverage mismatch in reference")
    require(set(global_eval) == {"val", "test"}, "global split reference mismatch")
    for split in ("val", "test"):
        g = global_eval[split]
        add_export(f"global/{split}", g["rows"], g["label_counts"], g)
    require(len({(e["root"], e["path"]) for e in entries}) == len(entries), "duplicate snapshot entries")
    plan = {"version": VERSION, "reference_status": cfg["status"], "scenario": scenario, "partition_seed": seed,
            "dataset": exp["dataset"], "split": exp["split"], "train_rows": pm["train_rows"],
            "source_order": pm["sources"], "index_fingerprint_sha256": valid_hash(pm["input_index_fingerprint_sha256"]),
            "train_membership_sha256": valid_hash(pm["train_membership_hash_sha256"]),
            "clients": clients, "splits": splits, "experiment_config": cfg["experiment_config"],
            "model": exp["model"], "fl": fl, "evaluation": exp["evaluation"],
            "partition_map_ref": map_name, "checksums_ref": sum_name,
            "files": sorted(entries, key=lambda e: (e["root"], e["path"]))}
    return {"kind": "reference_plan", "reference_id": digest(plan), "plan": plan}


def check_export(root, split):
    base, n, dist = split["path"], split["rows"], split["class_counts"]
    rpath = file_at(root, base + "/report.json")
    r = read_json(rpath)
    require(r.get("rows") == n and r.get("profile") == "hcrl_frame_18" and r.get("n_features") == 18 and
            r.get("feature_order") == list(FEATURES) and r.get("label_mapping", {}).get("mapping") ==
            {c: i for i, c in enumerate(CLASSES)} and r.get("label_counts") == dist,
            f"loader report mismatch: {base}")
    x = np.load(file_at(root, base + "/X.npy"), mmap_mode="r", allow_pickle=False)
    y = np.load(file_at(root, base + "/y.npy"), mmap_mode="r", allow_pickle=False)
    require(x.dtype == np.float32 and x.shape == (n, 18) and y.dtype == np.int64 and y.shape == (n,),
            f"array contract mismatch: {base}")
    total = np.zeros(5, dtype=np.int64)
    for i in range(0, n, BLOCK_ROWS):
        a, b = x[i:i+BLOCK_ROWS], y[i:i+BLOCK_ROWS]
        require(np.isfinite(a).all() and ((b >= 0) & (b < 5)).all(), f"invalid feature/label: {base}")
        total += np.bincount(b, minlength=5)
    require(dict(zip(CLASSES, total.tolist())) == dist, f"label distribution mismatch: {base}")
    return {"path": base + "/report.json", "sha256": sha_file(rpath, "text-lf")}


def check_membership(root, plan):
    scenario = plan["scenario"]
    # Independently recheck train coverage from the real keys, not only the stored per-client hashes.
    # 9.78M int64 keys use about 78 MB; copy into one buffer, sort in place.
    union = np.empty(plan["train_rows"], dtype="<i8")
    offset = 0
    for c in plan["clients"]:
        name = scenario + "/" + c["file"]
        a = np.load(file_at(root, name), mmap_mode="r", allow_pickle=False)
        require(a.dtype == np.int64 and a.shape == (c["rows"],), f"partition shape/dtype mismatch: {name}")
        h = hashlib.sha256()
        prev = None
        for i in range(0, len(a), BLOCK_ROWS):
            b = a[i:i+BLOCK_ROWS]
            require((b >= 0).all() and (b >> 32 < len(plan["source_order"])).all() and
                    (b[1:] > b[:-1]).all() and (prev is None or int(b[0]) > prev),
                    f"partition keys not strictly sorted/valid: {name}")
            prev = int(b[-1])
            h.update(b.astype("<i8", copy=False).tobytes())
        require(h.hexdigest() == c["membership_sha256"], f"membership digest mismatch: {name}")
        union[offset:offset + len(a)] = a
        offset += len(a)
    require(offset == len(union), "train coverage mismatch")
    union.sort()
    h = hashlib.sha256()
    prev = None
    for i in range(0, len(union), BLOCK_ROWS):
        b = union[i:i+BLOCK_ROWS]
        require((b[1:] > b[:-1]).all() and (prev is None or int(b[0]) > prev),
                "overlap between client partitions")
        prev = int(b[-1])
        h.update(b.tobytes())
    require(h.hexdigest() == plan["train_membership_sha256"], "train union digest mismatch")


def capture(repo, config_path, scenario, partition_root, export_root):
    reference = build_plan(repo, config_path, scenario)
    plan = reference["plan"]
    roots = {"repo": Path(repo), "partition": Path(partition_root), "export": Path(export_root)}
    missing = []
    for entry in plan["files"] + [{"root": "export", "path": s["path"] + "/report.json"} for s in plan["splits"]]:
        p = roots[entry["root"]] / entry["path"]
        if not p.is_file():
            missing.append(str(p))
    require(not missing, f"missing {len(missing)} required file(s):\n  " + "\n  ".join(missing[:12]))
    expected_dirs = {f"client_{i}" for i in range(len(plan["clients"]))}
    actual_dirs = {p.name for p in (roots["export"] / scenario).glob("client_*")}
    require(expected_dirs == actual_dirs, "export client directory set mismatch")
    expected_arrays = {c["file"] for c in plan["clients"]}
    require(expected_arrays == {p.name for p in (roots["partition"] / scenario).glob("client_*.npy")},
            "partition client file set mismatch")
    total = 0
    for e in plan["files"]:
        p = file_at(roots[e["root"]], e["path"])
        require(sha_file(p, e["mode"]) == e["sha256"], f"SHA-256 mismatch: {e['root']}/{e['path']}")
        if e["root"] != "repo":
            total += p.stat().st_size
    check_membership(roots["partition"], plan)
    reports = [check_export(roots["export"], s) for s in plan["splits"]]
    body = {"reference": reference, "export_reports": reports, "data_bytes": total}
    return {"kind": "verified_snapshot", "snapshot_id": digest(body), "body": body}


def verify(snapshot, repo, config_path, partition_root, export_root):
    require(snapshot.get("kind") == "verified_snapshot", "reference-only plan is not a verified snapshot")
    require(snapshot.get("snapshot_id") == digest(snapshot["body"]), "snapshot ID does not match manifest")
    scenario = snapshot["body"]["reference"]["plan"]["scenario"]
    actual = capture(repo, config_path, scenario, partition_root, export_root)
    require(actual == snapshot, "snapshot differs from current inputs")
    return actual


def freeze(snapshot, repo, config_path, partition_root, export_root, dest):
    """Optional offline copy of verified partition/export bytes; no Git commit needed."""
    verify(snapshot, repo, config_path, partition_root, export_root)
    dest = Path(dest).resolve()
    # Avoid copying into an input tree or replacing existing artifacts.
    roots = {"partition": Path(partition_root).resolve(), "export": Path(export_root).resolve()}
    require(not dest.exists() and all(not dest.is_relative_to(root) for root in roots.values()),
            "freeze destination must be a new directory outside the data roots")
    plan = snapshot["body"]["reference"]["plan"]
    dest.mkdir(parents=True, exist_ok=False)
    try:
        files = [e for e in plan["files"] if e["root"] != "repo"] + [
            {"root": "export", "path": r["path"]} for r in snapshot["body"]["export_reports"]]
        for e in files:
            target = dest / e["root"] / e["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file_at(roots[e["root"]], e["path"]), target)
        # Add reference map/checksums to make partition folder usable by W06 client_io.
        for key in ("partition_map_ref", "checksums_ref"):
            p = file_at(repo, plan[key])
            shutil.copyfile(p, dest / "partition" / plan["scenario"] / p.name)
        verify(snapshot, repo, config_path, dest / "partition", dest / "export")
        write_json(dest / "snapshot.json", snapshot)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise


def make_pair(snapshot, seed, security_case):
    require(snapshot.get("kind") == "verified_snapshot" and snapshot["snapshot_id"] == digest(snapshot["body"]),
            "pair requires a verified snapshot manifest")
    plan = snapshot["body"]["reference"]["plan"]
    require(type(seed) is int and seed in plan["fl"]["seeds"], "seed not in experiment config")
    require(isinstance(security_case, str) and security_case.strip(), "security case required")
    shared = {"snapshot_id": snapshot["snapshot_id"], "scenario": plan["scenario"], "seed": seed,
              "security_case": security_case, "fl": plan["fl"], "model": plan["model"],
              "experiment_config": plan["experiment_config"], "evaluation": plan["evaluation"]}
    return {"version": VERSION, "kind": "planned_pair_not_execution", "pair_id": digest(shared),
            "runs": [{"mode": "without_verify", "verify_enabled": False, "shared": shared},
                     {"mode": "with_verify", "verify_enabled": True, "shared": shared}]}


def check_pair(pair):
    require(pair.get("kind") == "planned_pair_not_execution" and pair.get("version") == VERSION and
            len(pair["runs"]) == 2, "invalid pair manifest")
    a, b = pair["runs"]
    require((a["mode"], b["mode"]) == ("without_verify", "with_verify") and
            a["verify_enabled"] is False and b["verify_enabled"] is True, "invalid comparison modes")
    require(a["shared"] == b["shared"] and pair["pair_id"] == digest(a["shared"]), "comparison inputs differ")
    return True
