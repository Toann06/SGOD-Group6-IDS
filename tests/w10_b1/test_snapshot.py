"""Synthetic fixtures are generated in tmp_path, never shipped as HCRL evidence."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.w10_b1.snapshot import (
    CLASSES, FEATURES, VERSION, SnapshotError, build_plan, capture, check_pair,
    freeze, make_pair, sha_file, verify, write_json,
)
from scripts.w10_b1_snapshot import main

CONFIG = "configs/w10/snapshot_config.json"
SCENARIO = "iid_K2_seed42"
ROOT = Path(__file__).resolve().parents[2]


def save(root, name, obj):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


@pytest.fixture
def inputs(tmp_path):
    repo, part, export = [tmp_path / name for name in ("repo", "partition", "export")]
    ckpt = repo / "models/model.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"synthetic checkpoint; never loaded as a torch model")
    model = {"checkpoint": "models/model.pt", "model_id": "cnn1d_seq", "model_version": "2.0.0",
             "feature_profile": "b2_baseline_a_23"}
    save(repo, "models/model.meta.json", {**model, "checkpoint_sha256": sha_file(ckpt)})
    save(repo, CONFIG, {"version": VERSION, "status": "SYNTHETIC_FIXTURE", "experiment_config": "exp.json",
                       "partition_config": "pc.json", "partition_reference_root": "p_ref",
                       "export_reference_root": "e_ref", "scenarios": [SCENARIO], "repository_inputs": []})
    save(repo, "pc.json", {"num_clients": 2, "seed": 42})
    save(repo, "exp.json", {"dataset": {"name": "SYNTHETIC"}, "split": {"method": "purged_temporal"},
                            "partition": {"K": 2, "seed": 42}, "model": model,
                            "fl": {"seeds": [42, 43, 44], "init": "checkpoint", "rounds": 2,
                                   "batch_size": 2}, "evaluation": {"test": "locked"}})

    def export_split(name, labels):
        folder = export / name
        folder.mkdir(parents=True)
        n = len(labels)
        np.save(folder / "X.npy", np.arange(n * 18, dtype=np.float32).reshape(n, 18))
        np.save(folder / "y.npy", np.asarray(labels, dtype=np.int64))
        (folder / "metadata.csv").write_text("timestamp,source_file,source_line,mapped_label\n" +
                                           "".join(f"{i},synthetic.csv,{i},{y}\n" for i, y in enumerate(labels)),
                                           encoding="utf-8")
        dist = {c: labels.count(i) for i, c in enumerate(CLASSES)}
        save(folder, "report.json", {"rows": n, "profile": "hcrl_frame_18", "n_features": 18,
                                     "feature_order": list(FEATURES), "label_counts": dist,
                                     "label_mapping": {"mapping": {c: i for i, c in enumerate(CLASSES)}}})
        return {"rows": n, "label_counts": dist, "sha256_X": sha_file(folder / "X.npy"),
                "sha256_y": sha_file(folder / "y.npy"), "sha256_metadata": sha_file(folder / "metadata.csv")}

    clients, exports, sums = [], [], []
    (part / SCENARIO).mkdir(parents=True)
    for i, labels in enumerate(([0, 1, 0], [2, 3, 4])):
        a = np.arange(i * 3, (i + 1) * 3, dtype=np.int64)
        filename = f"client_{i}.npy"
        p = part / SCENARIO / filename
        np.save(p, a)
        sums.append(f"{sha_file(p)}  {filename}\n")
        row = export_split(f"{SCENARIO}/client_{i}/train", labels)
        clients.append({"client_id": f"iid-{i+1:02d}", "file": filename, "rows": len(a),
                        "rows_by_class": row["label_counts"],
                        "membership_hash_sha256": hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()})
        exports.append({**row, "client": i, "n": len(a), "x_shape": [len(a), 18],
                        "class_counts": row["label_counts"], "matches_client_summary": True})
    save(repo, f"p_ref/{SCENARIO}/partition_map.json", {"scenario": SCENARIO, "num_clients": 2, "seed": 42,
         "classes": list(CLASSES), "sources": ["synthetic.csv"], "train_rows": 6, "clients": clients,
         "input_index_fingerprint_sha256": "a" * 64,
         "train_membership_hash_sha256": hashlib.sha256(np.arange(6, dtype="<i8").tobytes()).hexdigest(),
         "checks": {"pairwise_disjoint": True, "union_equals_train": True, "rows_in_non_train_splits": 0,
                    "total_assigned": 6, "train_rows": 6}})
    (repo / f"p_ref/{SCENARIO}/checksums.sha256").write_text("".join(sums), encoding="utf-8")
    save(repo, f"e_ref/{SCENARIO}.json", {"scenario": SCENARIO, "all_ok": True, "clients": exports})
    save(repo, "e_ref/global_eval.json", {"val": export_split("global/val", [0, 1]),
                                         "test": export_split("global/test", [2, 4])})
    return repo, part, export


def snapshot(inputs):
    repo, part, export = inputs
    return capture(repo, CONFIG, SCENARIO, part, export)


@pytest.mark.parametrize("scenario", ["iid_K5_seed42", "label_K5_a0.5_nsiid_seed42"])
def test_real_w06_reference_only(scenario):
    plan = build_plan(ROOT, CONFIG, scenario)
    assert plan["kind"] == "reference_plan"
    assert len(plan["plan"]["clients"]) == 5
    assert plan["plan"]["train_rows"] == 9_777_415
    assert [x["rows"] for x in plan["plan"]["splits"][-2:]] == [1_912_480, 2_027_224]
    assert plan == build_plan(ROOT, CONFIG, scenario)


def test_deterministic_snapshot(inputs):
    repo, part, export = inputs
    s = snapshot(inputs)
    assert s["kind"] == "verified_snapshot"
    assert s == snapshot(inputs) == verify(s, repo, CONFIG, part, export)


def test_reference_only_not_verified(inputs):
    repo, part, export = inputs
    plan = build_plan(repo, CONFIG, SCENARIO)
    with pytest.raises(SnapshotError, match="reference-only"):
        verify(plan, repo, CONFIG, part, export)
    with pytest.raises(SnapshotError, match="verified snapshot"):
        make_pair(plan, 42, "clean")


@pytest.mark.parametrize("name", ["client_0.npy", "client_1.npy"])
def test_partition_tamper(inputs, name):
    repo, part, export = inputs
    s = snapshot(inputs)
    p = part / SCENARIO / name
    a = np.load(p)
    a[0] += 100
    np.save(p, a)
    with pytest.raises(SnapshotError, match="SHA-256 mismatch"):
        verify(s, repo, CONFIG, part, export)


@pytest.mark.parametrize("name", ["X.npy", "y.npy", "metadata.csv"])
def test_export_tamper(inputs, name):
    repo, part, export = inputs
    s = snapshot(inputs)
    p = export / "global/val" / name
    with p.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(SnapshotError, match="SHA-256 mismatch"):
        verify(s, repo, CONFIG, part, export)


def test_missing_data(inputs):
    repo, part, export = inputs
    (export / "global/test/X.npy").unlink()
    with pytest.raises(SnapshotError, match="missing 1 required"):
        snapshot(inputs)


def test_invalid_loader_report(inputs):
    repo, part, export = inputs
    p = export / "global/val/report.json"
    r = json.loads(p.read_text())
    r["feature_order"].reverse()
    p.write_text(json.dumps(r))
    with pytest.raises(SnapshotError, match="loader report mismatch"):
        snapshot(inputs)


def test_report_change_invalidates_snapshot(inputs):
    repo, part, export = inputs
    s = snapshot(inputs)
    p = export / "global/val/report.json"
    r = json.loads(p.read_text())
    r["extra"] = "changed"
    p.write_text(json.dumps(r))
    with pytest.raises(SnapshotError, match="snapshot differs"):
        verify(s, repo, CONFIG, part, export)


def test_checkpoint_tamper(inputs):
    repo, part, export = inputs
    (repo / "models/model.pt").write_bytes(b"changed")
    with pytest.raises(SnapshotError, match="checkpoint SHA-256 mismatch"):
        snapshot(inputs)


def test_seed_config_change(inputs):
    repo, part, export = inputs
    s = snapshot(inputs)
    p = repo / "exp.json"
    r = json.loads(p.read_text())
    r["fl"]["rounds"] = 3
    p.write_text(json.dumps(r))
    with pytest.raises(SnapshotError, match="snapshot differs"):
        verify(s, repo, CONFIG, part, export)


def test_manifest_tamper(inputs):
    repo, part, export = inputs
    s = snapshot(inputs)
    s["body"]["data_bytes"] += 1
    with pytest.raises(SnapshotError, match="snapshot ID"):
        verify(s, repo, CONFIG, part, export)


def test_extra_client(inputs):
    repo, part, export = inputs
    (export / SCENARIO / "client_2").mkdir()
    with pytest.raises(SnapshotError, match="directory set mismatch"):
        snapshot(inputs)


def test_freeze_and_relocate(inputs, tmp_path):
    repo, part, export = inputs
    s = snapshot(inputs)
    dest = tmp_path / "frozen"
    freeze(s, repo, CONFIG, part, export, dest)
    assert verify(s, repo, CONFIG, dest / "partition", dest / "export") == s
    assert json.loads((dest / "snapshot.json").read_text()) == s
    assert (dest / "partition" / SCENARIO / "partition_map.json").exists()
    with pytest.raises(SnapshotError, match="new directory"):
        freeze(s, repo, CONFIG, part, export, dest)


def test_pair(inputs):
    s = snapshot(inputs)
    p = make_pair(s, 42, "clean")
    assert check_pair(p)
    assert p == make_pair(s, 42, "clean")
    assert p["runs"][0]["shared"] == p["runs"][1]["shared"]
    assert p["pair_id"] != make_pair(s, 43, "clean")["pair_id"]
    assert p["pair_id"] != make_pair(s, 42, "ST-11")["pair_id"]
    with pytest.raises(SnapshotError, match="seed not"):
        make_pair(s, 99, "clean")
    bad = copy.deepcopy(p)
    # Round-trip JSON breaks aliasing of the two shared dicts, as in real file edits.
    bad = json.loads(json.dumps(bad))
    bad["runs"][1]["shared"]["seed"] = 43
    with pytest.raises(SnapshotError, match="inputs differ"):
        check_pair(bad)


def test_no_overwrite(tmp_path):
    p = tmp_path / "snapshot.json"
    write_json(p, {"old": True})
    with pytest.raises(FileExistsError):
        write_json(p, {"old": False})
    assert json.loads(p.read_text()) == {"old": True}


def test_cli_local_artifacts(inputs, tmp_path):
    repo, part, export = inputs
    common = ["--repo-root", str(repo)]
    data = ["--partition-root", str(part), "--export-root", str(export)]
    p = tmp_path / "cli-snapshot.json"
    r = tmp_path / "local-report.json"
    assert main(common + ["capture", "--scenario", SCENARIO, "--out", str(p), "--report", str(r)] + data) == 0
    assert json.loads(r.read_text())["status"] == "CAPTURED"
    assert main(common + ["verify", "--snapshot", str(p)] + data) == 0
    pair = tmp_path / "pair.json"
    assert main(common + ["pair", "--snapshot", str(p), "--seed", "42", "--security-case", "clean", "--out", str(pair)] + data) == 0
    assert main(common + ["check-pair", "--pair", str(pair)]) == 0
    (export / "global/test/X.npy").unlink()
    bad = tmp_path / "bad.json"
    assert main(common + ["capture", "--scenario", SCENARIO, "--out", str(bad)] + data) == 3
    assert not bad.exists()


def test_overlapping_clients_even_if_reference_rehashed(inputs):
    repo, part, export = inputs
    p = part / SCENARIO / "client_1.npy"
    a = np.load(p)
    a[0] = 2  # overlaps client_0; still sorted within client_1
    np.save(p, a)
    mp = repo / f"p_ref/{SCENARIO}/partition_map.json"
    pm = json.loads(mp.read_text())
    pm["clients"][1]["membership_hash_sha256"] = hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()
    mp.write_text(json.dumps(pm))
    sums = repo / f"p_ref/{SCENARIO}/checksums.sha256"
    lines = sums.read_text().splitlines()
    lines[1] = f"{sha_file(p)}  client_1.npy"
    sums.write_text("\n".join(lines) + "\n")
    with pytest.raises(SnapshotError, match="overlap between client partitions"):
        snapshot(inputs)


def test_wrong_union_reference(inputs):
    repo, part, export = inputs
    mp = repo / f"p_ref/{SCENARIO}/partition_map.json"
    pm = json.loads(mp.read_text())
    pm["train_membership_hash_sha256"] = "b" * 64
    mp.write_text(json.dumps(pm))
    with pytest.raises(SnapshotError, match="train union digest mismatch"):
        snapshot(inputs)


# Scaled-export tests use the same tiny reference fixture; the supplied HCRL ZIP
# is not committed or required for the automated suite.
from src.w10_b1.scaled import (SCOPE, capture_scaled, verify_scaled, freeze_scaled,
                               make_scaled_pair, check_scaled_pair)


def repin_scaled(repo, export):
    # Test helper only: production code pins the original supplied manifest.
    entries = sorted(p for p in export.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    p = export/'SHA256SUMS.txt'
    p.write_text(''.join(f'{sha_file(f)}  ./{f.relative_to(export).as_posix()}\n' for f in entries),
                 encoding='utf-8', newline='\n')
    cfg = json.loads((repo/CONFIG).read_text())
    cfg['scaled'] = {'scope': SCOPE, 'checksum_manifest_sha256': sha_file(p),
                     'train_fraction': .02, 'val_fraction': .1, 'block': 200, 'seed': 42}
    save(repo, CONFIG, cfg)


@pytest.fixture
def scaled_inputs(inputs):
    repo, part, export = inputs
    (export/'README_DATA.txt').write_text('synthetic scaled fixture', encoding='utf-8')
    # Unique metadata identities across train clients and validation.
    for base, offset, tag in [(f'{SCENARIO}/client_0/train', 0, 'client'),
                              (f'{SCENARIO}/client_1/train', 3, 'client'),
                              ('global/val', 6, 'val')]:
        folder = export/base
        labels = np.load(folder/'y.npy').tolist()
        (folder/'metadata.csv').write_text('timestamp,source_file,source_line,attack_type,mapped_label\n' +
            ''.join(f'{i},synthetic.csv,{i+offset},{CLASSES[y]},{y}\n' for i,y in enumerate(labels)),
            encoding='utf-8')
        r = json.loads((folder/'report.json').read_text())
        r['subsample'] = {'tag': tag, 'fraction': .1 if tag == 'val' else .02, 'block': 200,
                          'seed': 42, 'source_rows': len(labels), 'official': False}
        save(export, base+'/report.json', r)
    import shutil
    shutil.rmtree(export/'global/test')
    repin_scaled(repo, export)
    return repo, export


def scaled_snapshot(inputs):
    repo, export = inputs
    return capture_scaled(repo, CONFIG, SCENARIO, export)


def test_scaled_reproducibility_and_scope(scaled_inputs):
    repo, export = scaled_inputs
    s = scaled_snapshot(scaled_inputs)
    assert s == scaled_snapshot(scaled_inputs) == verify_scaled(s, repo, CONFIG, export)
    assert s['body']['train_rows'] == 6 and s['body']['val_rows'] == 2
    assert s['body']['official'] is False and s['body']['full_partition_verified'] is False
    assert s['body']['test_available'] is False
    with pytest.raises(SnapshotError, match='verified snapshot'):
        make_pair(s, 42, 'clean')


@pytest.mark.parametrize('file', ['X.npy','y.npy','metadata.csv','report.json'])
def test_scaled_checksum_tamper(scaled_inputs, file):
    repo, export = scaled_inputs
    s = scaled_snapshot(scaled_inputs)
    with (export/'global/val'/file).open('ab') as f:
        f.write(b'changed')
    with pytest.raises(SnapshotError, match='SHA-256 mismatch'):
        verify_scaled(s, repo, CONFIG, export)


def test_scaled_checksum_manifest_tamper(scaled_inputs):
    repo, export = scaled_inputs
    with (export/'SHA256SUMS.txt').open('ab') as f:
        f.write(b'\n')
    with pytest.raises(SnapshotError, match='pinned supplied package'):
        scaled_snapshot(scaled_inputs)


@pytest.mark.parametrize('base,old,new,error', [
    (f'{SCENARIO}/client_1/train', ',3,fuzzy,2', ',0,fuzzy,2', 'overlap between scaled clients'),
    ('global/val', ',6,normal,0', ',0,normal,0', 'train/val overlap'),
    ('global/val', ',6,normal,0', ',6,normal,1', 'metadata row mismatch'),
])
def test_scaled_semantic_checks(scaled_inputs, base, old, new, error):
    repo, export = scaled_inputs
    p = export/base/'metadata.csv'
    text = p.read_text()
    assert old in text
    p.write_text(text.replace(old,new),encoding='utf-8')
    repin_scaled(repo,export)
    with pytest.raises(SnapshotError, match=error):
        scaled_snapshot(scaled_inputs)


def test_scaled_missing_file(scaled_inputs):
    repo, export = scaled_inputs
    (export/'global/val/X.npy').unlink()
    with pytest.raises(SnapshotError, match='missing file'):
        scaled_snapshot(scaled_inputs)


def test_scaled_official_flag_rejected(scaled_inputs):
    repo, export = scaled_inputs
    p = export/'global/val/report.json'
    r = json.loads(p.read_text()); r['subsample']['official'] = True
    save(export,'global/val/report.json',r)
    repin_scaled(repo,export)
    with pytest.raises(SnapshotError, match='subsample provenance mismatch'):
        scaled_snapshot(scaled_inputs)


def test_scaled_freeze_and_pair(scaled_inputs,tmp_path):
    repo, export = scaled_inputs
    s = scaled_snapshot(scaled_inputs)
    dest = tmp_path/'scaled-frozen'
    freeze_scaled(s,repo,CONFIG,export,dest)
    assert verify_scaled(s,repo,CONFIG,dest) == s
    pair = make_scaled_pair(s,42,'clean')
    assert check_scaled_pair(pair)
    assert pair['pair_id'] != make_scaled_pair(s,43,'clean')['pair_id']
    with pytest.raises(SnapshotError, match='seed not'):
        make_scaled_pair(s,99,'clean')
    pair = json.loads(json.dumps(pair))
    pair['runs'][1]['shared']['seed'] = 43
    with pytest.raises(SnapshotError, match='inputs differ'):
        check_scaled_pair(pair)
