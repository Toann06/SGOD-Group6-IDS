"""Comprehensive tests for the memory-scalable packed int64 B1 validation engine."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from src.federated.cli import EXIT_FAIL, EXIT_INPUT_ERROR, EXIT_NOT_VERIFIABLE, EXIT_OK, main
from src.federated.contracts import DataAdapter, PartitionContract, ValidationStatus
from src.federated.packed_validator import (
    compute_index_fingerprint_sha256,
    compute_membership_hash_sha256,
    load_packed_b1_index,
    validate_b1_packed_scenario,
)
from src.federated.partition_validator import validate_partitions

SOURCES = [
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
    "normal_run_data.txt",
]
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_b1_v110_fixture(
    root: Path,
    *,
    tool_version: str = "1.1.0",
    dataset_version: Optional[str] = "v1",
    schema_version: Optional[str] = "v1",
    dataset_identity_hash: Optional[str] = "4914f525" + "0" * 56,
    write_checksums: bool = True,
    client_0_extra_keys: Optional[List[int]] = None,
    client_1_drop_last: bool = False,
) -> Tuple[Path, Path]:
    sdir = root / "iid_K2_seed42"
    sdir.mkdir(parents=True, exist_ok=True)

    # 12 rows: 0..7 train (split=0), 8 val (split=1), 9 test (split=2), 10 purged (split=3), 11 excluded (split=4)
    src = np.array([0, 0, 1, 1, 2, 2, 3, 4, 0, 1, 2, 3], dtype=np.uint8)
    line = np.array([0, 1, 0, 1, 0, 1, 0, 0, 2, 2, 2, 2], dtype=np.int32)
    cls = np.array([0, 1, 0, 2, 0, 3, 4, 0, 0, 2, 0, 0], dtype=np.uint8)
    label = (cls > 0).astype(np.uint8)
    split = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4], dtype=np.uint8)

    idx_path = root / "index.npz"
    np.savez_compressed(idx_path, src=src, line=line, split=split, label=label, cls=cls)

    keys_all = (src.astype(np.int64) << 32) | line.astype(np.int64)
    train_keys = keys_all[split == 0]
    c0_keys = np.sort(train_keys[:4])
    c1_keys = np.sort(train_keys[4:] if not client_1_drop_last else train_keys[4:7])
    if client_0_extra_keys:
        c0_keys = np.sort(np.concatenate([c0_keys, np.array(client_0_extra_keys, dtype=np.int64)]))

    np.save(sdir / "client_0.npy", c0_keys)
    np.save(sdir / "client_1.npy", c1_keys)

    if write_checksums:
        lines = [
            f"{_sha256_file(sdir / 'client_0.npy')}  client_0.npy",
            f"{_sha256_file(sdir / 'client_1.npy')}  client_1.npy",
        ]
        (sdir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Compute exact class & source counts for metadata
    idx_lookup = {int(k): (int(s), int(c), int(lb)) for k, s, c, lb in zip(keys_all, src, cls, label)}
    cls_mat = np.zeros((2, 5), dtype=np.int64)
    clients_meta = []
    for j, (cid, ck) in enumerate([("iid-01", c0_keys), ("iid-02", c1_keys)]):
        by_cls = {c: 0 for c in CLASSES}
        by_src = {str(i): 0 for i in range(5)}
        atk_rows = 0
        for k in ck:
            if int(k) in idx_lookup:
                s_i, c_i, lb_i = idx_lookup[int(k)]
                by_cls[CLASSES[c_i]] += 1
                by_src[str(s_i)] += 1
                cls_mat[j, c_i] += 1
                atk_rows += lb_i
        clients_meta.append(
            {
                "client_id": cid,
                "file": f"client_{j}.npy",
                "rows": int(len(ck)),
                "attack_rows": int(atk_rows),
                "attack_ratio": round(atk_rows / len(ck), 6) if len(ck) else 0.0,
                "rows_by_class": by_cls,
                "rows_by_source_id": by_src,
                "membership_hash_sha256": compute_membership_hash_sha256(ck),
            }
        )

    g_dist = cls_mat.sum(0) / max(cls_mat.sum(), 1)
    for j, cm in enumerate(clients_meta):
        p = cls_mat[j] / max(cls_mat[j].sum(), 1)
        cm["tv_distance_to_global"] = round(float(0.5 * np.abs(p - g_dist).sum()), 6)

    pm: Dict[str, object] = {
        "tool": "partition_data.py",
        "tool_version": tool_version,
        "scenario": "iid_K2_seed42",
        "mode": "iid",
        "num_clients": 2,
        "seed": 42,
        "input_index_fingerprint_sha256": compute_index_fingerprint_sha256(src, line, split, cls),
        "train_rows": int(len(train_keys)),
        "train_membership_hash_sha256": compute_membership_hash_sha256(train_keys),
        "classes": CLASSES,
        "sources": SOURCES,
        "clients": clients_meta,
    }
    if dataset_version is not None:
        pm["dataset_version"] = dataset_version
    if schema_version is not None:
        pm["schema_version"] = schema_version
    if dataset_identity_hash is not None:
        pm["dataset"] = {
            "dataset_name": "HCRL_Car-Hacking",
            "dataset_version": dataset_version,
            "schema_version": schema_version,
            "dataset_identity_hash": dataset_identity_hash,
        }
    (sdir / "partition_map.json").write_text(json.dumps(pm, indent=2), encoding="utf-8")

    with (sdir / "partition_stats.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "client_id", "rows", "attack_rows", "attack_ratio", "tv_to_global"] + CLASSES)
        for cm in clients_meta:
            writer.writerow(
                [
                    "iid_K2_seed42",
                    cm["client_id"],
                    cm["rows"],
                    cm["attack_rows"],
                    cm["attack_ratio"],
                    cm["tv_distance_to_global"],
                ]
                + [cm["rows_by_class"][c] for c in CLASSES]
            )
    return sdir, idx_path


def test_valid_b1_v110_metadata_and_artifacts(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)
    out = tmp_path / "out"
    res = validate_b1_packed_scenario(sdir, idx_path, output_dir=out)
    rep = res["validation_report"]
    assert rep.overall_status == ValidationStatus.PASS.value
    assert rep.client_count == 2
    assert rep.total_partition_rows == 8
    assert (out / "input_integrity_audit.json").is_file()
    assert (out / "execution_summary.json").is_file()
    assert (out / "provenance.json").is_file()
    assert (out / "runtime_metrics.json").is_file()
    assert (out / "client_distribution.csv").is_file()


def test_legacy_b1_v100_metadata_compatibility(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(
        tmp_path, tool_version="1.0.0", dataset_identity_hash=None, write_checksums=False
    )
    res = validate_b1_packed_scenario(sdir, idx_path, require_checksums=False)
    assert res["validation_report"].overall_status == ValidationStatus.PASS.value


def test_missing_and_mismatched_version_and_identity(tmp_path):
    # Missing dataset_version
    s1, i1 = _build_b1_v110_fixture(tmp_path / "m1", dataset_version=None)
    c1 = {c.check_id: c for c in validate_b1_packed_scenario(s1, i1)["validation_report"].checks}
    assert c1["PV14"].status == ValidationStatus.FAIL.value

    # Missing schema_version
    s2, i2 = _build_b1_v110_fixture(tmp_path / "m2", schema_version=None)
    c2 = {c.check_id: c for c in validate_b1_packed_scenario(s2, i2)["validation_report"].checks}
    assert c2["PV15"].status == ValidationStatus.FAIL.value

    # Missing dataset_identity_hash on v1.1.0
    s3, i3 = _build_b1_v110_fixture(tmp_path / "m3", dataset_identity_hash=None)
    c3 = {c.check_id: c for c in validate_b1_packed_scenario(s3, i3)["validation_report"].checks}
    assert c3["PV14"].status == ValidationStatus.FAIL.value

    # Mismatched dataset_identity_hash
    s4, i4 = _build_b1_v110_fixture(tmp_path / "m4")
    contract = PartitionContract(data_source_type="REAL", expected_dataset_identity_hash="deadbeef")
    c4 = {c.check_id: c for c in validate_b1_packed_scenario(s4, i4, contract=contract)["validation_report"].checks}
    assert c4["PV14"].status == ValidationStatus.FAIL.value


def test_hash_mismatches_index_fingerprint_and_membership(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)
    pm_path = sdir / "partition_map.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    pm["input_index_fingerprint_sha256"] = "0" * 64
    pm["train_membership_hash_sha256"] = "1" * 64
    pm["clients"][0]["membership_hash_sha256"] = "2" * 64
    pm_path.write_text(json.dumps(pm), encoding="utf-8")

    res = validate_b1_packed_scenario(sdir, idx_path)
    checks = {c.check_id: c for c in res["validation_report"].checks}
    assert checks["PV21"].status == ValidationStatus.FAIL.value
    assert checks["PV21"].evidence["error_count"] >= 3


def test_missing_files_and_checksum_failures(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)

    # Missing checksums.sha256
    (sdir / "checksums.sha256").unlink()
    c_no_csum = {c.check_id: c for c in validate_b1_packed_scenario(sdir, idx_path)["validation_report"].checks}
    assert c_no_csum["PV20"].status == ValidationStatus.FAIL.value

    # Invalid checksum
    (sdir / "checksums.sha256").write_text("0" * 64 + "  client_0.npy\n" + "0" * 64 + "  client_1.npy\n", encoding="utf-8")
    c_bad_csum = {c.check_id: c for c in validate_b1_packed_scenario(sdir, idx_path)["validation_report"].checks}
    assert c_bad_csum["PV20"].status == ValidationStatus.FAIL.value

    # Missing client file
    (sdir / "client_0.npy").unlink()
    with pytest.raises(FileNotFoundError):
        validate_b1_packed_scenario(sdir, idx_path)

    # Missing index file
    with pytest.raises(FileNotFoundError):
        load_packed_b1_index(tmp_path / "nonexistent_index.npz")


def test_corrupted_dtype_shape_and_unequal_index_arrays(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)

    # Corrupted client_0.npy (float64 instead of int64)
    np.save(sdir / "client_0.npy", np.array([1.5, 2.5], dtype=np.float64))
    res_dtype = validate_b1_packed_scenario(sdir, idx_path)
    checks = {c.check_id: c for c in res_dtype["validation_report"].checks}
    assert checks["PV18"].status == ValidationStatus.FAIL.value

    # Invalid 2-D shape
    np.save(sdir / "client_0.npy", np.array([[0, 1]], dtype=np.int64))
    res_shape = validate_b1_packed_scenario(sdir, idx_path)
    assert {c.check_id: c for c in res_shape["validation_report"].checks}["PV18"].status == ValidationStatus.FAIL.value

    # Corrupted binary file
    (sdir / "client_0.npy").write_bytes(b"not a valid npy file")
    with pytest.raises(Exception):
        validate_b1_packed_scenario(sdir, idx_path)

    # Unequal index array lengths
    bad_idx = tmp_path / "bad_idx.npz"
    np.savez_compressed(
        bad_idx,
        src=np.array([0, 0], dtype=np.uint8),
        line=np.array([0], dtype=np.int32),
        split=np.array([0, 0], dtype=np.uint8),
        label=np.array([0, 0], dtype=np.uint8),
        cls=np.array([0, 0], dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="unequal lengths"):
        load_packed_b1_index(bad_idx)


def test_invalid_index_domains_and_duplicates(tmp_path):
    # Invalid source ID, class ID, split ID, negative source line, duplicate key, label/cls mismatch
    bad_idx = tmp_path / "domain_bad.npz"
    np.savez_compressed(
        bad_idx,
        src=np.array([0, 9, 0], dtype=np.uint8),
        line=np.array([0, -1, 0], dtype=np.int32),
        split=np.array([0, 7, 0], dtype=np.uint8),
        label=np.array([0, 1, 1], dtype=np.uint8),
        cls=np.array([0, 9, 0], dtype=np.uint8),
    )
    pidx = load_packed_b1_index(bad_idx, sources=SOURCES, classes=CLASSES)
    assert pidx.duplicate_count == 1
    assert len(pidx.invalid_entries) >= 5


def test_leakage_overlap_unknown_duplicates_and_coverage(tmp_path):
    # Val (0,2)=2, Test (1,2)=(1<<32)|2, Purged (2,2)=(2<<32)|2, Excluded (3,2)=(3<<32)|2, Unknown (0,999)=999, Intra-dup 0, Cross-overlap (2<<32)|0
    extra = [
        2,              # val
        (1 << 32) | 2,  # test
        (2 << 32) | 2,  # purged
        (3 << 32) | 2,  # excluded
        999,            # unknown
        0,              # intra-client dup
        (2 << 32) | 0,  # cross-client overlap with client_1
    ]
    sdir, idx_path = _build_b1_v110_fixture(tmp_path, client_0_extra_keys=extra, client_1_drop_last=True)
    res = validate_b1_packed_scenario(sdir, idx_path)
    checks = {c.check_id: c for c in res["validation_report"].checks}
    assert checks["PV04"].status == ValidationStatus.FAIL.value
    assert checks["PV05"].status == ValidationStatus.FAIL.value
    assert checks["PV06"].status == ValidationStatus.FAIL.value
    assert checks["PV07"].status == ValidationStatus.FAIL.value
    assert checks["PV08"].status == ValidationStatus.FAIL.value
    assert checks["PV09"].status == ValidationStatus.FAIL.value
    assert checks["PV10"].status == ValidationStatus.FAIL.value
    assert checks["PV11"].status == ValidationStatus.FAIL.value


def test_empty_client_duplicate_cid_and_incorrect_metadata(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)
    np.save(sdir / "client_1.npy", np.array([], dtype=np.int64))
    pm_path = sdir / "partition_map.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    pm["clients"][1]["client_id"] = "iid-01"  # duplicate client_id
    pm["clients"][0]["rows"] = 999999       # incorrect count
    pm["clients"][0]["attack_rows"] = 999   # incorrect distribution
    pm_path.write_text(json.dumps(pm), encoding="utf-8")

    # Update checksums so PV20 doesn't mask other checks
    lines = [
        f"{_sha256_file(sdir / 'client_0.npy')}  client_0.npy",
        f"{_sha256_file(sdir / 'client_1.npy')}  client_1.npy",
    ]
    (sdir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = validate_b1_packed_scenario(sdir, idx_path)
    checks = {c.check_id: c for c in res["validation_report"].checks}
    assert checks["PV02"].status == ValidationStatus.FAIL.value
    assert checks["PV16"].status == ValidationStatus.FAIL.value
    assert checks["PV21"].status == ValidationStatus.FAIL.value


def test_equivalence_between_packed_and_legacy_validator(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path)
    packed_res = validate_b1_packed_scenario(sdir, idx_path)
    bundle = DataAdapter.load_b1_partition_dir(sdir, index_npz_path=idx_path)
    evidence = DataAdapter.load_b1_index_npz(idx_path, sources=SOURCES, classes=CLASSES)
    legacy_rep = validate_partitions(bundle, evidence, PartitionContract(data_source_type="REAL"))

    packed_checks = {c.check_id: c.status for c in packed_res["validation_report"].checks}
    legacy_checks = {c.check_id: c.status for c in legacy_rep.checks}
    for cid, status in legacy_checks.items():
        assert packed_checks[cid] == status, f"Mismatch on {cid}: packed={packed_checks[cid]}, legacy={status}"


def test_cli_exit_codes_and_mock_isolation(tmp_path):
    sdir, idx_path = _build_b1_v110_fixture(tmp_path / "sc")
    mock_dir = tmp_path / "mock_out"
    real_dir = tmp_path / "real_out"

    # Mock PASS -> 0
    assert main(["--mode", "mock", "--output-dir", str(mock_dir)]) == EXIT_OK
    mock_before = (mock_dir / "partition_audit.json").read_text(encoding="utf-8")

    # Real B1 PASS -> 0, does not touch mock_dir
    assert main([
        "--mode", "real",
        "--b1-scenario-dir", str(sdir),
        "--membership-file", str(idx_path),
        "--output-dir", str(real_dir),
    ]) == EXIT_OK
    assert (mock_dir / "partition_audit.json").read_text(encoding="utf-8") == mock_before

    # Real B1 missing membership -> NOT_VERIFIABLE (2)
    assert main([
        "--mode", "real",
        "--b1-scenario-dir", str(sdir),
        "--output-dir", str(tmp_path / "nv_out"),
    ]) == EXIT_NOT_VERIFIABLE

    # Real B1 partial coverage allowed -> WARNING (0)
    s_part, i_part = _build_b1_v110_fixture(tmp_path / "part", client_1_drop_last=True)
    assert main([
        "--mode", "real",
        "--b1-scenario-dir", str(s_part),
        "--membership-file", str(i_part),
        "--allow-partial-coverage",
        "--output-dir", str(tmp_path / "warn_out"),
    ]) == EXIT_OK

    # Real B1 missing dir -> INPUT_ERROR (3)
    assert main(["--mode", "real", "--b1-scenario-dir", str(tmp_path / "missing")]) == EXIT_INPUT_ERROR

    # Real B1 checksum fail -> FAIL (1)
    (sdir / "checksums.sha256").unlink()
    assert main([
        "--mode", "real",
        "--b1-scenario-dir", str(sdir),
        "--membership-file", str(idx_path),
        "--output-dir", str(tmp_path / "fail_out"),
    ]) == EXIT_FAIL


def test_packed_memory_scalability_200k_rows(tmp_path):
    """Verify packed engine processes 200k rows cleanly with vectorized arrays."""
    n = 200_000
    sdir = tmp_path / "scale"
    sdir.mkdir()
    src = np.zeros(n, dtype=np.uint8)
    line = np.arange(n, dtype=np.int32)
    split = np.zeros(n, dtype=np.uint8)
    cls = (line % 5).astype(np.uint8)
    label = (cls > 0).astype(np.uint8)

    idx_path = tmp_path / "scale_index.npz"
    np.savez_compressed(idx_path, src=src, line=line, split=split, label=label, cls=cls)

    keys = (src.astype(np.int64) << 32) | line.astype(np.int64)
    c0, c1 = keys[:100_000], keys[100_000:]
    np.save(sdir / "client_0.npy", c0)
    np.save(sdir / "client_1.npy", c1)
    (sdir / "checksums.sha256").write_text(
        f"{_sha256_file(sdir / 'client_0.npy')}  client_0.npy\n"
        f"{_sha256_file(sdir / 'client_1.npy')}  client_1.npy\n",
        encoding="utf-8",
    )
    pm = {
        "tool": "partition_data.py",
        "tool_version": "1.1.0",
        "dataset_version": "v1",
        "schema_version": "v1",
        "dataset": {"dataset_version": "v1", "schema_version": "v1", "dataset_identity_hash": "scale_hash"},
        "scenario": "scale_K2",
        "num_clients": 2,
        "input_index_fingerprint_sha256": compute_index_fingerprint_sha256(src, line, split, cls),
        "train_rows": n,
        "train_membership_hash_sha256": compute_membership_hash_sha256(keys),
        "classes": CLASSES,
        "sources": SOURCES,
        "clients": [
            {"client_id": "s-01", "file": "client_0.npy", "rows": 100_000, "membership_hash_sha256": compute_membership_hash_sha256(c0)},
            {"client_id": "s-02", "file": "client_1.npy", "rows": 100_000, "membership_hash_sha256": compute_membership_hash_sha256(c1)},
        ],
    }
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    with (sdir / "partition_stats.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "client_id", "rows", "attack_rows", "attack_ratio", "tv_to_global"] + CLASSES)
        for cid in ("s-01", "s-02"):
            writer.writerow(["scale_K2", cid, 100_000, 80_000, 0.8, 0.0, 20_000, 20_000, 20_000, 20_000, 20_000])
    res = validate_b1_packed_scenario(sdir, idx_path)
    assert res["validation_report"].overall_status == ValidationStatus.PASS.value
    assert res["validation_report"].total_partition_rows == n


def test_rev01_pv21_rejects_missing_null_malformed_mandatory_metadata(tmp_path):
    """REV-01: Missing, null, or malformed mandatory B1 v1.1.0 metadata must FAIL PV21."""
    # 1. Missing/null top-level and per-client mandatory fields + missing partition_stats.csv
    sdir, idx_path = _build_b1_v110_fixture(tmp_path / "missing_meta")
    pm_path = sdir / "partition_map.json"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    del pm["input_index_fingerprint_sha256"]
    pm["train_membership_hash_sha256"] = None
    pm["train_rows"] = True  # bool is malformed
    del pm["clients"][0]["membership_hash_sha256"]
    pm["clients"][1]["rows"] = "not-an-int"
    pm_path.write_text(json.dumps(pm), encoding="utf-8")
    (sdir / "partition_stats.csv").unlink()

    res = validate_b1_packed_scenario(sdir, idx_path)
    checks = {c.check_id: c for c in res["validation_report"].checks}
    assert checks["PV21"].status == ValidationStatus.FAIL.value
    assert checks["PV21"].evidence["error_count"] >= 6
    assert res["validation_report"].overall_status == ValidationStatus.FAIL.value

    # 2. Malformed SHA-256 string format in PV21
    sdir2, idx_path2 = _build_b1_v110_fixture(tmp_path / "malformed_hash")
    pm2_path = sdir2 / "partition_map.json"
    pm2 = json.loads(pm2_path.read_text(encoding="utf-8"))
    pm2["input_index_fingerprint_sha256"] = "not-a-valid-sha256"
    pm2["clients"][0]["membership_hash_sha256"] = "xyz"
    pm2_path.write_text(json.dumps(pm2), encoding="utf-8")

    res2 = validate_b1_packed_scenario(sdir2, idx_path2)
    checks2 = {c.check_id: c for c in res2["validation_report"].checks}
    assert checks2["PV21"].status == ValidationStatus.FAIL.value


def test_rev02_checksum_manifest_rejects_traversal_duplicates_and_bad_digests(tmp_path):
    """REV-02: _verify_checksums must reject absolute/traversal paths, duplicates, and invalid SHA-256."""
    outside = tmp_path / "outside.npy"
    np.save(outside, np.array([1, 2], dtype=np.int64))
    outside_sha = _sha256_file(outside)

    # 1. Path traversal & absolute path
    sdir, idx_path = _build_b1_v110_fixture(tmp_path / "trav")
    c0_sha = _sha256_file(sdir / "client_0.npy")
    c1_sha = _sha256_file(sdir / "client_1.npy")
    (sdir / "checksums.sha256").write_text(
        f"{c0_sha}  client_0.npy\n"
        f"{c1_sha}  client_1.npy\n"
        f"{outside_sha}  ../outside.npy\n"
        f"{outside_sha}  {outside}\n",
        encoding="utf-8",
    )
    res_trav = validate_b1_packed_scenario(sdir, idx_path)
    pv20_trav = {c.check_id: c for c in res_trav["validation_report"].checks}["PV20"]
    assert pv20_trav.status == ValidationStatus.FAIL.value
    assert len(pv20_trav.evidence["invalid_paths"]) == 2

    # 2. Duplicate filename entries
    sdir_dup, idx_dup = _build_b1_v110_fixture(tmp_path / "dup")
    c0_sha_d = _sha256_file(sdir_dup / "client_0.npy")
    c1_sha_d = _sha256_file(sdir_dup / "client_1.npy")
    (sdir_dup / "checksums.sha256").write_text(
        f"{c0_sha_d}  client_0.npy\n"
        f"{c0_sha_d}  ./client_0.npy\n"
        f"{c1_sha_d}  client_1.npy\n",
        encoding="utf-8",
    )
    res_dup = validate_b1_packed_scenario(sdir_dup, idx_dup)
    pv20_dup = {c.check_id: c for c in res_dup["validation_report"].checks}["PV20"]
    assert pv20_dup.status == ValidationStatus.FAIL.value
    assert "client_0.npy" in pv20_dup.evidence["duplicate_entries"]

    # 3. Invalid SHA-256 digest format
    sdir_bad, idx_bad = _build_b1_v110_fixture(tmp_path / "baddigest")
    (sdir_bad / "checksums.sha256").write_text(
        f"not_hex_64  client_0.npy\n{_sha256_file(sdir_bad / 'client_1.npy')}  client_1.npy\n",
        encoding="utf-8",
    )
    res_bad = validate_b1_packed_scenario(sdir_bad, idx_bad)
    pv20_bad = {c.check_id: c for c in res_bad["validation_report"].checks}["PV20"]
    assert pv20_bad.status == ValidationStatus.FAIL.value
    assert len(pv20_bad.evidence["invalid_digests"]) == 1

    # 4. Path traversal in partition_map.json client file
    sdir_pm, idx_pm = _build_b1_v110_fixture(tmp_path / "pm_trav")
    pm_p = sdir_pm / "partition_map.json"
    pm_obj = json.loads(pm_p.read_text(encoding="utf-8"))
    pm_obj["clients"][0]["file"] = "../outside.npy"
    pm_p.write_text(json.dumps(pm_obj), encoding="utf-8")
    res_pm = validate_b1_packed_scenario(sdir_pm, idx_pm)
    checks_pm = {c.check_id: c for c in res_pm["validation_report"].checks}
    assert checks_pm["PV03"].status == ValidationStatus.FAIL.value
    assert checks_pm["PV18"].status == ValidationStatus.FAIL.value
