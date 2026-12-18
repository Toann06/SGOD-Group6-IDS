"""Tests for W04-B1 partition_map.json / .npy / index.npz adapter compatibility."""

from __future__ import annotations

import json
import numpy as np
import pytest

from src.federated.contracts import (
    DataAdapter,
    PartitionContract,
    ValidationStatus,
    parse_observation_id,
)
from src.federated.partition_validator import validate_partitions


def test_zero_based_source_line_accepted_and_negative_rejected():
    obs_ok, err_ok = parse_observation_id({"source_file": "DoS_dataset.csv", "source_line": 0})
    assert obs_ok == ("DoS_dataset.csv", 0)
    assert err_ok is None

    obs_bad, err_bad = parse_observation_id({"source_file": "DoS_dataset.csv", "source_line": -1})
    assert obs_bad is None
    assert err_bad == "source_line_must_be_non_negative"


def _write_synthetic_b1_scenario(tmp_path, include_versions=True, leak_test_into_c0=False):
    sdir = tmp_path / "iid_K2_seed42"
    sdir.mkdir(parents=True, exist_ok=True)
    sources = ["DoS_dataset.csv", "normal_run_data.txt"]

    # Build index.npz: 4 train rows (lines 0..3 of DoS), 1 test row (line 4 of DoS)
    src = np.array([0, 0, 0, 0, 0], dtype=np.uint8)
    line = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    label = np.array([0, 1, 0, 1, 0], dtype=np.uint8)
    cls = np.array([0, 1, 0, 1, 0], dtype=np.uint8)
    split = np.array([0, 0, 0, 0, 2], dtype=np.uint8)  # 0=train, 2=test
    idx_path = tmp_path / "index.npz"
    np.savez_compressed(idx_path, src=src, line=line, label=label, cls=cls, split=split)

    c0_lines = [0, 1, 4] if leak_test_into_c0 else [0, 1]
    c0_keys = np.array([(0 << 32) | ln for ln in c0_lines], dtype=np.int64)
    c1_keys = np.array([(0 << 32) | ln for ln in [2, 3]], dtype=np.int64)
    np.save(sdir / "client_0.npy", c0_keys)
    np.save(sdir / "client_1.npy", c1_keys)

    pm = {
        "tool": "partition_data.py",
        "tool_version": "1.0.0",
        "scenario": "iid_K2_seed42",
        "mode": "iid",
        "num_clients": 2,
        "seed": 42,
        "sources": sources,
        "classes": ["normal", "dos", "fuzzy", "gear", "rpm"],
        "clients": [
            {"client_id": "iid-01", "file": "client_0.npy"},
            {"client_id": "iid-02", "file": "client_1.npy"},
        ],
    }
    if include_versions:
        pm["dataset_version"] = "v1"
        pm["schema_version"] = "v1"
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    return sdir, idx_path


def test_b1_adapter_clean_and_leakage_detection(tmp_path):
    sdir, idx_path = _write_synthetic_b1_scenario(tmp_path, include_versions=True, leak_test_into_c0=False)
    bundle = DataAdapter.load_b1_partition_dir(sdir, index_npz_path=idx_path)
    evidence = DataAdapter.load_b1_index_npz(
        idx_path, sources=["DoS_dataset.csv", "normal_run_data.txt"]
    )
    contract = PartitionContract(data_source_type="REAL")
    report = validate_partitions(bundle, evidence, contract)
    assert report.overall_status == ValidationStatus.PASS.value

    # Test leakage detection when test key is in client_0.npy
    sdir_leak, idx_leak = _write_synthetic_b1_scenario(
        tmp_path / "leak", include_versions=True, leak_test_into_c0=True
    )
    b_leak = DataAdapter.load_b1_partition_dir(sdir_leak, index_npz_path=idx_leak)
    e_leak = DataAdapter.load_b1_index_npz(
        idx_leak, sources=["DoS_dataset.csv", "normal_run_data.txt"]
    )
    rep_leak = validate_partitions(b_leak, e_leak, contract)
    checks = {c.check_id: c for c in rep_leak.checks}
    assert rep_leak.overall_status == ValidationStatus.FAIL.value
    assert checks["PV06"].status == ValidationStatus.FAIL.value


def test_b1_adapter_detects_missing_version_metadata_and_missing_npy(tmp_path):
    sdir, idx_path = _write_synthetic_b1_scenario(tmp_path, include_versions=False)
    bundle = DataAdapter.load_b1_partition_dir(sdir, index_npz_path=idx_path)
    evidence = DataAdapter.load_b1_index_npz(
        idx_path, sources=["DoS_dataset.csv", "normal_run_data.txt"]
    )
    report = validate_partitions(bundle, evidence, PartitionContract(data_source_type="REAL"))
    checks = {c.check_id: c for c in report.checks}
    assert checks["PV14"].status == ValidationStatus.FAIL.value
    assert checks["PV15"].status == ValidationStatus.FAIL.value

    # Remove client_0.npy -> fail-closed FileNotFoundError
    (sdir / "client_0.npy").unlink()
    with pytest.raises(FileNotFoundError):
        DataAdapter.load_b1_partition_dir(sdir)
