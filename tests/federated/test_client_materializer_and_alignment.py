"""Unit and edge-case tests for Phase 2 client materializer and label alignment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.federated.client_materializer import (
    convert_c1_line_to_b1,
    materialize_b1_scenario,
    parse_raw_hcrl_line,
)
from src.federated.label_alignment import verify_client_label_alignment
from src.federated.packed_validator import (
    DEFAULT_CLASSES,
    DEFAULT_SOURCES,
    compute_index_fingerprint_sha256,
    compute_membership_hash_sha256,
)
from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_workspace(
    tmp_path: Path,
    *,
    c0_missing_rpm: bool = False,
    empty_c1: bool = False,
) -> tuple[Path, Path, Path]:
    """Create deterministic synthetic 5-source raw files, index.npz, and B1 partition dir."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # 3 lines per source (0..2); 15 total rows
    csv_rows = {
        "DoS_dataset.csv": [
            "100.001,0316,8,05,20,00,ff,10,00,00,00,R",
            "100.002,0000,8,00,00,00,00,00,00,00,00,T",  # dos (cls=1)
            "100.003,0316,4,01,02,03,04,R",  # val row
        ],
        "Fuzzy_dataset.csv": [
            "101.001,0153,8,11,22,33,44,55,66,77,88,T",  # fuzzy (cls=2)
            "101.002,0153,2,aa,bb,R",
            "101.003,0153,8,00,00,00,00,00,00,00,00,T",  # test row
        ],
        "gear_dataset.csv": [
            "102.001,043f,8,01,02,03,04,05,06,07,08,T",  # gear (cls=3)
            "102.002,043f,8,10,20,30,40,50,60,70,80,R",
            "102.003,043f,8,00,00,00,00,00,00,00,00,R",  # purged row
        ],
        "RPM_dataset.csv": [
            "103.001,0316,8,aa,bb,cc,dd,ee,ff,00,11,T",  # rpm (cls=4)
            "103.002,0316,8,12,34,56,78,9a,bc,de,f0,R",
            "103.003,0316,8,00,00,00,00,00,00,00,00,R",  # excluded row
        ],
    }
    for name, lines in csv_rows.items():
        (raw_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    normal_lines = [
        "Timestamp: 104.001 ID: 018f 000 DLC: 8 01 02 03 04 05 06 07 08",
        "Timestamp: 104.002 ID: 018f 000 DLC: 3 aa bb cc",
        "Timestamp: 104.003 ID: 018f 000 DLC: 0",  # val row
    ]
    (raw_dir / "normal_run_data.txt").write_text("\n".join(normal_lines) + "\n", encoding="utf-8")

    # Build index arrays matching exact 0-based lines
    src_l, line_l, lbl_l, cls_l, spl_l = [], [], [], [], []
    # split codes: 0=train, 1=val, 2=test, 3=purged, 4=excluded_shared_tail
    expected_meta = {
        (0, 0): (0, 0, 0),
        (0, 1): (1, 1, 0),
        (0, 2): (0, 0, 1),
        (1, 0): (1, 2, 0),
        (1, 1): (0, 0, 0),
        (1, 2): (1, 2, 2),
        (2, 0): (1, 3, 0),
        (2, 1): (0, 0, 0),
        (2, 2): (0, 0, 3),
        (3, 0): (1, 4, 0),
        (3, 1): (0, 0, 0),
        (3, 2): (0, 0, 4),
        (4, 0): (0, 0, 0),
        (4, 1): (0, 0, 0),
        (4, 2): (0, 0, 1),
    }
    for sid in range(5):
        for ln in range(3):
            b, c, sp = expected_meta[(sid, ln)]
            src_l.append(sid)
            line_l.append(ln)
            lbl_l.append(b)
            cls_l.append(c)
            spl_l.append(sp)

    src = np.asarray(src_l, dtype=np.uint8)
    line = np.asarray(line_l, dtype=np.int32)
    label = np.asarray(lbl_l, dtype=np.uint8)
    cls = np.asarray(cls_l, dtype=np.uint8)
    split = np.asarray(spl_l, dtype=np.uint8)

    index_path = tmp_path / "index.npz"
    np.savez_compressed(index_path, src=src, line=line, label=label, cls=cls, split=split)
    fp = compute_index_fingerprint_sha256(src, line, split, cls)

    def _pack(sid: int, ln: int) -> int:
        return (sid << 32) | ln

    if empty_c1:
        c0_keys = np.sort(
            np.asarray([_pack(s, l) for (s, l), (_, _, sp) in expected_meta.items() if sp == 0], dtype=np.int64)
        )
        c1_keys = np.zeros((0,), dtype=np.int64)
    elif c0_missing_rpm:
        # c0 gets all train except rpm (3,0); c1 gets (3,0) + (4,1)
        c0_keys = np.sort(
            np.asarray(
                [_pack(0, 0), _pack(0, 1), _pack(1, 0), _pack(1, 1), _pack(2, 0), _pack(2, 1), _pack(3, 1), _pack(4, 0)],
                dtype=np.int64,
            )
        )
        c1_keys = np.sort(np.asarray([_pack(3, 0), _pack(4, 1)], dtype=np.int64))
    else:
        c0_keys = np.sort(np.asarray([_pack(0, 0), _pack(0, 1), _pack(1, 0), _pack(2, 0), _pack(4, 0)], dtype=np.int64))
        c1_keys = np.sort(np.asarray([_pack(1, 1), _pack(2, 1), _pack(3, 0), _pack(3, 1), _pack(4, 1)], dtype=np.int64))

    sdir = tmp_path / "scenario"
    sdir.mkdir()
    np.save(sdir / "client_0.npy", c0_keys)
    np.save(sdir / "client_1.npy", c1_keys)

    cs_lines = [
        f"{_sha256(sdir / 'client_0.npy')}  client_0.npy",
        f"{_sha256(sdir / 'client_1.npy')}  client_1.npy",
    ]
    (sdir / "checksums.sha256").write_text("\n".join(cs_lines) + "\n", encoding="utf-8")

    def _client_meta(cid: str, fname: str, keys: np.ndarray) -> dict:
        c_bins = {c: 0 for c in DEFAULT_CLASSES}
        s_bins = {str(s): 0 for s in range(len(DEFAULT_SOURCES))}
        for k in keys:
            sid, ln = int(k >> 32), int(k & 0xFFFFFFFF)
            _, c_id, _ = expected_meta[(sid, ln)]
            c_bins[DEFAULT_CLASSES[c_id]] += 1
            s_bins[str(sid)] += 1
        return {
            "client_id": cid,
            "file": fname,
            "rows": int(len(keys)),
            "rows_by_class": c_bins,
            "rows_by_source_id": s_bins,
            "membership_hash_sha256": compute_membership_hash_sha256(keys),
        }

    pm = {
        "scenario": "synth_K2",
        "dataset": {"dataset_identity_hash": "a" * 64},
        "input_index_fingerprint_sha256": fp,
        "num_clients": 2,
        "clients": [
            _client_meta("client-00", "client_0.npy", c0_keys),
            _client_meta("client-01", "client_1.npy", c1_keys),
        ],
    }
    (sdir / "partition_map.json").write_text(json.dumps(pm, indent=2), encoding="utf-8")
    return raw_dir, sdir, index_path


def test_valid_materialization_and_label_alignment(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "out"
    res = materialize_b1_scenario(raw_dir, sdir, index_path, out_dir, expected_dataset_hash="a" * 64)
    assert res["status"] == "PASS"
    assert res["total_rows_materialized"] == 10

    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    for idx, c_meta in enumerate(pm["clients"]):
        cdir = out_dir / c_meta["client_id"]
        x = np.load(cdir / "X.npy")
        y = np.load(cdir / "y.npy")
        assert x.dtype == np.float32 and x.shape == (c_meta["rows"], 18)
        assert y.dtype == np.int64 and y.shape == (c_meta["rows"],)
        la = verify_client_label_alignment(
            cdir,
            index_npz_path=index_path,
            partition_map_client_meta=c_meta,
            expected_client_keys_path=sdir / f"client_{idx}.npy",
        )
        assert la["overall_status"] == "PASS"


def test_deterministic_reproducibility(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    materialize_b1_scenario(raw_dir, sdir, index_path, out1)
    materialize_b1_scenario(raw_dir, sdir, index_path, out2)
    m1 = json.loads((out1 / "client-00" / "client_manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((out2 / "client-00" / "client_manifest.json").read_text(encoding="utf-8"))
    assert m1["artifact_sha256"] == m2["artifact_sha256"]


def test_missing_class_preserves_global_num_classes(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path, c0_missing_rpm=True)
    out_dir = tmp_path / "out"
    materialize_b1_scenario(raw_dir, sdir, index_path, out_dir)
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    la = verify_client_label_alignment(
        out_dir / "client-00",
        index_npz_path=index_path,
        partition_map_client_meta=pm["clients"][0],
    )
    assert la["overall_status"] == "PASS"
    assert la["class_counts"]["rpm"] == 0
    manifest = json.loads((out_dir / "client-00" / "client_manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_classes"] == 5


def test_tampered_label_detected_never_repaired(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "out"
    materialize_b1_scenario(raw_dir, sdir, index_path, out_dir)
    cdir = out_dir / "client-00"
    y = np.load(cdir / "y.npy")
    y[0] = (y[0] + 1) % 5
    np.save(cdir / "y.npy", y)
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    la = verify_client_label_alignment(cdir, index_npz_path=index_path, partition_map_client_meta=pm["clients"][0])
    assert la["overall_status"] == "FAIL"
    assert any(c["check_id"] == "LA04" and c["status"] == "FAIL" for c in la["checks"])


def test_rejects_unknown_key_and_missing_raw_line(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    # Out-of-bounds line in index + client_0
    with np.load(index_path) as z:
        d = {k: z[k].copy() for k in z.files}
    d["line"][0] = 999
    np.savez_compressed(index_path, **d)
    bad_key = np.asarray([(0 << 32) | 999], dtype=np.int64)
    np.save(sdir / "client_0.npy", bad_key)
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    pm["input_index_fingerprint_sha256"] = None
    pm["clients"][0]["rows"] = 1
    pm["clients"][0]["membership_hash_sha256"] = compute_membership_hash_sha256(bad_key)
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    (sdir / "checksums.sha256").unlink()
    with pytest.raises(ValueError, match="Missing source_line 999"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out")


def test_rejects_duplicate_and_cross_client_overlap(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    (sdir / "checksums.sha256").unlink()
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))

    # Duplicate intra-client
    k0 = np.load(sdir / "client_0.npy")
    dup = np.sort(np.append(k0, k0[0]))
    np.save(sdir / "client_0.npy", dup)
    pm["clients"][0]["rows"] = len(dup)
    pm["clients"][0]["membership_hash_sha256"] = compute_membership_hash_sha256(dup)
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_dup")

    # Cross-client overlap
    np.save(sdir / "client_0.npy", k0)
    pm["clients"][0]["rows"] = len(k0)
    pm["clients"][0]["membership_hash_sha256"] = compute_membership_hash_sha256(k0)
    k1 = np.sort(np.append(np.load(sdir / "client_1.npy"), k0[0]))
    np.save(sdir / "client_1.npy", k1)
    pm["clients"][1]["rows"] = len(k1)
    pm["clients"][1]["membership_hash_sha256"] = compute_membership_hash_sha256(k1)
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_ov")


def test_rejects_val_test_leakage_and_checksum_mismatch(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    # Checksum mismatch first
    k0 = np.load(sdir / "client_0.npy")
    np.save(sdir / "client_0.npy", k0[::-1])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_cs")

    # Val leakage ((0, 2) is val)
    (sdir / "checksums.sha256").unlink()
    leaked = np.sort(np.append(k0, (0 << 32) | 2))
    np.save(sdir / "client_0.npy", leaked)
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    pm["clients"][0]["rows"] = len(leaked)
    pm["clients"][0]["membership_hash_sha256"] = compute_membership_hash_sha256(leaked)
    (sdir / "partition_map.json").write_text(json.dumps(pm), encoding="utf-8")
    with pytest.raises(ValueError, match="Split leakage"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_leak")


def test_empty_client_policy(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path, empty_c1=True)
    with pytest.raises(ValueError, match="Empty client partition"):
        materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_no_empty")
    res = materialize_b1_scenario(raw_dir, sdir, index_path, tmp_path / "out_ok", allow_empty_client=True)
    assert res["status"] == "PASS"
    la = verify_client_label_alignment(tmp_path / "out_ok" / "client-01", index_npz_path=index_path)
    assert la["overall_status"] == "NOT_VERIFIABLE"  # no partition_map_client_meta passed


def test_schema_mismatch_and_not_verifiable(tmp_path: Path) -> None:
    raw_dir, sdir, index_path = _make_synthetic_workspace(tmp_path)
    out_dir = tmp_path / "out"
    materialize_b1_scenario(raw_dir, sdir, index_path, out_dir)
    cdir = out_dir / "client-00"

    # Missing index -> NOT_VERIFIABLE
    la_nv = verify_client_label_alignment(cdir, index_npz_path=tmp_path / "nonexistent.npz")
    assert la_nv["overall_status"] == "NOT_VERIFIABLE"

    # Feature order mismatch -> FAIL
    manifest_p = cdir / "client_manifest.json"
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    m["feature_order"] = list(reversed(FRAME_FEATURES_WITH_ID))
    manifest_p.write_text(json.dumps(m), encoding="utf-8")
    la_fail = verify_client_label_alignment(cdir, index_npz_path=index_path)
    assert la_fail["overall_status"] == "FAIL"


def test_source_line_conversion_and_malformed_raw_fail_closed() -> None:
    assert convert_c1_line_to_b1(1) == 0
    with pytest.raises(ValueError):
        convert_c1_line_to_b1(0)
    with pytest.raises(ValueError):
        convert_c1_line_to_b1(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid hex byte"):
        parse_raw_hcrl_line("100.0,0316,2,zz,00,R", "DoS_dataset.csv", 0)
    with pytest.raises(ValueError, match="missing flag"):
        parse_raw_hcrl_line("100.0,0316,4,01,02,R", "DoS_dataset.csv", 0)
    with pytest.raises(ValueError, match="payload count"):
        parse_raw_hcrl_line("Timestamp: 104.0 ID: 018f 000 DLC: 4 01 02", "normal_run_data.txt", 0)
