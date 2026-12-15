"""Unit and integration tests for LocalClientDataset and create_client_dataloader (Phase 3D)."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from src.federated.client_materializer import materialize_b1_scenario
from src.federated.label_alignment import verify_client_label_alignment
from src.federated.local_dataloader import (
    LocalClientDataset,
    compute_dataloader_accounting,
    create_client_dataloader,
)
from tests.federated.test_client_materializer_and_alignment import _make_synthetic_workspace


def _materialize_synth(
    tmp_path: Path,
    *,
    c0_missing_rpm: bool = False,
    empty_c1: bool = False,
) -> tuple[Path, Path, Path, Path]:
    raw_dir, sdir, index_path = _make_synthetic_workspace(
        tmp_path, c0_missing_rpm=c0_missing_rpm, empty_c1=empty_c1
    )
    out_dir = tmp_path / "mat"
    res = materialize_b1_scenario(
        raw_dir,
        sdir,
        index_path,
        out_dir,
        allow_empty_client=empty_c1,
        expected_dataset_hash="a" * 64,
    )
    assert res["status"] == "PASS"
    return raw_dir, sdir, index_path, out_dir


def test_dataset_init_shapes_dtypes_and_mmap_isolation(tmp_path: Path) -> None:
    _, sdir, index_path, out_dir = _materialize_synth(tmp_path)
    cdir = out_dir / "client-00"
    ds = LocalClientDataset(
        cdir,
        expected_client_id="client-00",
        expected_scenario="synth_K2",
        expected_dataset_hash="a" * 64,
    )
    assert len(ds) == 5
    assert ds.n_k == 5
    assert ds.num_classes == 5
    assert isinstance(ds._x, np.memmap)

    x0, y0 = ds[0]
    assert x0.dtype == torch.float32 and x0.shape == (18,)
    assert y0.dtype == torch.int64 and y0.shape == ()

    # Negative indexing and out-of-bounds
    x_last, _ = ds[-1]
    assert torch.equal(x_last, ds[4][0])
    with pytest.raises(IndexError):
        _ = ds[5]
    with pytest.raises(TypeError):
        _ = ds[True]  # type: ignore[index]

    # Mutating returned tensor does not mutate read-only mmap artifact
    orig_val = float(np.load(cdir / "X.npy")[0, 0])
    x0[0] = -999.0
    assert float(np.load(cdir / "X.npy")[0, 0]) == orig_val

    # Integration check with Phase 2 alignment
    pm = json.loads((sdir / "partition_map.json").read_text(encoding="utf-8"))
    la = verify_client_label_alignment(cdir, index_npz_path=index_path, partition_map_client_meta=pm["clients"][0])
    assert la["overall_status"] == "PASS"


def test_binary_and_multiclass_without_x_duplication(tmp_path: Path) -> None:
    _, _, _, out_dir = _materialize_synth(tmp_path)
    cdir = out_dir / "client-00"
    ds_mc = LocalClientDataset(cdir, task_mode="multiclass")
    ds_bin = LocalClientDataset(cdir, task_mode="binary")
    assert ds_mc.num_classes == 5
    assert ds_bin.num_classes == 2
    assert len(ds_mc) == len(ds_bin)
    for i in range(len(ds_mc)):
        xm, ym = ds_mc[i]
        xb, yb = ds_bin[i]
        assert torch.equal(xm, xb)
        assert int(yb) == (1 if int(ym) != 0 else 0)


def test_missing_class_preserves_global_num_classes(tmp_path: Path) -> None:
    _, _, _, out_dir = _materialize_synth(tmp_path, c0_missing_rpm=True)
    ds = LocalClientDataset(out_dir / "client-00", task_mode="multiclass")
    assert ds.num_classes == 5
    labels = {int(ds[i][1]) for i in range(len(ds))}
    assert 4 not in labels  # rpm missing, num_classes remains 5


def test_empty_client_handling(tmp_path: Path) -> None:
    _, _, _, out_dir = _materialize_synth(tmp_path, empty_c1=True)
    cdir = out_dir / "client-01"
    with pytest.raises(ValueError, match="empty client"):
        LocalClientDataset(cdir, allow_empty_client=False)
    dl = create_client_dataloader(cdir, shuffle=True, batch_size=4, allow_empty_client=True)
    assert len(dl.dataset) == 0  # type: ignore[arg-type]
    assert list(dl) == []
    acct = compute_dataloader_accounting(0, 4, False)
    assert acct["num_batches"] == 0 and acct["processed_samples"] == 0


def test_fail_closed_missing_corrupted_and_mismatch_artifacts(tmp_path: Path) -> None:
    _, _, _, out_dir = _materialize_synth(tmp_path)
    cdir = out_dir / "client-00"

    # Wrong client/scenario/hash
    with pytest.raises(ValueError, match="expected client_id"):
        LocalClientDataset(cdir, expected_client_id="wrong")
    with pytest.raises(ValueError, match="expected scenario"):
        LocalClientDataset(cdir, expected_scenario="wrong")
    with pytest.raises(ValueError, match="dataset_identity_hash"):
        LocalClientDataset(cdir, expected_dataset_hash="b" * 64)

    # Invalid class ID (checksums disabled to isolate array bound check)
    y_orig = np.load(cdir / "y.npy")
    y_bad = y_orig.copy()
    y_bad[0] = 5
    np.save(cdir / "y.npy", y_bad)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        LocalClientDataset(cdir, verify_checksums=True)
    with pytest.raises(ValueError, match="invalid class IDs"):
        LocalClientDataset(cdir, verify_checksums=False)
    np.save(cdir / "y.npy", y_orig)

    # Wrong feature dim in X.npy
    x_orig = np.load(cdir / "X.npy")
    np.save(cdir / "X.npy", x_orig[:, :17])
    with pytest.raises(ValueError, match="invalid X.npy shape"):
        LocalClientDataset(cdir, verify_checksums=False)
    np.save(cdir / "X.npy", x_orig)

    # Wrong num_samples in manifest
    m_path = cdir / "client_manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m_bad = dict(m, num_samples=99)
    m_path.write_text(json.dumps(m_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid X.npy shape"):
        LocalClientDataset(cdir, verify_checksums=False)
    m_path.write_text(json.dumps(m), encoding="utf-8")

    # Corrupted NPY
    x_bytes = (cdir / "X.npy").read_bytes()
    (cdir / "X.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupted or unreadable"):
        LocalClientDataset(cdir, verify_checksums=False)
    (cdir / "X.npy").write_bytes(x_bytes)

    # Missing file
    (cdir / "keys.npy").unlink()
    with pytest.raises(FileNotFoundError):
        LocalClientDataset(cdir)


def test_dataloader_determinism_accounting_and_pickling(tmp_path: Path) -> None:
    _, _, _, out_dir = _materialize_synth(tmp_path)
    cdir = out_dir / "client-00"  # 5 rows

    # Deterministic shuffle
    dl1 = create_client_dataloader(cdir, batch_size=2, shuffle=True, seed=42)
    dl2 = create_client_dataloader(cdir, batch_size=2, shuffle=True, seed=42)
    dl3 = create_client_dataloader(cdir, batch_size=2, shuffle=True, seed=99)

    b1 = [(x.clone(), y.clone()) for x, y in dl1]
    b2 = [(x.clone(), y.clone()) for x, y in dl2]
    b3 = [(x.clone(), y.clone()) for x, y in dl3]
    assert len(b1) == 3
    assert [x.shape[0] for x, _ in b1] == [2, 2, 1]  # last incomplete batch
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(b1, b2))
    order1 = torch.cat([x[:, 0] for x, _ in b1])
    order3 = torch.cat([x[:, 0] for x, _ in b3])
    assert not torch.equal(order1, order3)

    # Batch size larger than dataset
    dl_big = create_client_dataloader(cdir, batch_size=32, shuffle=False)
    big_batches = list(dl_big)
    assert len(big_batches) == 1 and big_batches[0][0].shape == (5, 18)

    # Drop-last sample accounting
    dl_drop = create_client_dataloader(cdir, batch_size=2, shuffle=False, drop_last=True)
    drop_batches = list(dl_drop)
    assert len(drop_batches) == 2
    acct = compute_dataloader_accounting(len(dl_drop.dataset), 2, True)  # type: ignore[arg-type]
    assert acct == {
        "n_k": 5,
        "batch_size": 2,
        "drop_last": True,
        "num_batches": 2,
        "processed_samples": 4,
        "dropped_samples": 1,
    }

    # Windows spawn pickling safety for mmap Dataset
    ds = LocalClientDataset(cdir)
    restored: LocalClientDataset = pickle.loads(pickle.dumps(ds))
    assert restored._x is None
    rx, ry = restored[0]
    assert torch.equal(rx, ds[0][0]) and torch.equal(ry, ds[0][1])

    # Invalid factory args
    with pytest.raises(ValueError):
        create_client_dataloader(cdir, batch_size=0)
    with pytest.raises(ValueError):
        create_client_dataloader(cdir, num_workers=-1)
    with pytest.raises(ValueError):
        create_client_dataloader(cdir, task_mode="invalid")
