"""W4-C1 contract checks on synthetic fixtures and optional bounded HCRL input."""
import json
import os
from itertools import islice
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from src.dataloader import CANFrameDataset, create_dataloader
from src.w3_c1 import SOURCES, run_pipeline


ORDER = ["can_id_int", "dlc", *[f"data_{i}" for i in range(8)],
         *[f"payload_mask_{i}" for i in range(8)]]
TYPES = {"DoS_dataset.csv": "dos", "Fuzzy_dataset.csv": "fuzzy",
         "gear_dataset.csv": "gear", "RPM_dataset.csv": "rpm"}
CLASSES = ["normal", "dos", "fuzzy", "gear", "rpm"]


@pytest.fixture(scope="module", params=["binary", "multiclass"])
def exported(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("w4-contract")
    raw = root / "raw"
    raw.mkdir()
    for source_index, name in enumerate(SOURCES):
        lines = []
        for i in range(101):
            can_id, dlc = source_index * 1000 + i, i % 9
            payload = [f"{(i + j) % 256:02x}" for j in range(dlc)]
            flag = "T" if i % 3 == 0 else "R"
            if name.endswith(".csv"):
                lines.append(",".join([f"{i / 100:.2f}", f"{can_id:04x}", str(dlc), *payload, flag]))
            else:
                lines.append(f"Timestamp: {i / 100:.2f} ID: {can_id:04x} 000 DLC: {dlc} " + " ".join(payload))
        (raw / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = root / "run"
    run_pipeline(raw, run, batch_size=31, label_mode=request.param, strict=True)
    return run, request.param


@pytest.fixture
def editable(exported, tmp_path):
    run, mode = exported
    shutil.copytree(run / "train", tmp_path / "train")
    return tmp_path, mode


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_frame_contract_and_pairing(exported, split, shuffle):
    run, mode = exported
    loader = create_dataloader(run, split, batch_size=32, shuffle=shuffle,
                               generator=torch.Generator().manual_seed(2026))
    dataset = loader.dataset
    assert list(dataset.feature_order) == ORDER
    x_original, y_original = np.load(run / split / "X.npy"), np.load(run / split / "y.npy")
    seen, sizes = [], []
    # Independent oracle: ID encodes original source and physical row in the fixture.
    for x, y in loader:
        assert x.ndim == 2 and x.shape == (len(y), 18) and y.shape == (len(x),)
        assert x.dtype == torch.float32 and y.dtype == torch.int64
        assert torch.isfinite(x).all() and torch.all((0 <= y) & (y < dataset.num_classes))
        for row, label in zip(x.numpy(), y.tolist()):
            source_index, i = divmod(int(row[0]), 1000)
            attack_type = TYPES.get(SOURCES[source_index], "normal") if i % 3 == 0 else "normal"
            expected = CLASSES.index(attack_type) if mode == "multiclass" else int(attack_type != "normal")
            assert label == expected
            dlc = i % 9
            np.testing.assert_array_equal(row[1:], [dlc, *[(i + j) % 256 if j < dlc else 0 for j in range(8)],
                                                       *[int(j < dlc) for j in range(8)]])
        seen.extend(x[:, 0].tolist())
        sizes.append(len(x))
    assert sorted(seen) == sorted(x_original[:, 0].tolist())
    assert len(dataset) == len(x_original) == len(y_original)
    assert sizes[-1] == len(dataset) % 32 and 0 < sizes[-1] < 32
    if not shuffle:
        np.testing.assert_array_equal(torch.cat([x for x, _ in loader]).numpy(), x_original)
        np.testing.assert_array_equal(torch.cat([y for _, y in loader]).numpy(), y_original)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_sequence_pairing_shuffle_and_split_isolation(exported, split):
    run, _ = exported
    length = 4
    loader = create_dataloader(run, split, sequence_length=length, sequence_label="last",
                               batch_size=13, shuffle=True, generator=torch.Generator().manual_seed(4))
    metadata = pd.read_csv(run / split / "metadata.csv")
    original_x, original_y = np.load(run / split / "X.npy"), np.load(run / split / "y.npy")
    by_id = {int(row[0]): i for i, row in enumerate(original_x)}
    expected_starts = []
    # Independent boundary oracle: do not reuse the implementation's segment keys.
    for start in range(len(metadata) - length + 1):
        window = metadata.iloc[start:start + length]
        if (window.source_file.nunique() == 1 and window.source_line.diff().iloc[1:].eq(1).all()
                and window.timestamp.diff().iloc[1:].between(0, 1).all()):
            expected_starts.append(start)
    observed = []
    for x, y in loader:
        assert x.shape == (len(y), length, 18) and y.shape == (len(x),)
        assert x.dtype == torch.float32 and y.dtype == torch.int64
        for window, label in zip(x.numpy(), y.tolist()):
            start = by_id[int(window[0, 0])]
            np.testing.assert_array_equal(window, original_x[start:start + length])
            assert label == int(original_y[start + length - 1])
            observed.append(start)
    assert sorted(observed) == expected_starts


def _rewrite_metadata(run, transform):
    path = run / "train/metadata.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    transform(frame)
    frame.to_csv(path, index=False)


def test_gap_missing_line_and_equal_timestamp_boundaries(editable):
    run, _ = editable
    def change(meta):
        source = meta.source_file == meta.source_file.iloc[0]
        # Equal timestamp is continuous. A gap >1s and a skipped physical line break windows.
        meta.loc[1, "timestamp"] = meta.loc[0, "timestamp"]
        meta.loc[source & (meta.index >= 10), "timestamp"] += 2
        meta.loc[source & (meta.index >= 20), "source_line"] += 1
    _rewrite_metadata(run, change)
    dataset = CANFrameDataset(run, "train", sequence_length=3, sequence_label="last")
    first_ids = [int(dataset[i][0][0, 0]) % 1000 for i in range(len(dataset))
                 if int(dataset[i][0][0, 0]) < 1000]
    assert 0 in first_ids
    assert not {8, 9, 18, 19}.intersection(first_ids)
    assert {7, 10, 17, 20}.issubset(first_ids)


def test_seed_and_no_write_through(exported):
    run, _ = exported
    def ids():
        return torch.cat([x[:, 0] for x, _ in create_dataloader(
            run, "train", shuffle=True, generator=torch.Generator().manual_seed(12))])
    assert torch.equal(ids(), ids())
    dataset = CANFrameDataset(run, "train")
    before = np.load(run / "train/X.npy")[0].copy()
    x, _ = dataset[0]
    x.fill_(-123)
    np.testing.assert_array_equal(dataset[0][0].numpy(), before)
    np.testing.assert_array_equal(np.load(run / "train/X.npy")[0], before)
    assert torch.equal(dataset[-1][0], dataset[len(dataset) - 1][0])
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_float32_extended_id_rounding(editable):
    run, _ = editable
    path = run / "train/X.npy"
    x = np.load(path)
    x[0, 0] = np.float32(0x1fffffff)
    np.save(path, x)
    assert CANFrameDataset(run, "train")[0][0][0].item() == 536870912


def test_empty_split_and_too_short_sequence(tmp_path):
    run = tmp_path / "run"
    run_pipeline(Path(__file__).parent / "fixtures/raw", run)
    for shuffle in (False, True):
        loader = create_dataloader(run, "val", shuffle=shuffle)
        assert len(loader.dataset) == len(loader) == 0 and list(loader) == []
    loader = create_dataloader(run, "train", sequence_length=100, sequence_label="last", shuffle=True)
    assert len(loader.dataset) == 0 and list(loader) == []


@pytest.mark.parametrize("filename", ["X.npy", "y.npy", "report.json", "metadata.csv"])
def test_missing_file(editable, filename):
    run, _ = editable
    (run / "train" / filename).unlink()
    with pytest.raises(FileNotFoundError):
        create_dataloader(run, "train")


@pytest.mark.parametrize("case,match", [
    ("x_shape", "shape"), ("y_shape", "shape"), ("length", "shape"),
    ("x_dtype", "dtype"), ("y_dtype", "dtype"), ("nan", "finite"), ("inf", "finite"),
    ("negative_label", "outside"), ("large_label", "outside"), ("fraction", "integer-valued"),
    ("dlc", "invalid"), ("byte", "invalid"), ("mask", "invalid"), ("padding", "invalid"),
    ("can_id", "invalid"), ("can_id_large", "invalid"),
])
def test_invalid_tensors(editable, case, match):
    run, mode = editable
    folder = run / "train"
    x, y = np.load(folder / "X.npy"), np.load(folder / "y.npy")
    if case == "x_shape":
        x = x[:, :-1]
    elif case == "y_shape":
        y = y[:, None]
    elif case == "length":
        y = y[:-1]
    elif case == "x_dtype":
        x = x.astype(np.float64)
    elif case == "y_dtype":
        y = y.astype(np.float32)
    elif case in ("negative_label", "large_label"):
        y[0] = -1 if case == "negative_label" else (2 if mode == "binary" else 5)
    else:
        column, value = {"nan": (0, np.nan), "inf": (0, np.inf), "fraction": (2, 0.5),
                         "dlc": (1, 9), "byte": (2, 256), "mask": (10, 2),
                         "padding": (2, 1), "can_id": (0, -1), "can_id_large": (0, 536870976)}[case]
        x[0, column] = value
    np.save(folder / "X.npy", x)
    np.save(folder / "y.npy", y)
    with pytest.raises(ValueError, match=match):
        create_dataloader(run, "train")


@pytest.mark.parametrize("case,match", [
    ("feature_order", "feature_order"), ("profile", "profile"), ("mapping", "label_mapping"),
    ("report_rows", "report.json"), ("meta_label", "mapped_label"),
    ("meta_length", "columns/rows"), ("meta_missing", "columns/rows"),
    ("meta_attack", "attack_type"), ("meta_attack_mismatch", "attack_type"),
    ("meta_split", "another split"), ("line_order", "observation order"),
    ("timestamp", "observation order"), ("negative_time", "timestamp"), ("line", "source_line"),
    ("duplicate", "source_line"), ("missing_value", "missing values"),
])
def test_invalid_contract_or_metadata(editable, case, match):
    run, _ = editable
    path = run / "train/report.json"
    report = json.loads(path.read_text())
    if case == "feature_order":
        report["feature_order"] = list(reversed(ORDER))
    elif case == "profile":
        report["profile"] = "baseline_a_23"
    elif case == "mapping":
        report["label_mapping"]["mapping"]["normal"] = 99
    elif case == "report_rows":
        report["rows"] += 1
    else:
        meta_path = run / "train/metadata.csv"
        meta = pd.read_csv(meta_path)
        if case == "meta_label":
            meta.loc[0, "mapped_label"] = 1 - meta.loc[0, "mapped_label"]
        elif case == "meta_length":
            meta = meta.iloc[:-1]
        elif case == "meta_missing":
            meta = meta.drop(columns="source_line")
        elif case == "meta_attack":
            meta.loc[0, "attack_type"] = "unknown"
        elif case == "meta_attack_mismatch":
            meta.loc[0, "attack_type"] = "normal"
        elif case == "meta_split":
            meta["split"] = "val"
        elif case == "timestamp":
            meta.loc[2, "timestamp"] = 0.005
        elif case == "negative_time":
            meta.loc[0, "timestamp"] = -1
        elif case == "line":
            meta.loc[0, "source_line"] = 0
        elif case == "line_order":
            meta.loc[[0, 1], "source_line"] = [2, 1]
        elif case == "duplicate":
            meta.loc[1, "source_line"] = meta.loc[0, "source_line"]
        elif case == "missing_value":
            meta.loc[0, "source_file"] = None
        meta.to_csv(meta_path, index=False)
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=match):
        CANFrameDataset(run, "train")


@pytest.mark.parametrize("kwargs,match", [
    ({"batch_size": 0}, "batch_size"), ({"batch_size": True}, "batch_size"),
    ({"sequence_length": 0}, "sequence_length"), ({"sequence_length": 1.5}, "sequence_length"),
    ({"sequence_length": 3}, "sequence_label"),
    ({"sequence_length": 3, "sequence_label": "majority"}, "sequence_label"),
])
def test_invalid_options(exported, kwargs, match):
    with pytest.raises(ValueError, match=match):
        create_dataloader(exported[0], "train", **kwargs)


def test_invalid_split(exported):
    with pytest.raises(ValueError, match="split"):
        create_dataloader(exported[0], "all")


@pytest.mark.skipif("SGOD_HCRL_RAW" not in os.environ,
                    reason="Set SGOD_HCRL_RAW to run a bounded real HCRL smoke test")
def test_real_prefix_dataloader(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in SOURCES:
        with (Path(os.environ["SGOD_HCRL_RAW"]) / name).open("rb") as src, (raw / name).open("xb") as dst:
            dst.writelines(islice(src, 3000))
    run = tmp_path / "run"
    summary = run_pipeline(raw, run, strict=True)
    clean = pd.read_csv(run / "clean/frames.csv", dtype=str).set_index(["source_file", "source_line"])
    counts = {}
    for split in ("train", "val", "test"):
        meta = pd.read_csv(run / split / "metadata.csv", dtype={"source_line": str})
        rows = clean.loc[list(zip(meta.source_file, meta.source_line))]
        loader = create_dataloader(run, split, batch_size=127)
        x = torch.cat([x for x, _ in loader]).numpy()
        y = torch.cat([y for _, y in loader]).numpy()
        np.testing.assert_array_equal(y, rows.label.astype(np.int64))
        np.testing.assert_array_equal(x[:, 0], rows.can_id.map(lambda value: int(value, 16)))
        assert len(x) == summary["splits"][split]
        sequence_loader = create_dataloader(run, split, sequence_length=4, sequence_label="last", batch_size=127)
        expected = []
        for start in range(len(meta) - 3):
            window = meta.iloc[start:start + 4]
            if (window.source_file.nunique() == 1
                    and window.source_line.astype(int).diff().iloc[1:].eq(1).all()
                    and window.timestamp.diff().iloc[1:].between(0, 1).all()):
                expected.append(start)
        observed = 0
        for windows, labels in sequence_loader:
            assert windows.shape[1:] == (4, 18)
            for window, label, start in zip(windows, labels, expected[observed:]):
                np.testing.assert_array_equal(window.numpy(), x[start:start + 4])
                assert label.item() == y[start + 3]
                observed += 1
        assert observed == len(expected) == len(sequence_loader.dataset)
        counts[split] = {"frames": len(x), "windows_L4": observed}
    print("Real HCRL prefix (3000 physical lines/source):", counts)
