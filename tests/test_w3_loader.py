import importlib.util
import json
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.preprocessing.feature_extraction import EXCLUDED_FIELDS, FRAME_FEATURES_WITH_ID
from src.preprocessing.segment_utils import GAP_SECONDS
from src.w3_c1 import MULTICLASS, SOURCES, SPLITS, run_pipeline
from src.w3_loader import W3Dataset


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    base = tmp_path_factory.mktemp("loader")
    raw = base / "raw"
    raw.mkdir()
    for number, source in enumerate(SOURCES):
        lines = []
        for i in range(121):
            # A missing physical observation and a >1s gap lie inside Train.
            if i == 5:
                lines.append("invalid")
            ts = i * 0.125 + (2 if i >= 18 else 0)
            can_id = f"{number * 128 + i:04x}"
            if source.endswith(".txt"):
                lines.append(f"Timestamp: {ts} ID: {can_id} 000 DLC: 1 {i:02x}")
            else:
                flag = "R" if i % 3 else "T"
                lines.append(f"{ts},{can_id},1,{i:02x},{flag}")
        (raw / source).write_text("\n".join(lines), encoding="utf-8")
    run = base / "export"
    run_pipeline(raw, run, label_mode="multiclass", batch_size=13)
    return run


@pytest.fixture(scope="module")
def real_export(tmp_path_factory):
    if "SGOD_HCRL_RAW" not in os.environ:
        pytest.skip("Set SGOD_HCRL_RAW to the five HCRL source files")
    base = tmp_path_factory.mktemp("hcrl")
    raw = base / "raw"
    raw.mkdir()
    for name in SOURCES:
        with (Path(os.environ["SGOD_HCRL_RAW"]) / name).open("rb") as src:
            with (raw / name).open("xb") as dst:
                dst.writelines(islice(src, 3000))
    run = base / "export"
    report = run_pipeline(raw, run, strict=True, label_mode="multiclass")
    assert report["clean"] == {"input": 15000, "valid": 15000, "invalid": 0}
    return run


def check_batches(run, split, length):
    folder = run / split
    x, y = np.load(folder / "X.npy"), np.load(folder / "y.npy")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    labels, counts = np.unique(y, return_counts=True)
    assert report["label_counts"] == {str(k): int(v) for k, v in zip(labels, counts)}
    assert report["X_shape"] == list(x.shape) and report["y_shape"] == list(y.shape)
    assert report["X_dtype"] == str(x.dtype) and report["y_dtype"] == str(y.dtype)
    # Use the exporter's IAT reset markers as an independent window oracle.
    resets = pd.read_csv(folder / "timing.csv")["iat"].isna().to_numpy()
    width = length or 1
    starts = [i for i in range(len(x) - width + 1) if not resets[i + 1:i + width].any()]
    ds = W3Dataset(run, split, sequence_length=length)
    assert len(ds) == len(starts)
    seen = 0
    for xb, yb in DataLoader(ds, batch_size=37, shuffle=False):
        selected = np.array(starts[seen:seen + 37])
        indices = selected if length is None else selected[:, None] + np.arange(width)
        assert xb.dtype == torch.float32 and yb.dtype == torch.int64
        assert torch.isfinite(xb).all()
        np.testing.assert_array_equal(xb.numpy(), x[indices])
        np.testing.assert_array_equal(yb.numpy(), y[selected + width - 1])
        seen += len(yb)
    assert seen == len(starts)
    with pytest.raises(IndexError):
        ds[len(ds)]
    return seen


@pytest.mark.parametrize("length", [None, 1, 4, 150])
def test_batches_and_boundaries(synthetic, length):
    identities = set()
    for split in SPLITS:
        meta = pd.read_csv(synthetic / split / "metadata.csv")
        keys = set(zip(meta.source_file, meta.source_line))
        assert len(keys) == len(meta) and identities.isdisjoint(keys)
        identities.update(keys)
        n = check_batches(synthetic, split, length)
        assert (n == 0) == (length == 150)


def test_real_loader(real_export):
    # The tracked B2 sample identifies individual frames by original source and line.
    known = pd.read_csv(ROOT / "data/samples/b2/sample_10.csv", dtype=str, keep_default_na=False)
    matched = set()
    identities = set()
    train_iat = pd.read_csv(real_export / "train/timing.csv")["iat"].dropna().to_numpy()
    scaler = json.loads((real_export / "scaler.json").read_text(encoding="utf-8"))
    assert scaler["fit_split"] == "train" and scaler["n_samples_seen"] == len(train_iat)
    np.testing.assert_allclose([scaler["mean"], scaler["var"], scaler["scale"]],
                               [train_iat.mean(), train_iat.var(), train_iat.std()])
    for split in SPLITS:
        meta = pd.read_csv(real_export / split / "metadata.csv")
        keys = set(zip(meta.source_file, meta.source_line))
        assert len(keys) == len(meta) and identities.isdisjoint(keys)
        identities.update(keys)
        timing = pd.read_csv(real_export / split / "timing.csv")
        np.testing.assert_allclose(timing.iat_scaled, (timing["iat"] - train_iat.mean()) / train_iat.std(),
                                   equal_nan=True, atol=1e-10)
        ds = W3Dataset(real_export, split)
        assert check_batches(real_export, split, None) == len(meta)
        windows = check_batches(real_export, split, 50)
        assert windows > 0
        print(f"{split}: {len(ds)} frames, {windows} windows (L=50)")
        for row in known.itertuples():
            hit = meta.index[(meta.source_file == row.source_file) & (meta.source_line == int(row.source_line))]
            if hit.empty:
                continue  # A raw observation may be purged.
            assert len(hit) == 1 and row.Index not in matched
            matched.add(row.Index)
            frame, label = ds[hit.item()]
            dlc = int(row.dlc)
            payload = [int(getattr(row, f"data_{i}"), 16) if i < dlc else 0 for i in range(8)]
            assert frame.tolist() == [int(row.can_id, 16), dlc, *payload, *[int(i < dlc) for i in range(8)]]
            assert label.item() == ["normal", "dos", "fuzzy", "gear", "rpm"].index(row.attack_type)
    assert matched == set(known.index)
    print(f"B2 reference frames matched: {len(matched)}/{len(known)}")


@pytest.mark.skipif("SGOD_CNN_FILE" not in os.environ, reason="Set SGOD_CNN_FILE to the trusted CAN_CNN1D source")
def test_cnn_forward(request):
    run = request.getfixturevalue("real_export" if "SGOD_HCRL_RAW" in os.environ else "synthetic")
    spec = importlib.util.spec_from_file_location("sgod_reference_cnn", os.environ["SGOD_CNN_FILE"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    xb, yb = next(iter(DataLoader(W3Dataset(run, "train", sequence_length=50), batch_size=4)))
    model = module.CAN_CNN1D(input_features=18, num_classes=5).eval()
    with torch.inference_mode():
        logits = model(xb)
    assert xb.shape == (4, 50, 18) and yb.shape == (4,)
    assert logits.shape == (4, 5) and torch.isfinite(logits).all()


@pytest.fixture
def small(tmp_path):
    out = tmp_path / "export"
    run_pipeline(ROOT / "tests/fixtures/raw", out)
    return out


def test_binary_frame_and_empty_split(small):
    train = W3Dataset(small, "train")
    labels = pd.read_csv(small / "train/metadata.csv").attack_type.ne("normal")
    assert [y.item() for _, y in train] == labels.astype(int).tolist()
    assert len(train) == 7 and check_batches(small, "val", None) == 0
    with pytest.raises(ValueError, match="sequence_length"):
        W3Dataset(small, "train", 0)
    with pytest.raises(ValueError, match="Expected one of"):
        W3Dataset(small, "../train")


@pytest.mark.parametrize("case", [
    "empty", "empty_x_npy", "empty_y_npy", "empty_report_json",
    "corrupt_report_json", "missing_report_key", "corrupt_x_npy",
    "missing_column", "extra_metadata_col", "short_metadata_row",
    "wrong_order", "wrong_dtype", "wrong_y_dtype", "wrong_x_cols",
    "wrong_y_ndim", "xy_row_mismatch", "nan", "inf", "neg_inf",
    "bad_label", "negative_label", "valid_but_wrong_label",
    "invalid_attack_type", "nan_timestamp", "inf_timestamp",
    "out_of_order_line", "backwards_timestamp", "truncated",
    "missing_row", "wrong_mapping", "wrong_label_counts", "missing_x_file",
])
def test_damaged_export(small, case):
    folder = small / "train"
    xp, yp = folder / "X.npy", folder / "y.npy"
    meta, report = folder / "metadata.csv", folder / "report.json"
    if case == "empty":
        meta.write_bytes(b"")
    elif case == "empty_x_npy":
        xp.write_bytes(b"")
    elif case == "empty_y_npy":
        yp.write_bytes(b"")
    elif case == "empty_report_json":
        report.write_bytes(b"")
    elif case == "corrupt_report_json":
        report.write_text("{not valid json", encoding="utf-8")
    elif case == "missing_report_key":
        info = json.loads(report.read_text(encoding="utf-8"))
        del info["feature_order"]
        report.write_text(json.dumps(info), encoding="utf-8")
    elif case == "corrupt_x_npy":
        xp.write_bytes(b"NOT_A_VALID_NPY_FILE_BYTES_1234567890")
    elif case == "missing_column":
        pd.read_csv(meta).drop(columns="source_line").to_csv(meta, index=False)
    elif case == "extra_metadata_col":
        lines = meta.read_text(encoding="utf-8-sig").splitlines()
        lines[1] = lines[1] + ",unexpected_extra"
        meta.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    elif case == "short_metadata_row":
        lines = meta.read_text(encoding="utf-8-sig").splitlines()
        lines[1] = ",".join(lines[1].split(",")[:-1])
        meta.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    elif case == "missing_row":
        pd.read_csv(meta).iloc[:-1].to_csv(meta, index=False)
    elif case in ("wrong_order", "wrong_mapping", "wrong_label_counts"):
        info = json.loads(report.read_text(encoding="utf-8"))
        if case == "wrong_order":
            info["feature_order"].reverse()
        elif case == "wrong_mapping":
            info["label_mapping"]["mapping"]["Attack"] = 0
        else:
            info["label_counts"]["0"] = info["label_counts"].get("0", 0) + 1
        report.write_text(json.dumps(info), encoding="utf-8")
    elif case == "wrong_dtype":
        np.save(xp, np.load(xp).astype(np.float64))
    elif case == "wrong_y_dtype":
        np.save(yp, np.load(yp).astype(np.int32))
    elif case == "wrong_x_cols":
        np.save(xp, np.load(xp)[:, :-1])
    elif case == "wrong_y_ndim":
        np.save(yp, np.load(yp).reshape(-1, 1))
    elif case == "xy_row_mismatch":
        np.save(yp, np.load(yp)[:-1])
    elif case in ("nan", "inf", "neg_inf"):
        x = np.load(xp)
        x[0, 0] = float("-inf" if case == "neg_inf" else case)
        np.save(xp, x)
    elif case in ("bad_label", "negative_label", "valid_but_wrong_label"):
        y = np.load(yp)
        if case == "bad_label":
            y[0] = 5
        elif case == "negative_label":
            y[0] = -1
        else:
            y[0] = 1 - y[0]
        np.save(yp, y)
    elif case == "invalid_attack_type":
        df = pd.read_csv(meta)
        df.loc[0, "attack_type"] = "spoofing"
        df.to_csv(meta, index=False)
    elif case in ("nan_timestamp", "inf_timestamp"):
        df = pd.read_csv(meta)
        df.loc[0, "timestamp"] = float("nan" if case == "nan_timestamp" else "inf")
        df.to_csv(meta, index=False)
    elif case == "out_of_order_line":
        df = pd.read_csv(meta)
        # Swap first two rows from DoS_dataset.csv in metadata while keeping y aligned.
        df.loc[0, "source_line"], df.loc[1, "source_line"] = df.loc[1, "source_line"], df.loc[0, "source_line"]
        df.to_csv(meta, index=False)
    elif case == "backwards_timestamp":
        df = pd.read_csv(meta)
        df.loc[1, "timestamp"] = float(df.loc[0, "timestamp"]) - 0.5
        df.to_csv(meta, index=False)
    elif case == "missing_x_file":
        xp.unlink()
    else:
        xp.write_bytes(xp.read_bytes()[:-4])
    with pytest.raises((ValueError, OSError)):
        W3Dataset(small, "train")


@pytest.mark.parametrize(("target_source", "bad", "reason"), [
    (SOURCES[0], b"", "zero valid frames"),
    (SOURCES[0], b"1,0130\n", "missing_fields"),
    (SOURCES[0], b'1,"unterminated\n', "invalid_csv"),
    (SOURCES[0], b"1,0130,1,gg,R\n", "invalid_payload_byte"),
    (SOURCES[0], b"1,0130,0,X\n", "invalid_flag"),
    (SOURCES[0], b"1,0130,9,00,R\n", "invalid_dlc"),
    (SOURCES[0], b"1,0130,2,00,R\n", "payload_length_mismatch"),
    (SOURCES[0], b"1,20000000,0,R\n", "invalid_can_id"),
    (SOURCES[0], b"\xff\xfe\n", "invalid_encoding"),
    (SOURCES[-1], b"not a valid normal_run_data line\n", "invalid_normal_format"),
])
def test_raw_rejection(tmp_path, target_source, bad, reason):
    raw = tmp_path / "raw"
    raw.mkdir()
    for source in SOURCES:
        first_line = (ROOT / "tests/fixtures/raw" / source).read_bytes().splitlines(keepends=True)[0]
        (raw / source).write_bytes(bad if source == target_source else first_line)
    with pytest.raises(ValueError, match=reason):
        run_pipeline(raw, tmp_path / "out", strict=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("mode", ["binary", "multiclass"])
def test_pipeline_output_contract(tmp_path, mode):
    raw = tmp_path / "raw"
    raw.mkdir()
    for idx, source in enumerate(SOURCES):
        lines = []
        for i in range(60):
            ts = i * 0.05
            can_id = f"{idx * 32 + i:04x}"
            if source.endswith(".txt"):
                lines.append(f"Timestamp: {ts:.6f} ID: {can_id} 000 DLC: 3 0a 00 ff")
            else:
                flag = "T" if i % 4 == 0 else "R"
                lines.append(f"{ts:.6f},{can_id},3,0a,00,ff,{flag}")
        (raw / source).write_text("\n".join(lines) + "\n", encoding="utf-8")

    run = tmp_path / f"export_{mode}"
    summary = run_pipeline(raw, run, batch_size=19, label_mode=mode, strict=True)
    assert summary["clean"] == {"input": 300, "valid": 300, "invalid": 0}
    assert sum(summary["splits"].values()) == summary["clean"]["valid"]

    expected_mapping = {"Normal": 0, "Attack": 1} if mode == "binary" else MULTICLASS
    for split in SPLITS:
        folder = run / split
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert report["schema_version"] == "1.0.0"
        assert report["profile"] == "hcrl_frame_18"
        assert report["n_features"] == 18
        assert report["feature_order"] == FRAME_FEATURES_WITH_ID
        assert EXCLUDED_FIELDS.isdisjoint(report["feature_order"])
        assert "split" not in report["feature_order"]
        assert report["X_dtype"] == "float32" and report["y_dtype"] == "int64"
        assert report["label_mode"] == mode
        assert report["label_mapping"]["mapping"] == expected_mapping

        x, y = np.load(folder / "X.npy"), np.load(folder / "y.npy")
        assert x.dtype == np.float32 and y.dtype == np.int64
        assert x.shape == (summary["splits"][split], 18) and y.shape == (len(x),)
        assert np.isfinite(x).all()
        assert set(np.unique(y).tolist()).issubset(set(expected_mapping.values()))

        features_df = pd.read_csv(folder / "features_with_label.csv")
        assert list(features_df.columns) == [*FRAME_FEATURES_WITH_ID, "mapped_label"]
        np.testing.assert_array_equal(features_df[FRAME_FEATURES_WITH_ID].to_numpy(dtype=np.float32), x)
        np.testing.assert_array_equal(features_df["mapped_label"].to_numpy(dtype=np.int64), y)

        x_batches = [np.load(p) for p in sorted((folder / "batches").glob("X_batch_*.npy"))]
        y_batches = [np.load(p) for p in sorted((folder / "batches").glob("y_batch_*.npy"))]
        assert len(x_batches) == len(y_batches) == report["n_batches"]
        if len(x):
            np.testing.assert_array_equal(np.concatenate(x_batches), x)
            np.testing.assert_array_equal(np.concatenate(y_batches), y)
            assert all(b.dtype == np.float32 for b in x_batches)
            assert all(b.dtype == np.int64 for b in y_batches)

        ds = W3Dataset(run, split)
        assert ds.split == split and ds.label_mode == mode
        assert list(ds.feature_order) == FRAME_FEATURES_WITH_ID
        assert ds.label_mapping == expected_mapping
        assert len(ds) == len(x)


def test_standard_scaler_fit_train_only_no_leakage(tmp_path):
    # Note: keep timestamps in [0, 100] so train/val/test boundaries are well separated
    # and run a second experiment where ONLY val/test timestamps change while keeping
    # the exact same train timestamps (by pinning total span with the final test frame).
    def build_raw(raw_dir: Path, val_test_jitter: float) -> None:
        raw_dir.mkdir()
        for source in SOURCES:
            lines = []
            # 101 frames: 0..69 in [0.0, 69.0] (Train), 71..84 in [71.0, 84.0] (Val),
            # 86..100 in [86.0, 100.0] (Test). All adjacent steps <= 1.0s!
            for i in range(101):
                if i <= 69:
                    ts = i * 0.5 + (0.05 if i % 2 else 0.0)
                elif i == 100:
                    ts = 50.0  # Pin total time span to 50.0s so split cutoffs stay identical.
                else:
                    ts = i * 0.5 + (val_test_jitter if i % 2 else 0.0)
                if source.endswith(".txt"):
                    lines.append(f"Timestamp: {ts:.6f} ID: 0130 000 DLC: 1 01")
                else:
                    flag = "T" if i % 2 else "R"
                    lines.append(f"{ts:.6f},0130,1,01,{flag}")
            (raw_dir / source).write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_a, raw_b = tmp_path / "raw_a", tmp_path / "raw_b"
    build_raw(raw_a, val_test_jitter=0.20)
    build_raw(raw_b, val_test_jitter=0.35)
    run_a, run_b = tmp_path / "run_a", tmp_path / "run_b"
    run_pipeline(raw_a, run_a, strict=True)
    run_pipeline(raw_b, run_b, strict=True)

    scaler_a = json.loads((run_a / "scaler.json").read_text(encoding="utf-8"))
    scaler_b = json.loads((run_b / "scaler.json").read_text(encoding="utf-8"))
    assert scaler_a["fit_split"] == "train"
    assert scaler_a == scaler_b  # Changing Val/Test timestamps must NOT affect scaler!

    train_iat = pd.read_csv(run_a / "train/timing.csv")["iat"].dropna().to_numpy()
    val_iat = pd.read_csv(run_a / "val/timing.csv")["iat"].dropna().to_numpy()
    test_iat = pd.read_csv(run_a / "test/timing.csv")["iat"].dropna().to_numpy()
    assert len(train_iat) > 0 and len(val_iat) > 0 and len(test_iat) > 0
    assert scaler_a["n_samples_seen"] == len(train_iat)
    np.testing.assert_allclose(
        [scaler_a["mean"], scaler_a["var"], scaler_a["scale"]],
        [train_iat.mean(), train_iat.var(), train_iat.std()],
        atol=1e-12,
    )
    all_iat = np.concatenate([train_iat, val_iat, test_iat])
    assert abs(scaler_a["scale"] - all_iat.std()) > 1e-3

    for split in SPLITS:
        timing = pd.read_csv(run_a / split / "timing.csv")
        expected_scaled = (timing["iat"] - scaler_a["mean"]) / scaler_a["scale"]
        np.testing.assert_allclose(timing["iat_scaled"], expected_scaled, equal_nan=True, atol=1e-12)


def test_sequence_boundaries_direct_metadata_and_gap_threshold(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for idx, source in enumerate(SOURCES):
        lines = []
        ts = 0.0
        for i in range(60):
            if i == 5:
                lines.append("corrupt_line_breaks_continuity")
            if i > 0:
                if i == 12:
                    ts += GAP_SECONDS  # Exact 1.0s boundary: must remain continuous.
                elif i == 20:
                    ts += GAP_SECONDS + 0.001  # > 1.0s gap: must break sequence.
                else:
                    ts += 0.1
            can_id = f"{idx * 100 + i:04x}"
            if source.endswith(".txt"):
                lines.append(f"Timestamp: {ts:.6f} ID: {can_id} 000 DLC: 1 {i:02x}")
            else:
                flag = "T" if i % 3 == 0 else "R"
                lines.append(f"{ts:.6f},{can_id},1,{i:02x},{flag}")
        (raw / source).write_text("\n".join(lines) + "\n", encoding="utf-8")

    run = tmp_path / "export"
    run_pipeline(raw, run, label_mode="multiclass")

    # Verify strict temporal ordering and zero identity overlap across Train/Val/Test.
    split_metas = {split: pd.read_csv(run / split / "metadata.csv") for split in SPLITS}
    identities = set()
    for split, meta in split_metas.items():
        keys = set(zip(meta.source_file, meta.source_line))
        assert len(keys) == len(meta) and identities.isdisjoint(keys)
        identities.update(keys)
    for source in SOURCES:
        t_train = split_metas["train"].loc[split_metas["train"].source_file == source, "timestamp"]
        t_val = split_metas["val"].loc[split_metas["val"].source_file == source, "timestamp"]
        t_test = split_metas["test"].loc[split_metas["test"].source_file == source, "timestamp"]
        assert t_train.max() < t_val.min() and t_val.max() < t_test.min()

    # Independently verify every window in Train against metadata.csv continuity rules.
    window_len = 4
    ds = W3Dataset(run, "train", sequence_length=window_len)
    meta = split_metas["train"]
    x_all = np.load(run / "train/X.npy")
    seen_exact_1s_bridge = False
    for idx in range(len(ds)):
        xw, yw = ds[idx]
        # Locate the exact contiguous row slice in X.npy using unique can_id_int (col 0).
        first_can_id = int(xw[0, 0].item())
        matches = np.flatnonzero(x_all[:, 0] == first_can_id)
        assert len(matches) == 1
        start = int(matches[0])
        sub = meta.iloc[start:start + window_len]
        assert len(sub) == window_len
        assert sub["source_file"].nunique() == 1
        assert np.all(np.diff(sub["source_line"].to_numpy()) == 1)
        dts = np.diff(sub["timestamp"].to_numpy())
        assert np.all((dts >= 0.0) & (dts <= GAP_SECONDS))
        if np.any(np.isclose(dts, GAP_SECONDS, atol=1e-9)):
            seen_exact_1s_bridge = True
        assert yw.item() == int(sub["mapped_label"].iloc[-1])
    assert seen_exact_1s_bridge, "Exact GAP_SECONDS (1.0s) step should stay within a continuous window"


def test_dataloader_ids_interface_shuffle_and_cnn1d_smoke(synthetic):
    ds_seq = W3Dataset(synthetic, "train", sequence_length=8)
    ds_frame = W3Dataset(synthetic, "train", sequence_length=None)
    assert len(ds_seq) > 16 and len(ds_frame) > 16

    # Negative indexing and bounds.
    x_last, y_last = ds_seq[-1]
    x_last_pos, y_last_pos = ds_seq[len(ds_seq) - 1]
    assert torch.equal(x_last, x_last_pos) and torch.equal(y_last, y_last_pos)
    with pytest.raises(IndexError):
        _ = ds_seq[-len(ds_seq) - 1]
    for bad_len in (-1, 0, True, False):
        with pytest.raises(ValueError, match="sequence_length"):
            W3Dataset(synthetic, "train", sequence_length=bad_len)

    # Shuffled DataLoader yields all items with exact IDS interface shapes/dtypes.
    gen = torch.Generator().manual_seed(42)
    loader = DataLoader(ds_seq, batch_size=16, shuffle=True, drop_last=True, generator=gen)
    total = 0
    for xb, yb in loader:
        assert xb.shape == (16, 8, 18) and xb.dtype == torch.float32 and torch.isfinite(xb).all()
        assert yb.shape == (16,) and yb.dtype == torch.int64
        assert ((yb >= 0) & (yb < 5)).all()
        total += len(yb)
    assert total == (len(ds_seq) // 16) * 16

    # Lightweight interface-only 1D-CNN forward pass (eval/inference_mode, NO training).
    torch.manual_seed(0)
    smoke_cnn = torch.nn.Sequential(
        torch.nn.Conv1d(in_channels=18, out_channels=16, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(16, 5),
    ).eval()
    xb_seq, yb_seq = next(iter(DataLoader(ds_seq, batch_size=4, shuffle=False)))
    xb_frame, yb_frame = next(iter(DataLoader(ds_frame, batch_size=4, shuffle=False)))
    with torch.inference_mode():
        logits_seq = smoke_cnn(xb_seq.transpose(1, 2))
        logits_frame = smoke_cnn(xb_frame.unsqueeze(-1))
        loss_seq = torch.nn.functional.cross_entropy(logits_seq, yb_seq)
        loss_frame = torch.nn.functional.cross_entropy(logits_frame, yb_frame)
    assert logits_seq.shape == (4, 5) and torch.isfinite(logits_seq).all()
    assert logits_frame.shape == (4, 5) and torch.isfinite(logits_frame).all()
    assert torch.isfinite(loss_seq) and torch.isfinite(loss_frame)


def test_tracked_real_hcrl_samples_integration(tmp_path):
    """Integration test on the 28 real HCRL frames tracked in the repository."""
    sample_10 = pd.read_csv(ROOT / "data/samples/b2/sample_10.csv", dtype=str, keep_default_na=False)
    labeled_18 = pd.read_csv(ROOT / "outputs/w02_b3/labeled_sample.csv", dtype=str, keep_default_na=False)
    common_cols = list(sample_10.columns)
    real_frames = (
        pd.concat([sample_10[common_cols], labeled_18[common_cols]], ignore_index=True)
        .drop_duplicates(subset=["source_file", "source_line"])
    )
    real_frames["_line_int"] = real_frames["source_line"].astype(int)
    real_frames = real_frames.sort_values(["source_file", "_line_int"]).reset_index(drop=True)
    assert len(real_frames) == 28

    raw = tmp_path / "tracked_real_raw"
    raw.mkdir()
    for source in SOURCES:
        sub = real_frames[real_frames["source_file"] == source]
        lines = []
        for row in sub.itertuples(index=False):
            dlc = int(row.dlc)
            payload = [getattr(row, f"data_{i}") for i in range(dlc)]
            if source.endswith(".txt"):
                payload_text = " ".join(payload)
                lines.append(f"Timestamp: {row.timestamp} ID: {row.can_id} 000 DLC: {dlc} {payload_text}".strip())
            else:
                lines.append(",".join([row.timestamp, row.can_id, str(dlc), *payload, row.flag_raw]))
        (raw / source).write_text("\n".join(lines) + "\n", encoding="utf-8")

    run = tmp_path / "tracked_real_export"
    report = run_pipeline(raw, run, batch_size=8, label_mode="multiclass", strict=True)
    assert report["clean"] == {"input": 28, "valid": 28, "invalid": 0}
    assert sum(report["splits"].values()) == 28
    assert report["splits"]["train"] > 0

    scaler = json.loads((run / "scaler.json").read_text(encoding="utf-8"))
    train_iat = pd.read_csv(run / "train/timing.csv")["iat"].dropna().to_numpy()
    assert scaler["fit_split"] == "train" and scaler["n_samples_seen"] == len(train_iat) > 0
    np.testing.assert_allclose(
        [scaler["mean"], scaler["var"], scaler["scale"]],
        [train_iat.mean(), train_iat.var(), train_iat.std()],
        atol=1e-12,
    )

    # Verify every non-purged real frame decoded through DataLoader matches its source fields.
    expected_by_ts = {}
    for row in real_frames.itertuples(index=False):
        dlc = int(row.dlc)
        payload = [int(getattr(row, f"data_{i}"), 16) if i < dlc else 0 for i in range(8)]
        mask = [int(i < dlc) for i in range(8)]
        expected_by_ts[(row.source_file, float(row.timestamp))] = (
            [float(int(row.can_id, 16)), float(dlc), *[float(b) for b in payload], *[float(m) for m in mask]],
            MULTICLASS[row.attack_type],
        )

    matched = 0
    saw_dlc2_padding = False
    for split in SPLITS:
        meta = pd.read_csv(run / split / "metadata.csv")
        ds = W3Dataset(run, split)
        assert check_batches(run, split, None) == len(meta)
        for i, row in enumerate(meta.itertuples(index=False)):
            x_item, y_item = ds[i]
            exp_x, exp_y = expected_by_ts[(row.source_file, float(row.timestamp))]
            assert x_item.tolist() == exp_x
            assert y_item.item() == exp_y
            if exp_x[1] == 2.0 and exp_x[10:] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]:
                saw_dlc2_padding = True
            matched += 1
    assert matched == sum(report["splits"][s] for s in SPLITS)
    assert saw_dlc2_padding, "Real HCRL DLC=2 frame padding mask should be verified"
