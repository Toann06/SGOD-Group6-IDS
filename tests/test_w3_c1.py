import json
import os
from itertools import islice
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import w3_c1 as pipeline


ROOT = Path(__file__).resolve().parents[1]
RAW_FIXTURE = ROOT / "tests" / "fixtures" / "raw"
ORDER = ["can_id_int", "dlc", *[f"data_{i}" for i in range(8)],
         *[f"payload_mask_{i}" for i in range(8)]]
TYPES = {"DoS_dataset.csv": "dos", "Fuzzy_dataset.csv": "fuzzy",
         "gear_dataset.csv": "gear", "RPM_dataset.csv": "rpm"}


def cli(*args):
    return subprocess.run([sys.executable, "-m", "src.w3_c1", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    for source in (*TYPES, "normal_run_data.txt"):
        lines = []
        for i in range(101):
            ts = i / 100 + (i % 2) * (0.003 if i > 70 else 0.001)
            if source in TYPES:
                flag = "T" if i % 2 else "R"
                lines.append(f"{ts:.3f},0130,3,10,00,ff,{flag}")
            else:
                lines.append(f"Timestamp: {ts:.3f} ID: 0130 000 DLC: 3 10 00 ff")
        if source in TYPES:
            lines.append("1478200727.419470,0000,0,R")
        (folder / source).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


@pytest.mark.parametrize("mode", ["binary", "multiclass"])
def test_export_contract_and_train_only_fit(raw, tmp_path, monkeypatch, mode):
    monkeypatch.setattr(pipeline, "CHUNK_ROWS", 17)
    run = tmp_path / "out"
    report = pipeline.run_pipeline(raw, run, batch_size=31, label_mode=mode)
    assert report["splits"] == {"train": 350, "val": 70, "test": 75,
                                "purged": 10, "excluded_shared_tail": 4}
    clean = pd.read_csv(run / "clean/frames.csv", dtype=str, keep_default_na=False)
    assert list(clean) == ["timestamp", "can_id", "dlc", *ORDER[2:10], "flag_raw", "label",
                           "attack_type", "source_file", "source_line", "label_provenance"]
    assert clean.loc[0, ["can_id", "data_0", "data_1", "data_2", "data_3"]].tolist() == [
        "0130", "10", "00", "ff", ""]
    scaler = read_json(run / "scaler.json")
    train_ts = [i / 100 + (i % 2) * 0.001 for i in range(70)]
    train_iat = np.diff(train_ts)
    assert scaler["mean"] == pytest.approx(train_iat.mean())
    assert scaler["scale"] == pytest.approx(train_iat.std())
    assert scaler["n_samples_seen"] == len(train_iat) * 5
    expected_lines = {"train": range(1, 71), "val": range(72, 86), "test": range(87, 102)}
    for split, lines in expected_lines.items():
        folder = run / split
        info = read_json(folder / "report.json")
        x, y = (np.load(folder / name) for name in ("X.npy", "y.npy"))
        meta = pd.read_csv(folder / "metadata.csv")
        features = pd.read_csv(folder / "features_with_label.csv")
        timing = pd.read_csv(folder / "timing.csv")
        assert x.dtype == np.float32 and y.dtype == np.int64
        assert x.shape == (len(lines) * 5, 18) and y.shape == (len(x),)
        assert info["feature_order"] == ORDER and list(features) == ORDER + ["mapped_label"]
        assert list(meta) == ["timestamp", "source_file", "source_line", "attack_type",
                              "label_provenance", "mapped_label"]
        np.testing.assert_array_equal(features[ORDER], x)
        np.testing.assert_array_equal(x, np.tile([304, 3, 16, 0, 255] + [0] * 5 + [1] * 3 + [0] * 5,
                                                  (len(x), 1)))
        np.testing.assert_array_equal(meta["source_line"], list(lines) * 5)
        expected_types = [TYPES.get(source, "normal") if line % 2 == 0 else "normal"
                          for source, line in zip(meta.source_file, meta.source_line)]
        assert meta.attack_type.tolist() == expected_types
        classes = ["normal", "dos", "fuzzy", "gear", "rpm"]
        expected_y = [classes.index(t) if mode == "multiclass" else int(t != "normal")
                      for t in expected_types]
        for actual in (y, features.mapped_label, meta.mapped_label):
            np.testing.assert_array_equal(actual, expected_y)
        delta = meta.groupby("source_file", sort=False)["timestamp"].diff()
        np.testing.assert_allclose(timing["iat"], delta, equal_nan=True, atol=1e-14)
        np.testing.assert_allclose(timing.iat_scaled, (delta - train_iat.mean()) / train_iat.std(),
                                   equal_nan=True, atol=1e-12)
        for prefix, expected in (("X", x), ("y", y)):
            batches = [np.load(p) for p in sorted((folder / "batches").glob(f"{prefix}_*.npy"))]
            assert len(batches) == info["n_batches"]
            np.testing.assert_array_equal(np.concatenate(batches), expected)


def test_cli_fixture_and_empty_split(tmp_path):
    run = tmp_path / "out"
    result = cli("--input-dir", RAW_FIXTURE, "--output-dir", run)
    assert result.returncode == 0, result.stderr
    assert "3 rejected" in result.stderr and "val is empty" in result.stderr
    assert read_json(run / "summary.json")["clean"] == {"input": 15, "valid": 12, "invalid": 3}
    errors = pd.read_csv(run / "clean/errors.csv")
    assert list(zip(errors.source_file, errors.source_line)) == [
        ("DoS_dataset.csv", 4), ("Fuzzy_dataset.csv", 3), ("normal_run_data.txt", 3)]
    assert np.load(run / "val/X.npy").shape == (0, 18)
    assert np.load(run / "val/y.npy").dtype == np.int64


def test_cli_help():
    result = cli("--help")
    assert result.returncode == 0 and "--output-dir" in result.stdout and "--input-dir" in result.stdout


@pytest.mark.parametrize(("case", "message"), [
    ("missing", "Missing input file"), ("input_file", "not a directory"),
    ("existing", "new output directory"), ("under_raw", "outside raw input"),
    ("bad_size", "positive batch size"), ("strict", "DoS_dataset.csv:4"),
    ("backwards", "DoS_dataset.csv:2"), ("all_invalid", "zero valid frames"),
    ("no_train_iat", "no adjacent frames"),
])
def test_cli_failures(raw, tmp_path, capsys, case, message):
    first = raw / "DoS_dataset.csv"
    out = tmp_path / "out"
    extra = []
    if case == "missing":
        first.unlink()
    elif case == "input_file":
        raw = first
    elif case == "existing":
        out.mkdir()
        (out / "sentinel").write_bytes(b"existing checkpoint")
    elif case == "under_raw":
        out = raw / "nested"
    elif case == "bad_size":
        extra = ["--batch-size", "0"]
    elif case == "strict":
        raw = RAW_FIXTURE
        extra = ["--strict"]
    elif case == "backwards":
        first.write_text("2,0130,0,R\n1,0130,0,R\n")
    elif case == "all_invalid":
        first.write_text("bad\n")
    elif case == "no_train_iat":
        for path in raw.iterdir():
            path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(SystemExit) as error:
        pipeline.main(["--input-dir", str(raw), "--output-dir", str(out), *extra])
    assert error.value.code == 1 and message in capsys.readouterr().err
    if case == "existing":
        assert (out / "sentinel").read_bytes() == b"existing checkpoint"
    else:
        assert not out.exists()
    assert not list(tmp_path.glob(".w3-c1-*"))


def test_equal_times_gaps_and_repeat_run(raw, tmp_path):
    source = raw / "DoS_dataset.csv"
    source.write_text("2.0,0000,0,R\n2.0,0130,0,T\nbad\n2.01,0130,0,R\n3.02,0000,0,T\n5.0,0000,0,R\n")
    for name in ("one", "two"):
        pipeline.run_pipeline(raw, tmp_path / name)
    folder = tmp_path / "one/train"
    timing = pd.read_csv(folder / "timing.csv")
    np.testing.assert_allclose(timing["iat"][:4], [np.nan, 0.0, np.nan, np.nan], equal_nan=True)
    meta = pd.read_csv(folder / "metadata.csv")
    assert meta.source_line[:4].tolist() == [1, 2, 4, 5]
    for path in (tmp_path / "one").rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (tmp_path / "two" / path.relative_to(tmp_path / "one")).read_bytes()


def test_export_failure_can_retry(raw, tmp_path, monkeypatch):
    out = tmp_path / "out"
    def disk_full(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", disk_full)
        with pytest.raises(OSError, match="disk full"):
            pipeline.run_pipeline(raw, out)
    assert not out.exists() and not list(tmp_path.glob(".w3-c1-*"))
    assert pipeline.run_pipeline(raw, out)["splits"]["train"] == 350


@pytest.mark.skipif("SGOD_HCRL_RAW" not in os.environ, reason="Set SGOD_HCRL_RAW for the bounded real-data smoke test")
def test_real_prefix(tmp_path):
    sample = tmp_path / "raw"
    sample.mkdir()
    for name in pipeline.SOURCES:
        with (Path(os.environ["SGOD_HCRL_RAW"]) / name).open("rb") as src, (sample / name).open("xb") as dst:
            dst.writelines(islice(src, 3000))
    run = tmp_path / "out"
    result = cli("--input-dir", sample, "--output-dir", run, "--strict")
    assert result.returncode == 0, result.stderr
    report = read_json(run / "summary.json")
    assert report["clean"] == {"input": 15000, "valid": 15000, "invalid": 0}
    assert sum(report["splits"].values()) == 15000
    clean = pd.read_csv(run / "clean/frames.csv", dtype=str, keep_default_na=False)
    by_line = clean.set_index(["source_file", clean.source_line.astype(int)])
    for split in pipeline.SPLITS:
        folder = run / split
        meta = pd.read_csv(folder / "metadata.csv")
        rows = by_line.loc[list(zip(meta.source_file, meta.source_line))]
        x, y = np.load(folder / "X.npy"), np.load(folder / "y.npy")
        assert len(x) == len(y) == len(meta) == report["splits"][split] > 0
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(y, rows.label.astype(int))
        np.testing.assert_array_equal(x[:, 0], rows.can_id.map(lambda s: int(s, 16)))
        assert meta.groupby("source_file").timestamp.apply(lambda ts: ts.is_monotonic_increasing).all()
    print("HCRL prefix:", report["splits"])
