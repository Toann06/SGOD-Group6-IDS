import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.dataloader import CANFrameDataset
from src.w3_c1 import SOURCES, run_pipeline

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/raw"
SCRIPT = ROOT / "scripts/w8_c1_demo.py"


def cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def files(folder):
    return {path.relative_to(folder): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*") if path.is_file()}


def result(process):
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout.splitlines()[-1])


def test_two_runs_are_identical_and_dataloader_preserves_samples(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE, raw)
    input_before = files(raw)
    a, b = tmp_path / "one", tmp_path / "two"
    first = result(cli("--input-dir", raw, "--output-dir", a))
    second = result(cli("--input-dir", raw, "--output-dir", b))
    assert first["clean"] == second["clean"] == {"input": 15, "valid": 12, "invalid": 3}
    assert first["splits"] == second["splits"]
    assert [first["splits"][s]["samples"] for s in ("train", "val", "test")] == [7, 0, 5]
    assert files(a) == files(b)
    assert files(raw) == input_before
    for split in ("train", "val", "test"):
        x = np.load(a / split / "X.npy", allow_pickle=False)
        y = np.load(a / split / "y.npy", allow_pickle=False)
        report = json.loads((a / split / "report.json").read_text())
        assert report == json.loads((b / split / "report.json").read_text())
        assert report["feature_order"] == ["can_id_int", "dlc", *[f"data_{i}" for i in range(8)],
                                            *[f"payload_mask_{i}" for i in range(8)]]
        assert x.shape == (len(y), 18) and x.dtype == np.float32 and y.dtype == np.int64
        dataset = CANFrameDataset(a, split)
        assert len(dataset) == len(y) == report["rows"]
        metadata = pd.read_csv(a / split / "metadata.csv")
        assert not metadata.duplicated(["source_file", "source_line"]).any()
        np.testing.assert_array_equal(metadata.mapped_label.to_numpy(dtype=np.int64), y)
        for index in range(len(y)):
            features, label = dataset[index]
            np.testing.assert_array_equal(features.numpy(), x[index])
            assert label.item() == y[index]


def test_existing_output_is_preserved_and_strict_failure_is_clean(tmp_path):
    out = tmp_path / "out"
    result(cli("--output-dir", out))
    before = files(out)
    again = cli("--output-dir", out)
    assert again.returncode != 0 and "new output directory" in again.stderr
    assert files(out) == before
    strict = tmp_path / "strict"
    failure = cli("--output-dir", strict, "--strict")
    assert failure.returncode != 0 and "rejected rows" in failure.stderr and not strict.exists()


@pytest.mark.parametrize(("args", "message"), [
    (["--batch-size", "0"], "positive integer"),
    (["--batch-size", "invalid"], "invalid int"),
    (["--unknown"], "unrecognized arguments"),
])
def test_invalid_config(tmp_path, args, message):
    out = tmp_path / "out"
    process = cli("--output-dir", out, *args)
    assert process.returncode != 0 and message in process.stderr
    assert not out.exists()


def test_missing_input_and_invalid_raw_schema(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURE, raw)
    (raw / "DoS_dataset.csv").unlink()
    out = tmp_path / "out"
    missing = cli("--input-dir", raw, "--output-dir", out)
    assert missing.returncode != 0 and "Missing input file" in missing.stderr and not out.exists()
    (raw / "DoS_dataset.csv").write_text("bad,schema\n", encoding="utf-8")
    invalid = cli("--input-dir", raw, "--output-dir", out)
    assert invalid.returncode != 0 and "zero valid frames" in invalid.stderr and not out.exists()


def test_existing_dataloader_rejects_bad_output_schema(tmp_path):
    out = tmp_path / "out"
    result(cli("--output-dir", out))
    report_path = out / "train/report.json"
    report = json.loads(report_path.read_text())
    report["feature_order"].reverse()
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="feature_order"):
        CANFrameDataset(out, "train")


def test_scaler_is_fit_only_on_train(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for source in SOURCES:
        lines = []
        for i in range(101):
            ts = i * 0.01 + (0.002 if i > 70 and i % 2 else 0)
            if source.endswith(".txt"):
                lines.append(f"Timestamp: {ts:.3f} ID: 0130 000 DLC: 1 10")
            else:
                lines.append(f"{ts:.3f},0130,1,10,{'T' if i % 2 else 'R'}")
        (raw / source).write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    run_pipeline(raw, out, strict=True)
    scaler = json.loads((out / "scaler.json").read_text())
    train = pd.read_csv(out / "train/timing.csv")["iat"].dropna().to_numpy()
    assert scaler["fit_split"] == "train"
    assert scaler["n_samples_seen"] == len(train)
    assert scaler["mean"] == pytest.approx(train.mean())
    assert scaler["var"] == pytest.approx(train.var())
    for split in ("train", "val", "test"):
        timing = pd.read_csv(out / split / "timing.csv")
        expected = (timing["iat"] - scaler["mean"]) / scaler["scale"]
        np.testing.assert_allclose(timing["iat_scaled"], expected, atol=1e-10, equal_nan=True)
