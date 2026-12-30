"""Chạy FL 2 round qua công cụ ghi, rồi kiểm lại từ trọng số. MOCK: dữ liệu client/val là số ngẫu nhiên."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from src.w05_b3.real_data_client import CLASS_ORDER, FEATURE_ORDER  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = str(ROOT / "scripts/w08_b1_capture_fl.py")


def make_split(d: Path, seed: int, rows: int = 64):
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    x = np.zeros((rows, 18), dtype=np.float32)
    x[:, 0], x[:, 1], x[:, 2:10], x[:, 10:] = rng.integers(0, 2048, rows), 8, rng.integers(0, 256, (rows, 8)), 1
    y = np.arange(rows, dtype=np.int64) % 5
    np.save(d / "X.npy", x)
    np.save(d / "y.npy", y)
    (d / "report.json").write_text(json.dumps({
        "rows": rows, "profile": "hcrl_frame_18", "n_features": 18, "feature_order": list(FEATURE_ORDER),
        "label_mapping": {"mapping": {n: i for i, n in enumerate(CLASS_ORDER)}}}))
    (d / "metadata.csv").write_text("timestamp,source_file,source_line,mapped_label\n" +
                                    "".join(f"{i * 0.01},mock.csv,{i},{y[i]}\n" for i in range(rows)))


@pytest.mark.skipif(not (ROOT / "scripts/w06_run_fl_rounds.py").is_file(), reason="chưa có script chạy FL W06")
def test_capture_then_verify_and_detect_tampering(tmp_path):
    export, out = tmp_path / "export", tmp_path / "records"
    make_split(export / "iid_mock/client_0/train", 1)
    make_split(export / "iid_mock/client_1/train", 2)
    make_split(export / "global/val", 3)
    call = lambda *a: subprocess.run([sys.executable, SCRIPT, *a], capture_output=True, text=True, cwd=ROOT)  # noqa: E731
    r = call("run", str(out), "--scenario", "iid_mock", "--export-root", str(export), "--rounds", "2",
             "--scaled-subsample", "--out-dir", str(tmp_path / "fl"))
    assert r.returncode == 0, r.stderr
    records = [json.loads(s) for s in (out / "records.jsonl").read_text().splitlines()]
    assert len(records) == 4 and all(x["accepted"] and "metadata" in x for x in records)
    r = call("verify", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    a, b = (out / records[0]["weights_file"]), (out / records[1]["weights_file"])
    a.write_bytes(b.read_bytes())  # tráo sang trọng số hợp lệ của client khác
    assert call("verify", str(out)).returncode == 1
