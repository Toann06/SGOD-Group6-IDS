"""Sinh bộ payload, chạy kiểm, kiểm tái lập, và thử với simulator W08-C3 nếu có."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from src.w09_b1.verify import verify_payload  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = str(ROOT / "scripts/w09_b1_payloads.py")


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *map(str, args)], capture_output=True, text=True, cwd=ROOT,
                          encoding="utf-8", env={**__import__("os").environ, "PYTHONUTF8": "1"})


@pytest.fixture(scope="module")
def payloads(tmp_path_factory):
    out = tmp_path_factory.mktemp("w09") / "set"
    r = run("make", out)
    assert r.returncode == 0, r.stderr
    return out, json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def test_all_cases_match_expected(payloads):
    out, manifest = payloads
    r = run("verify", out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert {m["model_version"] for m in manifest["models"].values()} == {"1.0.0", "2.0.0"}


def test_generation_is_reproducible(payloads, tmp_path):
    out, _ = payloads
    again = tmp_path / "again"
    assert run("make", again).returncode == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {p.name: p.read_bytes() for p in again.iterdir()}


def test_runner_fails_when_a_payload_is_changed(payloads, tmp_path):
    out, manifest = payloads
    broken = tmp_path / "broken"
    broken.mkdir()
    for p in out.iterdir():
        (broken / p.name).write_bytes(p.read_bytes())
    name = next(c for c in manifest["cases"] if c["name"] == "mlp-valid")["payload"]
    (broken / name).write_bytes(b"hong")
    assert run("verify", broken).returncode == 1


def test_works_with_c3_ledger_record(payloads):
    sim = pytest.importorskip("blockchain.simulator")
    out, manifest = payloads
    c = next(c for c in manifest["cases"] if c["name"] == "cnn-valid")
    meta, model = c["metadata"], manifest["models"]["cnn"]
    ledger = sim.PermissionedHashLedger(authorized_writers=["w"],
                                        authorized_participants={meta["task_id"]: [meta["participant_id"]]})
    ledger.write_hash("w", meta)
    record = ledger.read_hash("w", task_id=meta["task_id"], update_id=meta["update_id"])
    assert verify_payload(meta, (out / c["payload"]).read_bytes(), record, expected_round=1,
                          expected_model_id=model["model_id"],
                          expected_model_version=model["model_version"]) == "VALID"


def test_runner_rejects_wrong_manifest_version(payloads, tmp_path):
    import shutil
    out, manifest = payloads
    broken = tmp_path / "wrong_version"
    shutil.copytree(out, broken)
    manifest = {**manifest, "payload_set_version": "w09-b1.0"}
    (broken / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    r = run("verify", broken)
    assert r.returncode == 1
    assert "manifest version mismatch" in r.stdout
