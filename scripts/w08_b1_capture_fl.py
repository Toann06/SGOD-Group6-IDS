#!/usr/bin/env python
"""W08-B1: ghi metadata + trọng số của TỪNG bản cập nhật trong lúc chạy FL, rồi kiểm lại từ trọng số đã lưu.

  python scripts/w08_b1_capture_fl.py run    <thư_mục_mới> <các tham số của w06_run_fl_rounds.py>
  python scripts/w08_b1_capture_fl.py verify <thư_mục>

run: bọc FLServer.submit_update (không sửa code FL), ghi records.jsonl và weights/*.bin (sgod-torch-bin-v1).
verify: đọc lại từng file trọng số, TÍNH LẠI weights_hash và metadata_hash, đưa qua MockLedger (MÔ PHỎNG).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.w04_a2 import compute_state_dict_sha256  # noqa: E402
from src.federated.serialization import deserialize_weights, serialize_weights  # noqa: E402
from src.fl.server import FLServer  # noqa: E402
from src.w08_b1.from_package import metadata_from_update_package  # noqa: E402
from src.w08_b1.hash_metadata import (VALID, MetadataError, MockLedger, check_submission,  # noqa: E402
                                      compute_metadata_hash, config_hash)
from src.w08_b1.run_metadata import TRAIN_CFG_KEYS  # noqa: E402


def run(out: Path, fl_argv: list[str]) -> None:
    spec = importlib.util.spec_from_file_location("w06_run", ROOT / "scripts/w06_run_fl_rounds.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    args = fl.resolve(fl.parse(fl_argv))[0]
    tch = config_hash({k: getattr(args, k) for k in TRAIN_CFG_KEYS})
    (out / "weights").mkdir(parents=True)  # lỗi nếu đã có: không trộn hai lần chạy
    original, count = FLServer.submit_update, 0

    def submit_and_record(server, pkg):
        nonlocal count
        count += 1
        record = {"weights_file": f"weights/{count:05d}.bin"}
        (out / record["weights_file"]).write_bytes(serialize_weights(dict(pkg.updated_state_dict)))
        try:
            record["metadata"] = metadata_from_update_package(pkg, training_config_hash=tch)
        except MetadataError as e:
            record["error"] = str(e)
        record["accepted"] = original(server, pkg)
        with (out / "records.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record["accepted"]

    FLServer.submit_update = submit_and_record
    try:
        fl.main(fl_argv)
    finally:
        FLServer.submit_update = original


def verify(out: Path) -> int:
    ledger, checked, failed = MockLedger(), 0, []
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record["accepted"]:
            continue
        checked += 1
        meta = record.get("metadata")
        try:
            state = deserialize_weights((out / record["weights_file"]).read_bytes())
            ok = (compute_state_dict_sha256(state) == meta["weights_hash"]
                  and compute_metadata_hash(meta) == meta["metadata_hash"]
                  and check_submission(meta, ledger, expected_round=meta["round_id"]) == VALID)
        except Exception as e:  # file hỏng/thiếu cũng là không đạt
            ok = False
            print(f"{record['weights_file']}: {type(e).__name__}: {e}")
        if not ok:
            failed.append(record["weights_file"])
    print(f"đã tính lại từ trọng số: {checked} bản cập nhật, không đạt: {len(failed)} {failed[:5]}")
    return 0 if checked and not failed else 1


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3:])
    else:
        raise SystemExit(verify(Path(sys.argv[2])))
