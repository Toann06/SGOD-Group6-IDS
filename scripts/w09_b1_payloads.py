#!/usr/bin/env python
"""W09-B1: sinh bộ test payload có version, và chạy kiểm bộ đó.

  python scripts/w09_b1_payloads.py make   <thư_mục_mới>
  python scripts/w09_b1_payloads.py verify <thư_mục>

Trọng số "sau huấn luyện" là MOCK: checkpoint thật cộng một độ lệch cố định, không train.
Sinh lại cho ra đúng cùng byte (nonce, timestamp cố định), nên không cần commit file sinh ra.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from models.w04_a2 import compute_state_dict_sha256  # noqa: E402
from src.federated.serialization import serialize_weights  # noqa: E402
from src.w08_b1.hash_metadata import (CONTRACT_VERSION, SUPPORTED_SERIALIZATION_VERSIONS, MockLedger,  # noqa: E402
                                      build_metadata, check_submission, compute_metadata_hash)
from src.w09_b1.verify import API_VERSION, verify_payload  # noqa: E402

CHECKPOINTS = {"mlp": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
               "cnn": "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"}


def rehash(meta: dict, **changes) -> dict:
    meta = {**meta, **changes}
    meta["metadata_hash"] = compute_metadata_hash(meta)
    return meta


def make(out: Path) -> None:
    out.mkdir(parents=True)  # lỗi nếu đã có: không trộn hai bộ
    cases, models = [], {}

    def blob(data: bytes) -> str:
        name = hashlib.sha256(data).hexdigest()[:16] + ".bin"
        (out / name).write_bytes(data)
        return name

    for tag, rel in CHECKPOINTS.items():
        side = json.loads((ROOT / rel).with_suffix(".meta.json").read_text(encoding="utf-8"))
        ck = torch.load(ROOT / rel, map_location="cpu", weights_only=True)
        base = ck.get("model_state_dict", ck.get("state_dict", ck))
        model_id, version = side["model_id"], side["model_version"]
        models[tag] = {"model_id": model_id, "model_version": version, "checkpoint": rel,
                       "checkpoint_state_hash": compute_state_dict_sha256(base)}

        def weights(delta: float, scale: float = 1.0):
            return OrderedDict((k, v * scale + delta) for k, v in base.items())

        good, changed = weights(0.125), weights(0.25)
        payload, other = serialize_weights(dict(good)), serialize_weights(dict(changed))
        meta = build_metadata(
            task_id=f"w09-b1-{tag}", model_id=model_id, model_version=version, round_id=1,
            update_id=f"{tag}-r1-c1", participant_id="iid-01", weights_hash=compute_state_dict_sha256(good),
            serialization_version=SUPPORTED_SERIALIZATION_VERSIONS[0], num_samples=100,
            nonce=f"{tag}-nonce-1", timestamp="2026-12-28T00:00:00Z")

        def case(name, expected, *, metadata=meta, data=payload, record=meta):
            cases.append({"name": f"{tag}-{name}", "model": tag, "op": "verify", "expected": expected,
                          "metadata": metadata, "payload": blob(data), "record": record, "expected_round": 1})

        case("valid", "VALID")
        case("weights-tampered", "INVALID", data=other)
        case("weights-replaced-and-rehashed", "INVALID", data=other,
             metadata=rehash(meta, weights_hash=compute_state_dict_sha256(changed)))
        case("payload-truncated", "INVALID", data=payload[:-7])
        case("wrong-dtype-same-semantic-hash", "INVALID",
             data=serialize_weights({k: v.double() for k, v in good.items()}))
        nonfinite = dict(good)
        key = next(iter(nonfinite))
        nonfinite[key] = nonfinite[key].clone()
        nonfinite[key].view(-1)[0] = float("inf")
        invalid_meta = rehash(meta, weights_hash=compute_state_dict_sha256(nonfinite))
        case("nonfinite-but-recorded", "INVALID", metadata=invalid_meta,
             data=serialize_weights(nonfinite), record=invalid_meta)
        case("wrong-client-rehashed", "METADATA_MISMATCH", metadata=rehash(meta, participant_id="other-client"))
        case("wrong-task-rehashed", "METADATA_MISMATCH", metadata=rehash(meta, task_id="other-task"))
        case("wrong-update-rehashed", "METADATA_MISMATCH", metadata=rehash(meta, update_id="other-update"))
        case("wrong-model-id", "METADATA_MISMATCH", metadata=rehash(meta, model_id="other-model"))
        case("bad-round-type", "INVALID_METADATA", metadata=rehash(meta, round_id=True))
        case("bad-num-samples", "INVALID_METADATA", metadata=rehash(meta, num_samples=0))
        case("bad-timestamp", "INVALID_METADATA", metadata=rehash(meta, timestamp="2026-12-28"))
        case("num-samples-edited", "METADATA_MISMATCH", metadata={**meta, "num_samples": 999})
        case("num-samples-rehashed", "METADATA_MISMATCH", metadata=rehash(meta, num_samples=999))
        case("wrong-model-version", "METADATA_MISMATCH", metadata=rehash(meta, model_version="9.9.9"))
        case("wrong-contract-version", "VERSION_MISMATCH", metadata=rehash(meta, contract_version="v1"))
        case("wrong-serialization-version", "VERSION_MISMATCH", metadata=rehash(meta, serialization_version="v1"))
        case("wrong-hash-algorithm", "UNSUPPORTED_HASH_ALGORITHM", metadata=rehash(meta, hash_algorithm="MD5"))
        case("bad-hash-format", "INVALID_METADATA", metadata={**meta, "weights_hash": "xyz"})
        case("missing-nonce", "INVALID_METADATA", metadata={k: v for k, v in meta.items() if k != "nonce"})
        case("not-on-ledger", "NOT_FOUND", record=None)
        case("stale-round", "ROUND_MISMATCH", metadata=rehash(meta, round_id=2))
        # Giới hạn: trọng số "đầu độc" được ghi và băm đúng thì hash vẫn VALID
        bad = weights(0.0, -5.0)
        bad_meta = rehash(meta, weights_hash=compute_state_dict_sha256(bad))
        case("poisoned-but-recorded", "VALID", metadata=bad_meta, data=serialize_weights(dict(bad)), record=bad_meta)

        # Kiểm lúc GHI (trước đó sổ cái đã có `meta`)
        for name, expected, submitted in (
                ("resend-identical", "VALID", meta),
                ("same-update-id-other-content", "DUPLICATE_UPDATE", rehash(meta, num_samples=101)),
                ("nonce-reused", "NONCE_REUSED", rehash(meta, update_id=f"{tag}-r1-c1-again"))):
            cases.append({"name": f"{tag}-{name}", "model": tag, "op": "submit", "expected": expected,
                          "metadata": submitted, "prior": meta, "expected_round": 1})

    manifest = {"payload_set_version": API_VERSION, "contract_version": CONTRACT_VERSION,
                "serialization_version": SUPPORTED_SERIALIZATION_VERSIONS[0],
                "note": "MOCK: trọng số là checkpoint cộng độ lệch cố định; sổ cái mô phỏng",
                "models": models, "cases": cases}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"đã sinh {len(cases)} ca vào {out} (version {API_VERSION})")


def verify(out: Path) -> int:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(f"payload_set_version={manifest['payload_set_version']} contract={manifest['contract_version']} "
          f"serialization={manifest['serialization_version']}")
    if (manifest.get("payload_set_version"), manifest.get("contract_version"),
            manifest.get("serialization_version")) != (API_VERSION, CONTRACT_VERSION, SUPPORTED_SERIALIZATION_VERSIONS[0]):
        print("FAIL: manifest version mismatch")
        return 1
    failed = 0
    for c in manifest["cases"]:
        model = manifest["models"][c["model"]]
        if c["op"] == "verify":
            got = verify_payload(c["metadata"], (out / c["payload"]).read_bytes(), c["record"],
                                 expected_round=c["expected_round"], expected_model_id=model["model_id"],
                                 expected_model_version=model["model_version"])
        else:
            ledger = MockLedger()
            ledger.record(c["prior"])
            got = check_submission(c["metadata"], ledger, expected_round=c["expected_round"])
        failed += got != c["expected"]
        print(f"{'PASS' if got == c['expected'] else 'FAIL'} {c['name']}: mong đợi {c['expected']}, nhận {got}")
    print(f"tổng {len(manifest['cases'])} ca, không đạt: {failed}")
    return 1 if failed or not manifest["cases"] else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "verify"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]))
    else:
        raise SystemExit(verify(Path(sys.argv[2])))
