"""W08-B1: test metadata hash — hợp lệ, sai format, sai lệch, luồng sổ cái MÔ PHỎNG, và phân biệt hash khớp với phát hiện poisoning.
Không cần torch (trừ test cuối, tự skip nếu thiếu)."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from pathlib import Path

import pytest

from src.w08_b1 import hash_metadata as hm
from src.w08_b1.run_metadata import build_run_metadata, check_run_consistency, find_cross_run_collisions

ROOT = Path(__file__).resolve().parents[2]
W = "a" * 64


def base(**over):
    m = dict(task_id="task-1", model_id="mlp_baseline", model_version="1.0.0", round_id=1, update_id="task-1-r1-c1",
             participant_id="c1", weights_hash=W, serialization_version="sgod-torch-bin-v1", num_samples=100,
             nonce="n-1", timestamp="2026-12-04T09:00:00Z")
    m.update(over)
    return hm.build_metadata(**m)


def raw(**over):
    """Bản ghi thô (không qua build_metadata) để cố ý tạo dữ liệu sai."""
    m = base()
    m.pop("metadata_hash")
    m.update(over)
    return m


# ---------------------------------------------------------------- A. hợp lệ
def test_golden_hash_matches_independent_implementation():
    m = raw()
    expected_text = json.dumps({k: m[k] for k in hm.REQUIRED_FIELDS}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hm.canonical_metadata_bytes(m) == expected_text.encode("utf-8")
    assert hm.compute_metadata_hash(m) == hashlib.sha256(expected_text.encode("utf-8")).hexdigest()


def test_golden_vector_is_stable():
    # Vector cố định để B và C đối chiếu chéo (xem results/w08_b1/golden_vectors.json). Đổi giá trị này = đổi đặc tả.
    assert base()["metadata_hash"] == hm.compute_metadata_hash(raw())
    assert len(base()["metadata_hash"]) == 64


def test_valid_record_validates_and_roundtrips_via_json():
    m = base(dataset_version="ds-1", label_mapping_version="hcrl-5class-v1")
    assert hm.validate_metadata(m) == (hm.VALID, [])
    back = json.loads(json.dumps(m))
    assert hm.compute_metadata_hash(back) == m["metadata_hash"]


def test_key_order_does_not_matter():
    m = raw()
    shuffled = dict(reversed(list(m.items())))
    assert hm.compute_metadata_hash(shuffled) == hm.compute_metadata_hash(m)


def test_non_ascii_not_escaped():
    m = raw(task_id="nhiệm-vụ-1")
    assert "nhiệm" in hm.canonical_metadata_bytes(m).decode("utf-8")
    assert not hm.canonical_metadata_bytes(m).startswith(b"\xef\xbb\xbf")        # không BOM


# ---------------------------------------------------------------- B. sai format
@pytest.mark.parametrize("field", hm.REQUIRED_FIELDS)
def test_missing_required_field_is_invalid_metadata(field):
    m = raw()
    m.pop(field)
    status, problems = hm.validate_metadata(m)
    assert status == hm.INVALID_METADATA and field in " ".join(problems)
    with pytest.raises(hm.MetadataError):
        hm.compute_metadata_hash(m)


@pytest.mark.parametrize("bad", [True, False, 0, -5, 1.5, "100", None, float("nan")])
def test_bad_num_samples(bad):
    assert hm.validate_metadata(raw(num_samples=bad))[0] == hm.INVALID_METADATA


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "1", None])
def test_bad_round_id(bad):
    assert hm.validate_metadata(raw(round_id=bad))[0] == hm.INVALID_METADATA


@pytest.mark.parametrize("bad", ["A" * 64, "a" * 63, "a" * 65, "g" * 64, "", None, 123, "sha256:" + "a" * 64])
def test_bad_weights_hash(bad):
    assert hm.validate_metadata(raw(weights_hash=bad))[0] == hm.INVALID_METADATA


@pytest.mark.parametrize("bad", ["2026-12-04", "2026-12-04 09:00:00", "2026-12-04T09:00:00", "2026-12-04T09:00:00+07:00",
                                 "04/12/2026", "", None, 1796374800])
def test_bad_timestamp(bad):
    assert hm.validate_metadata(raw(timestamp=bad))[0] == hm.INVALID_METADATA


@pytest.mark.parametrize("field", ["task_id", "model_id", "model_version", "update_id", "participant_id", "nonce"])
@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_bad_string_fields(field, bad):
    assert hm.validate_metadata(raw(**{field: bad}))[0] == hm.INVALID_METADATA


def test_unsupported_hash_algorithm():
    assert hm.validate_metadata(raw(hash_algorithm="MD5"))[0] == hm.UNSUPPORTED_HASH_ALGORITHM
    assert hm.validate_metadata(raw(hash_algorithm="sha256"))[0] == hm.UNSUPPORTED_HASH_ALGORITHM


def test_version_mismatch():
    assert hm.validate_metadata(raw(contract_version="v1"))[0] == hm.VERSION_MISMATCH
    assert hm.validate_metadata(raw(serialization_version="v1"))[0] == hm.VERSION_MISMATCH


def test_nan_infinity_rejected_in_hash_input():
    m = raw(training_config_hash=None)
    m["dataset_version"] = float("inf")
    with pytest.raises(hm.MetadataError):
        hm.canonical_metadata_bytes(m)


def test_build_metadata_refuses_invalid_input():
    with pytest.raises(hm.MetadataError):
        base(num_samples=True)
    with pytest.raises(hm.MetadataError):
        base(weights_hash="xyz")


# ---------------------------------------------------------------- C. sai lệch / giả mạo
HASHED = [f for f in hm.REQUIRED_FIELDS if f != "hash_algorithm"]


@pytest.mark.parametrize("field", HASHED)
def test_changing_any_hashed_field_changes_hash(field):
    m = raw()
    h0 = hm.compute_metadata_hash(m)
    alt = {"round_id": 2, "num_samples": 101, "weights_hash": "b" * 64, "timestamp": "2026-12-04T09:00:01Z"}
    m2 = dict(m)
    m2[field] = alt.get(field, str(m[field]) + "x")
    assert hm.compute_metadata_hash(m2) != h0


@pytest.mark.parametrize("field", hm.EXCLUDED_FIELDS)
def test_excluded_fields_do_not_change_hash(field):
    m = raw()
    h0 = hm.compute_metadata_hash(m)
    m[field] = "bất kỳ giá trị nào"
    assert hm.compute_metadata_hash(m) == h0


def test_unknown_extra_fields_are_ignored():
    m = raw()
    h0 = hm.compute_metadata_hash(m)
    m["model_signature"] = "x" * 64
    m["global_model_hash_before"] = "y" * 64
    assert hm.compute_metadata_hash(m) == h0     # CHƯA có trong hợp đồng v2 -> không được bảo vệ bởi hash (mục mở)


def test_null_optional_differs_from_absent():
    absent = raw()
    null = raw(dataset_version=None)
    assert hm.compute_metadata_hash(absent) != hm.compute_metadata_hash(null)     # §4.2.1: null khác vắng mặt


def test_timestamp_forms_give_different_hashes_and_normalize_fixes_it():
    z, off = raw(timestamp="2026-12-04T09:00:00Z"), raw(timestamp="2026-12-04T09:00:00+00:00")
    assert hm.validate_metadata(z)[0] == hm.validate_metadata(off)[0] == hm.VALID
    assert hm.compute_metadata_hash(z) != hm.compute_metadata_hash(off)           # mục mở: phải chọn MỘT dạng
    off["timestamp"] = hm.normalize_timestamp(off["timestamp"])
    assert hm.compute_metadata_hash(z) == hm.compute_metadata_hash(off)
    with pytest.raises(hm.MetadataError):
        hm.normalize_timestamp("2026-12-04T09:00:00+07:00")


def test_config_hash_is_order_independent():
    assert hm.config_hash({"a": 1, "b": 2}) == hm.config_hash({"b": 2, "a": 1})
    assert hm.config_hash({"a": 1}) != hm.config_hash({"a": 2})


# ---------------------------------------------------------------- D. luồng sổ cái MÔ PHỎNG (§7–§8)
def test_submission_then_verify_valid():
    led, m = hm.MockLedger(), base()
    assert led.is_mock is True
    assert hm.check_submission(m, led, expected_round=1, allowed_participants=["c1", "c2"]) == hm.VALID
    assert hm.verify_update(m, led, recomputed_weights_hash=W) == hm.VALID


def test_replay_identical_is_idempotent_but_changed_content_is_duplicate():
    led, m = hm.MockLedger(), base()
    assert hm.check_submission(m, led, expected_round=1) == hm.VALID
    assert hm.check_submission(copy.deepcopy(m), led, expected_round=1) == hm.VALID            # §6.5
    other = base(weights_hash="b" * 64)
    assert hm.check_submission(other, led, expected_round=1) == hm.DUPLICATE_UPDATE


def test_nonce_reuse_with_new_update_id():
    led = hm.MockLedger()
    assert hm.check_submission(base(), led, expected_round=1) == hm.VALID
    assert hm.check_submission(base(update_id="task-1-r1-c1-b"), led, expected_round=1) == hm.NONCE_REUSED
    assert hm.check_submission(base(update_id="x2", participant_id="c2"), led, expected_round=1) == hm.VALID   # nonce theo participant


def test_wrong_round_and_unknown_participant():
    led = hm.MockLedger()
    assert hm.check_submission(base(round_id=2), led, expected_round=1) == hm.ROUND_MISMATCH
    assert hm.check_submission(base(), led, expected_round=1, allowed_participants=["c9"]) == hm.INVALID_METADATA


def test_tampered_metadata_hash_detected():
    led, m = hm.MockLedger(), base()
    m["num_samples"] = 999999                                    # sửa dữ liệu nhưng giữ metadata_hash cũ
    assert hm.check_submission(m, led, expected_round=1) == hm.METADATA_MISMATCH


def test_verify_not_found_and_weights_mismatch_and_metadata_mismatch():
    led, m = hm.MockLedger(), base()
    assert hm.verify_update(m, led, recomputed_weights_hash=W) == hm.NOT_FOUND
    hm.check_submission(m, led, expected_round=1)
    assert hm.verify_update(m, led, recomputed_weights_hash="c" * 64) == hm.INVALID
    forged = dict(m, num_samples=1)
    assert hm.verify_update(forged, led, recomputed_weights_hash=W) == hm.METADATA_MISMATCH


# ---------------------------------------------------------------- E. hash khớp KHÔNG phải phát hiện poisoning
def _toy_hash(weights):       # tuần tự hóa ĐỒ CHƠI (không phải sgod-torch-bin-v1) chỉ để minh họa
    return hashlib.sha256(b"toy|" + b"".join(struct.pack("<f", w) for w in weights)).hexdigest()


def test_poisoned_but_consistent_update_passes_hash_check():
    honest = [0.10, -0.20, 0.30, 0.05]
    poisoned = [-w * 1000 for w in honest]                       # lật dấu + khuếch đại: đầu độc mô hình
    meta = base(weights_hash=_toy_hash(poisoned))                # client độc hại tự băm đúng trọng số của mình
    led = hm.MockLedger()
    assert hm.check_submission(meta, led, expected_round=1) == hm.VALID
    assert hm.verify_update(meta, led, recomputed_weights_hash=_toy_hash(poisoned)) == hm.VALID
    # Hash chỉ chứng minh "đây đúng là thứ đã gửi/đã ghi nhận", không nói gì về việc trọng số có độc hay không.
    assert _toy_hash(poisoned) != _toy_hash(honest)


def test_tampering_after_hashing_is_detected_by_hash():
    honest = [0.10, -0.20, 0.30, 0.05]
    meta = base(weights_hash=_toy_hash(honest))
    led = hm.MockLedger()
    hm.check_submission(meta, led, expected_round=1)
    tampered_in_transit = [0.10, -0.20, 0.30, 9.99]
    assert hm.verify_update(meta, led, recomputed_weights_hash=_toy_hash(tampered_in_transit)) == hm.INVALID


# ---------------------------------------------------------------- F. trên artifact FL thật (skip nếu thiếu)
RUN = ROOT / "outputs/w06/docker_smoke"
CKPT = ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json"
MANIFEST = ROOT / "results/w07_b1/partition_manifest.json"
needs_real = pytest.mark.skipif(not (RUN.exists() and CKPT.exists() and MANIFEST.exists()), reason="thiếu artifact FL thật")


@pytest.fixture(scope="module")
def doc():
    return build_run_metadata(RUN, checkpoint_meta=json.loads(CKPT.read_text(encoding="utf-8")),
                              manifest=json.loads(MANIFEST.read_text(encoding="utf-8")))


@needs_real
def test_real_run_metadata_is_consistent(doc):
    res = check_run_consistency(doc)
    assert res and all(ok for _, ok, _ in res), [r for r in res if not r[1]]
    assert len(doc["updates"]) == 15 and len(doc["rounds"]) == 3


@needs_real
def test_real_run_marks_timestamp_as_mock(doc):
    assert doc["_info"]["mock_fields"] == ["timestamp"]
    assert all(u["sidecar"]["mock_fields"] == ["timestamp"] for u in doc["updates"])


@needs_real
def test_real_run_weights_hash_come_from_log_and_chain_starts_at_checkpoint(doc):
    assert doc["rounds"][0]["global_model_hash_before"] == doc["model"]["initial_state_dict_sha256"]
    assert all(len(u["metadata"]["weights_hash"]) == 64 for u in doc["updates"])


@needs_real
@pytest.mark.parametrize("mutation", ["num_samples", "round_total", "chain", "dup_weights"])
def test_consistency_check_catches_corruption(doc, mutation):
    d = copy.deepcopy(doc)
    if mutation == "num_samples":
        d["updates"][0]["metadata"]["num_samples"] += 1
    elif mutation == "round_total":
        d["rounds"][1]["total_samples"] += 7
    elif mutation == "chain":
        d["rounds"][1]["global_model_hash_before"] = "f" * 64
    else:
        d["updates"][1]["metadata"]["weights_hash"] = d["updates"][0]["metadata"]["weights_hash"]
    assert not all(ok for _, ok, _ in check_run_consistency(d))


@needs_real
def test_cross_run_collision_is_detected(doc):
    other = copy.deepcopy(doc)
    other["_info"]["source_run"] = "other"
    for u in other["updates"]:
        u["metadata"]["weights_hash"] = "d" * 64
    assert len(find_cross_run_collisions([doc, other])) == 15
    assert find_cross_run_collisions([doc]) == []


# ---------------------------------------------------------------- G. trọng số thật (cần torch; chạy trên Colab/Docker)
def test_real_checkpoint_state_dict_hash_matches_metadata():
    pytest.importorskip("torch")
    from models.w05_a2.mlp_model import compute_state_dict_sha256, verify_checkpoint
    pt = ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"
    model, meta = verify_checkpoint(pt)
    assert compute_state_dict_sha256(model.state_dict()) == meta["state_dict_sha256"]
    assert not math.isnan(sum(p.sum().item() for p in model.parameters()))


# ---------------------------------------------------------------- H. vector đối chiếu cho C
GOLDEN = ROOT / "results/w08_b1/golden_vectors.json"


@pytest.mark.skipif(not GOLDEN.exists(), reason="chưa sinh golden_vectors.json")
def test_golden_vectors_file_matches_library():
    g = json.loads(GOLDEN.read_text(encoding="utf-8"))
    by = {v["id"]: v for v in g["vectors"]}
    for v in g["vectors"]:
        assert hm.compute_metadata_hash(v["input"]) == v["metadata_hash"], v["id"]
        assert hm.canonical_metadata_bytes(v["input"]).decode("utf-8") == v["canonical_json"], v["id"]
    assert by["F_excluded_fields_ignored"]["metadata_hash"] == by["A_required_only"]["metadata_hash"]
    assert len({by[k]["metadata_hash"] for k in ("A_required_only", "D_optional_null", "E_timestamp_offset")}) == 3


def _no_hash(**over):
    m = base(**over)
    m.pop("metadata_hash")
    return m


@pytest.mark.parametrize("change", [{"num_samples": 999999}, {"timestamp": "2030-01-01T00:00:00Z"},
                                    {"dataset_version": "khac"}])
def test_change_is_detected_even_without_metadata_hash(change):
    led = hm.MockLedger()
    assert hm.check_submission(_no_hash(), led, expected_round=1) == hm.VALID
    assert hm.check_submission(_no_hash(), led, expected_round=1) == hm.VALID
    assert hm.check_submission(_no_hash(**change), led, expected_round=1) == hm.DUPLICATE_UPDATE
    assert hm.verify_update(_no_hash(**change), led, recomputed_weights_hash=W) == hm.METADATA_MISMATCH


def test_verify_rejects_wrong_supplied_hash_and_missing_field():
    led, m = hm.MockLedger(), base()
    hm.check_submission(m, led, expected_round=1)
    assert hm.verify_update(dict(m, metadata_hash="0" * 64), led, recomputed_weights_hash=W) == hm.METADATA_MISMATCH
    del m["timestamp"]
    assert hm.verify_update(m, led, recomputed_weights_hash=W) == hm.INVALID_METADATA


@pytest.mark.parametrize("field,bad", [("weights_hash", W + "\n"), ("training_config_hash", W + "\n"),
                                       ("metadata_hash", W + "\n"), ("timestamp", "2026-12-04T09:00:00Z\n"),
                                       ("timestamp", "2026-13-99T99:99:99Z"), ("timestamp", "2026-02-30T09:00:00Z")])
def test_trailing_newline_and_impossible_time_are_rejected(field, bad):
    assert hm.validate_metadata(raw(**{field: bad}))[0] == hm.INVALID_METADATA
