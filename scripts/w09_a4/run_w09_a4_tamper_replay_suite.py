#!/usr/bin/env python3
"""SGOD-P3-W09-A4: Automated Weight Tampering & Replay Verification Suite (REQ-09).

Owner: A4 — Huynh Le Yen Nhi (Group 6, UTH — SGOD FL-BC-IDS)
Reviewer: C3 (Anh)
Aligns with:
  - reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md (PR #54)
  - docs/W08-C2-VERIFY-HOOK-ERROR-MODEL.md (PR #66)
  - src/w08_b1/hash_metadata.py (PR #58, contract_version='v2')
  - blockchain/simulator.py (aligned for cross-check with PR #76; executes on MockLedger (marked_local_mock_v2))

Exports (isolated inside results/w09_a4/, UTF-8 no BOM, LF, zero local paths):
  - w09_a4_tamper_replay_matrix.csv
  - w09_a4_tamper_replay_report.json
  - w09_a4_test_log.txt
  - SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import struct
import sys
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w08_b1.hash_metadata import (  # noqa: E402
    DUPLICATE_UPDATE,
    INVALID,
    METADATA_MISMATCH,
    NONCE_REUSED,
    NOT_FOUND,
    ROUND_MISMATCH,
    VALID,
    MockLedger,
    build_metadata,
    check_submission,
    verify_update,
)

WEIGHT_SERIALIZATION_FORMAT = "sgod-torch-bin-v1"
TASK_ID = "sgod-can-ids-w09"
ALLOWED_PARTICIPANTS: tuple[str, ...] = ("client-01", "client-02", "client-03")

MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "cnn1d_23f",
        "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
        "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json",
    ),
    (
        "mlp_23f",
        "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
        "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json",
    ),
)


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_canonical_weights_hash(state_dict: dict[str, np.ndarray]) -> str:
    """Compute canonical sgod-torch-bin-v1 state_dict SHA-256 matching A2/C2/C3."""
    digest = hashlib.sha256()
    digest.update(f"{WEIGHT_SERIALIZATION_FORMAT}|".encode())
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key], dtype=np.float32)
        header = f"{key}|{arr.ndim}|{tuple(int(d) for d in arr.shape)}|float32|".encode()
        digest.update(header)
        digest.update(arr.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def serialize_state_dict_v1(state_dict: dict[str, np.ndarray]) -> bytes:
    """Deterministic binary envelope with magic header + length-prefixed JSON + float32 bytes + trailing SHA-256."""
    manifest: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key])
        if arr.dtype != np.float32:
            raise TypeError(f"DTYPE_MISMATCH:{key}:{arr.dtype}")
        raw = arr.astype("<f4", copy=False).tobytes(order="C")
        manifest.append({"key": key, "shape": [int(d) for d in arr.shape], "nbytes": len(raw)})
        chunks.append(raw)
    meta_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = b"SGODv1" + struct.pack("<I", len(meta_bytes)) + meta_bytes + b"".join(chunks)
    checksum = hashlib.sha256(body).digest()
    return body + checksum


def deserialize_state_dict_v1(payload: bytes) -> OrderedDict[str, np.ndarray]:
    """Decode and checksum-verify binary payload; raises ValueError('PAYLOAD_CORRUPTED') on corruption."""
    if len(payload) < 6 + 4 + 32 or payload[:6] != b"SGODv1":
        raise ValueError("PAYLOAD_CORRUPTED")
    body, expected_digest = payload[:-32], payload[-32:]
    if hashlib.sha256(body).digest() != expected_digest:
        raise ValueError("PAYLOAD_CORRUPTED")
    meta_len = struct.unpack("<I", body[6:10])[0]
    if 10 + meta_len > len(body):
        raise ValueError("PAYLOAD_CORRUPTED")
    try:
        manifest = json.loads(body[10 : 10 + meta_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("PAYLOAD_CORRUPTED") from exc
    offset = 10 + meta_len
    out: OrderedDict[str, np.ndarray] = OrderedDict()
    for entry in manifest:
        nbytes = int(entry["nbytes"])
        if offset + nbytes > len(body):
            raise ValueError("PAYLOAD_CORRUPTED")
        arr = np.frombuffer(body[offset : offset + nbytes], dtype="<f4").reshape(tuple(entry["shape"])).copy()
        out[str(entry["key"])] = arr
        offset += nbytes
    if offset != len(body):
        raise ValueError("PAYLOAD_CORRUPTED")
    return out


def load_real_checkpoint_state_dict(
    ckpt_path: Path,
    meta_path: Path,
) -> tuple[OrderedDict[str, np.ndarray], dict[str, Any]]:
    """Load real frozen A2 checkpoint weights and cryptographically verify state_dict_sha256."""
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    if sha256_file(ckpt_path) != meta["checkpoint_sha256"]:
        raise ValueError(f"checkpoint_sha256 mismatch for {ckpt_path.name}")
    keys: list[str] = list(meta["state_dict_keys"])
    shapes: dict[str, list[int]] = dict(meta["state_dict_shapes"])
    sd: OrderedDict[str, np.ndarray] = OrderedDict()
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        names = zf.namelist()
        data_prefix = next((n.rsplit("/", 1)[0] for n in names if n.endswith("/data/0")), None)
        if data_prefix is None:
            raise ValueError(f"Missing data/0 in {ckpt_path.name}")
        for idx, key in enumerate(keys):
            raw = zf.read(f"{data_prefix}/{idx}")
            sd[key] = np.frombuffer(raw, dtype="<f4").reshape(tuple(int(d) for d in shapes[key])).copy()
    if compute_canonical_weights_hash(sd) != meta["state_dict_sha256"]:
        raise ValueError(f"state_dict_sha256 mismatch for {ckpt_path.name}")
    return sd, meta


def _flip_float32_bit(arr: np.ndarray, bit_index: int) -> np.ndarray:
    """Return a copy of arr with a single IEEE-754 bit flipped in element 0."""
    out = arr.copy()
    flat_u32 = out.view(np.uint32).reshape(-1)
    flat_u32[0] = np.uint32(int(flat_u32[0]) ^ (1 << bit_index))
    return out


class VerifyGateSimulator:
    """Layer-1A (Hash Ledger) + Layer-1B (Validator/Freshness) verification gate aligned with W08-C2/B1/C3."""

    def __init__(
        self,
        *,
        expected_round: int,
        expected_model_id: str,
        expected_model_version: str,
        expected_keys: list[str],
        expected_shapes: dict[str, list[int]],
        allowed_participants: tuple[str, ...] = ALLOWED_PARTICIPANTS,
    ) -> None:
        self.expected_round = expected_round
        self.expected_model_id = expected_model_id
        self.expected_model_version = expected_model_version
        self.expected_keys = expected_keys
        self.expected_shapes = expected_shapes
        self.allowed_participants = set(allowed_participants)
        self.accepted_clients_in_round: set[tuple[str, int, str]] = set()
        self.ledger = MockLedger()
        self.ledger_backend = "marked_local_mock_v2"

    def record_on_ledger(self, meta: dict[str, Any]) -> str:
        """Record a client update on the simulated v2 ledger (returns VALID or rejection code)."""
        if meta.get("participant_id") not in self.allowed_participants:
            return "UNAUTHORIZED_PARTICIPANT"
        return check_submission(
            meta,
            self.ledger,
            expected_round=self.expected_round,
            allowed_participants=self.allowed_participants,
        )

    def verify_received_package(
        self,
        meta: dict[str, Any],
        *,
        state_dict: dict[str, np.ndarray] | None = None,
        wire_payload: bytes | None = None,
        enforce_key_order: bool = False,
    ) -> tuple[bool, str, str]:
        """Verify incoming update at FLServer boundary. Returns (accepted, status_code, layer_caught)."""
        # 1. Participant & round freshness guard (Layer 1B)
        if meta.get("participant_id") not in self.allowed_participants:
            return False, "UNAUTHORIZED_PARTICIPANT", "L1B_VALIDATOR"
        if meta.get("round_id") != self.expected_round:
            return False, ROUND_MISMATCH, "L1B_VALIDATOR"
        if meta.get("model_id") != self.expected_model_id or meta.get("model_version") != self.expected_model_version:
            return False, "MODEL_VERSION_MISMATCH", "L1B_VALIDATOR"

        client_round_key = (str(meta.get("task_id")), int(meta["round_id"]), str(meta.get("participant_id")))
        if client_round_key in self.accepted_clients_in_round:
            return False, "DUPLICATE_CLIENT_UPDATE", "L1B_VALIDATOR"

        # 2. Transport deserialization check (Layer 1A/Transport)
        if wire_payload is not None:
            try:
                state_dict = deserialize_state_dict_v1(wire_payload)
            except ValueError as exc:
                return False, str(exc), "L1A_TRANSPORT"

        if state_dict is None:
            return False, "PAYLOAD_CORRUPTED", "L1A_TRANSPORT"

        # 3. State-dict schema, dtype & finiteness checks (Layer 1B)
        recv_keys = list(state_dict.keys())
        if set(recv_keys) != set(self.expected_keys):
            return False, "STATE_DICT_SCHEMA_MISMATCH", "L1B_VALIDATOR"
        if enforce_key_order and recv_keys != self.expected_keys:
            return False, "STATE_DICT_SCHEMA_MISMATCH", "L1B_VALIDATOR"
        for key in self.expected_keys:
            arr = state_dict[key]
            if arr.dtype != np.float32:
                return False, "DTYPE_MISMATCH", "L1B_VALIDATOR"
            if list(arr.shape) != self.expected_shapes[key]:
                return False, "STATE_DICT_SCHEMA_MISMATCH", "L1B_VALIDATOR"
            if not np.all(np.isfinite(arr)):
                return False, "NON_FINITE_TENSOR", "L1B_VALIDATOR"

        # 4. Canonical weights_hash & ledger verification (Layer 1A)
        recomputed_hash = compute_canonical_weights_hash(state_dict)
        v_status = verify_update(meta, self.ledger, recomputed_weights_hash=recomputed_hash)
        if v_status == INVALID:
            return False, "WEIGHTS_HASH_MISMATCH", "L1A_BLOCKCHAIN_HASH"
        if v_status == NOT_FOUND:
            return False, NOT_FOUND, "L1A_BLOCKCHAIN_HASH"
        if v_status != VALID:
            return False, v_status, "L1A_BLOCKCHAIN_HASH"

        self.accepted_clients_in_round.add(client_round_key)
        return True, VALID, "NONE_ACCEPTED"


def _make_meta(
    *,
    model_id: str,
    model_version: str,
    round_id: int,
    update_id: str,
    participant_id: str,
    weights_hash: str,
    num_samples: int,
    nonce: str,
) -> dict[str, Any]:
    return build_metadata(
        task_id=TASK_ID,
        model_id=model_id,
        model_version=model_version,
        round_id=round_id,
        update_id=update_id,
        participant_id=participant_id,
        weights_hash=weights_hash,
        serialization_version=WEIGHT_SERIALIZATION_FORMAT,
        num_samples=num_samples,
        nonce=nonce,
        timestamp="2026-12-29T12:00:00Z",
    )


def run_scenarios_for_model(
    model_label: str,
    base_sd: OrderedDict[str, np.ndarray],
    ckpt_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Execute all 18 tamper, replay, metadata-spoofing & security-boundary scenarios for one model."""
    model_id = str(ckpt_meta["model_id"])
    model_version = str(ckpt_meta["model_version"])
    expected_keys = list(ckpt_meta["state_dict_keys"])
    expected_shapes = dict(ckpt_meta["state_dict_shapes"])
    clean_hash = compute_canonical_weights_hash(base_sd)
    clean_wire = serialize_state_dict_v1(base_sd)
    first_key = expected_keys[0]
    head_key = expected_keys[-2]  # classifier.weight

    def new_gate() -> VerifyGateSimulator:
        return VerifyGateSimulator(
            expected_round=2,
            expected_model_id=model_id,
            expected_model_version=model_version,
            expected_keys=expected_keys,
            expected_shapes=expected_shapes,
        )

    rows: list[dict[str, Any]] = []

    def record_result(
        scenario_id: str,
        group: str,
        w08_ref: str,
        expected_accepted: bool,
        expected_code: str,
        actual_accepted: bool,
        actual_code: str,
        layer_caught: str,
        requires_l2_l3: bool = False,
        note: str = "",
    ) -> None:
        passed = (actual_accepted == expected_accepted) and (actual_code == expected_code)
        rows.append({
            "model_label": model_label,
            "model_id": model_id,
            "model_version": model_version,
            "scenario_id": scenario_id,
            "scenario_group": group,
            "w08_a4_ref": w08_ref,
            "ledger_backend": "marked_local_mock_v2",
            "expected_accepted": expected_accepted,
            "actual_accepted": actual_accepted,
            "expected_code": expected_code,
            "actual_code": actual_code,
            "layer_caught": layer_caught,
            "requires_l2_l3_defense": requires_l2_l3,
            "scenario_passed": passed,
            "note": note,
        })

    # 1. Intact baseline
    g = new_gate()
    m1 = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-01", participant_id="client-01", weights_hash=clean_hash, num_samples=512, nonce="n-01")
    assert g.record_on_ledger(m1) == VALID
    acc, code, layer = g.verify_received_package(m1, wire_payload=clean_wire)
    record_result("intact_valid_update", "intact_baseline", "CLEAN", True, VALID, acc, code, layer, note="0% false rejection")

    # 2. Tamper 1 bit LSB
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_lsb = OrderedDict(base_sd)
    sd_lsb[first_key] = _flip_float32_bit(base_sd[first_key], 0)
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_lsb)
    record_result("tamper_bit_flip_lsb", "weight_tampering", "ATK-T1", False, "WEIGHTS_HASH_MISMATCH", acc, code, layer)

    # 3. Tamper 1 bit exponent (bit 23 in IEEE-754 float32)
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_exp = OrderedDict(base_sd)
    sd_exp[first_key] = _flip_float32_bit(base_sd[first_key], 23)
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_exp)
    record_result("tamper_bit_flip_exponent", "weight_tampering", "ATK-T2", False, "WEIGHTS_HASH_MISMATCH", acc, code, layer)

    # 4. Corrupted / truncated wire payload
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    acc, code, layer = g.verify_received_package(m1, wire_payload=clean_wire[:-17])
    record_result("tamper_corrupted_truncated_payload", "weight_tampering", "ATK-T3", False, "PAYLOAD_CORRUPTED", acc, code, layer)

    # 5. NaN weights injected
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_nan = OrderedDict((k, v.copy()) for k, v in base_sd.items())
    sd_nan[first_key].reshape(-1)[0] = np.nan
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_nan)
    record_result("tamper_nan_weights", "weight_tampering", "ATK-T3", False, "NON_FINITE_TENSOR", acc, code, layer)

    # 6. Inf weights injected
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_inf = OrderedDict((k, v.copy()) for k, v in base_sd.items())
    sd_inf[first_key].reshape(-1)[0] = np.inf
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_inf)
    record_result("tamper_inf_weights", "weight_tampering", "ATK-T3", False, "NON_FINITE_TENSOR", acc, code, layer)

    # 7. Missing state_dict key
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_miss = OrderedDict((k, v) for k, v in base_sd.items() if k != head_key)
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_miss)
    record_result("tamper_missing_state_dict_key", "weight_tampering", "ATK-T3", False, "STATE_DICT_SCHEMA_MISMATCH", acc, code, layer)

    # 8. Wrong dtype (float64)
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    sd_f64 = OrderedDict((k, v.astype(np.float64) if k == first_key else v) for k, v in base_sd.items())
    acc, code, layer = g.verify_received_package(m1, state_dict=sd_f64)
    record_result("tamper_wrong_dtype_float64", "weight_tampering", "ATK-T3", False, "DTYPE_MISMATCH", acc, code, layer)

    # 9. Replay duplicate client in same round
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    acc1, _, _ = g.verify_received_package(m1, state_dict=base_sd)
    assert acc1 is True
    acc, code, layer = g.verify_received_package(m1, state_dict=base_sd)
    record_result("replay_duplicate_client_same_round", "replay_and_metadata", "ATK-R2", False, "DUPLICATE_CLIENT_UPDATE", acc, code, layer)

    # 10. Replay stale round_id (round 1 submitted during round 2)
    g = new_gate()
    m_stale = _make_meta(model_id=model_id, model_version=model_version, round_id=1, update_id="upd-r1", participant_id="client-01", weights_hash=clean_hash, num_samples=512, nonce="n-r1")
    acc, code, layer = g.verify_received_package(m_stale, state_dict=base_sd)
    record_result("replay_stale_round_id", "replay_and_metadata", "ATK-R1", False, ROUND_MISMATCH, acc, code, layer)

    # 11. Duplicate update_id with different content on ledger
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    m_dup = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-01", participant_id="client-01", weights_hash=clean_hash, num_samples=999, nonce="n-01b")
    sub_code = g.record_on_ledger(m_dup)
    record_result("replay_duplicate_update_id_diff_content", "replay_and_metadata", "ATK-R2", False, DUPLICATE_UPDATE, sub_code == VALID, sub_code, "L1A_BLOCKCHAIN_HASH")

    # 12. Reused nonce for new update_id on ledger
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    m_nonce = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-02", participant_id="client-01", weights_hash=clean_hash, num_samples=512, nonce="n-01")
    sub_code = g.record_on_ledger(m_nonce)
    record_result("replay_reused_nonce", "replay_and_metadata", "ATK-R2", False, NONCE_REUSED, sub_code == VALID, sub_code, "L1A_BLOCKCHAIN_HASH")

    # 13. Metadata num_samples tampered after ledger recording
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    m_tamper_nk = copy.deepcopy(m1)
    m_tamper_nk["num_samples"] = 5120
    acc, code, layer = g.verify_received_package(m_tamper_nk, state_dict=base_sd)
    record_result("metadata_tampered_num_samples", "replay_and_metadata", "ATK-T3", False, METADATA_MISMATCH, acc, code, layer)

    # 14. Metadata model_version mismatch
    g = new_gate()
    assert g.record_on_ledger(m1) == VALID
    m_ver = copy.deepcopy(m1)
    m_ver["model_version"] = "9.9.9"
    acc, code, layer = g.verify_received_package(m_ver, state_dict=base_sd)
    record_result("metadata_tampered_model_version", "replay_and_metadata", "ATK-R3", False, "MODEL_VERSION_MISMATCH", acc, code, layer)

    # 15. Unrecorded update (NOT_FOUND on ledger)
    g = new_gate()
    m_unrec = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-ghost", participant_id="client-02", weights_hash=clean_hash, num_samples=512, nonce="n-ghost")
    acc, code, layer = g.verify_received_package(m_unrec, state_dict=base_sd)
    record_result("unrecorded_update_not_found", "replay_and_metadata", "ATK-R3", False, NOT_FOUND, acc, code, layer)

    # 16. Unauthorized participant
    g = new_gate()
    m_unauth = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-rogue", participant_id="rogue-99", weights_hash=clean_hash, num_samples=512, nonce="n-rogue")
    acc, code, layer = g.verify_received_package(m_unauth, state_dict=base_sd)
    record_result("unauthorized_participant", "replay_and_metadata", "ATK-R3", False, "UNAUTHORIZED_PARTICIPANT", acc, code, layer)

    # 17. Security boundary: Poisoned-but-valid-hash (sign_flip) -> L1 returns VALID (must be caught by L2/L3!)
    g = new_gate()
    sd_sf = OrderedDict((k, (-v).astype(np.float32)) for k, v in base_sd.items())
    h_sf = compute_canonical_weights_hash(sd_sf)
    m_sf = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-sf", participant_id="client-03", weights_hash=h_sf, num_samples=512, nonce="n-sf")
    assert g.record_on_ledger(m_sf) == VALID
    acc, code, layer = g.verify_received_package(m_sf, state_dict=sd_sf)
    record_result(
        "poisoned_valid_hash_sign_flip",
        "security_boundary_poisoning",
        "ATK-P3",
        True,
        VALID,
        acc,
        code,
        "L1_BYPASS_REQUIRES_L2_L3",
        requires_l2_l3=True,
        note="Hash proves integrity only, NOT benign weights; L2/L3 quarantine required (W10)",
    )

    # 18. Security boundary: Poisoned-but-valid-hash (classifier head) -> L1 returns VALID
    g = new_gate()
    sd_hd = OrderedDict((k, ((-3.0 * v).astype(np.float32) if k == head_key else v.copy())) for k, v in base_sd.items())
    h_hd = compute_canonical_weights_hash(sd_hd)
    m_hd = _make_meta(model_id=model_id, model_version=model_version, round_id=2, update_id="upd-hd", participant_id="client-03", weights_hash=h_hd, num_samples=512, nonce="n-hd")
    assert g.record_on_ledger(m_hd) == VALID
    acc, code, layer = g.verify_received_package(m_hd, state_dict=sd_hd)
    record_result(
        "poisoned_valid_hash_classifier_head",
        "security_boundary_poisoning",
        "ATK-P4",
        True,
        VALID,
        acc,
        code,
        "L1_BYPASS_REQUIRES_L2_L3",
        requires_l2_l3=True,
        note="Valid-hash head poisoning bypasses L1; requires per-layer L2 norm + Val Gate (W10)",
    )

    return rows


def run_w09_a4_suite(repo_root: Path = REPO_ROOT, output_dir: Path | None = None) -> dict[str, Any]:
    """Run full 36-scenario tamper & replay suite across cnn1d_23f & mlp_23f and export results/w09_a4/."""
    out_dir = output_dir if output_dir is not None else (repo_root / "results" / "w09_a4")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    verified_models: dict[str, dict[str, str]] = {}
    for label, rel_pt, rel_meta in MODEL_SPECS:
        sd, meta = load_real_checkpoint_state_dict(repo_root / rel_pt, repo_root / rel_meta)
        verified_models[label] = {
            "model_id": str(meta["model_id"]),
            "model_version": str(meta["model_version"]),
            "checkpoint_sha256": str(meta["checkpoint_sha256"]),
            "state_dict_sha256": str(meta["state_dict_sha256"]),
        }
        all_rows.extend(run_scenarios_for_model(label, sd, meta))

    tamper_rows = [r for r in all_rows if r["scenario_group"] == "weight_tampering"]
    replay_rows = [r for r in all_rows if r["scenario_group"] == "replay_and_metadata"]
    intact_rows = [r for r in all_rows if r["scenario_group"] == "intact_baseline"]
    poison_rows = [r for r in all_rows if r["scenario_group"] == "security_boundary_poisoning"]

    kpis = {
        "total_scenarios": len(all_rows),
        "all_scenarios_passed": all(r["scenario_passed"] for r in all_rows),
        "weight_tampering_detection_rate": round(
            sum(1 for r in tamper_rows if not r["actual_accepted"]) / len(tamper_rows), 6
        ),
        "replay_metadata_rejection_rate": round(
            sum(1 for r in replay_rows if not r["actual_accepted"]) / len(replay_rows), 6
        ),
        "benign_false_rejection_rate": round(
            sum(1 for r in intact_rows if not r["actual_accepted"]) / len(intact_rows), 6
        ),
        "l1_valid_hash_poisoning_bypass_rate": round(
            sum(1 for r in poison_rows if r["actual_accepted"]) / len(poison_rows), 6
        ),
    }

    csv_path = out_dir / "w09_a4_tamper_replay_matrix.csv"
    csv_fields = [
        "model_label",
        "model_id",
        "model_version",
        "scenario_id",
        "scenario_group",
        "w08_a4_ref",
        "ledger_backend",
        "expected_accepted",
        "actual_accepted",
        "expected_code",
        "actual_code",
        "layer_caught",
        "requires_l2_l3_defense",
        "scenario_passed",
        "note",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    report = {
        "task": "SGOD-P3-W09-A4",
        "req": "REQ-09",
        "version": "1.0.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "reviewer": "C3 (Anh)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_backend": "marked_local_mock_v2",
        "honesty_note": (
            "Executed on real frozen A2 checkpoints (cnn1d_23f v2.0.0 & mlp_23f v1.0.0) with "
            "src/w08_b1/hash_metadata.py v2 MockLedger (SIMULATED_HASH_LEDGER / MOCK_MARKED). "
            "Layer-1 hash verification proves transit/ledger integrity ONLY, NOT benign model weights; "
            "valid-hash poisoning scenarios (ATK-P3/P4) explicitly confirm L1 bypass and require L2/L3 defense in W10."
        ),
        "verified_models": verified_models,
        "kpis": kpis,
        "scenarios": all_rows,
    }
    report_path = out_dir / "w09_a4_tamper_replay_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    log_lines = [
        "SGOD-P3-W09-A4 Tamper & Replay Verification Log (v1.0.0)",
        f"ledger_backend: {report['ledger_backend']} (MOCK_MARKED)",
        f"total_scenarios: {kpis['total_scenarios']} | all_passed: {kpis['all_scenarios_passed']}",
        (
            f"KPIs: tamper_det={kpis['weight_tampering_detection_rate']:.4f} "
            f"replay_rej={kpis['replay_metadata_rejection_rate']:.4f} "
            f"benign_frr={kpis['benign_false_rejection_rate']:.4f} "
            f"l1_poison_bypass={kpis['l1_valid_hash_poisoning_bypass_rate']:.4f}"
        ),
    ]
    for r in all_rows:
        log_lines.append(
            f"[{'PASS' if r['scenario_passed'] else 'FAIL'}] {r['model_label']} | "
            f"{r['scenario_id']} ({r['w08_a4_ref']}) -> code={r['actual_code']} layer={r['layer_caught']}"
        )
    log_path = out_dir / "w09_a4_test_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8", newline="\n")

    tracked = [csv_path, report_path, log_path]
    sums_lines = [f"{sha256_file(p)}  {p.name}" for p in tracked]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P3-W09-A4 tamper & replay verification suite.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    rep = run_w09_a4_suite(repo_root=args.repo_root, output_dir=args.output_dir)
    print(json.dumps({"task": rep["task"], "ledger_backend": rep["ledger_backend"], "kpis": rep["kpis"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

