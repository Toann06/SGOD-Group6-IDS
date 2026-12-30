"""Unit, ledger contract, 3-mode verification, determinism, and artifact tests for SGOD-P3-W09-A2."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from scripts.w09_a2.run_w09_a2_fl_integrity_audit import (  # noqa: E402
    _compute_kpi_summary,
    run_w09_a2_audit,
)
from src.federated.serialization import serialize_weights  # noqa: E402
from src.w09_a2.fl_integrity_runner import (  # noqa: E402
    DEFAULT_SCENARIOS,
    FLIntegrityGate,
    MarkedContractV2Ledger,
    _make_package,
    build_contract_v2_metadata,
    build_honest_client_updates,
    evaluate_model_snapshot,
    run_fl_integrity_scenario,
)


class _TinyContractModel(torch.nn.Module):
    """Minimal deterministic 5-class model exposing A2/C2 contract attributes."""

    model_id = "tiny_ids_test"
    model_version = "1.0.0"

    def __init__(self, in_dim: int = 8) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(in_dim, 16)
        self.classifier = torch.nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.backbone(x)))

    def compute_model_signature(self) -> str:
        return "a" * 64

    def export_cpu_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict(
            (k, v.detach().cpu().to(dtype=torch.float32).clone().contiguous())
            for k, v in self.state_dict().items()
        )


def _make_synthetic_bundle() -> tuple[
    _TinyContractModel,
    list[tuple[str, OrderedDict[str, torch.Tensor], int]],
    torch.Tensor,
    np.ndarray,
    torch.Tensor,
    np.ndarray,
]:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = _TinyContractModel(in_dim=8)
    # Create linearly separable 5-class synthetic data so the base model has strong F1
    centers = rng.normal(0.0, 3.0, size=(5, 8)).astype(np.float32)
    y_train = np.tile(np.arange(5, dtype=np.int64), 30)
    x_train = torch.from_numpy(centers[y_train] + rng.normal(0.0, 0.2, size=(len(y_train), 8)).astype(np.float32))
    y_eval = np.tile(np.arange(5, dtype=np.int64), 10)
    x_eval = torch.from_numpy(centers[y_eval] + rng.normal(0.0, 0.2, size=(len(y_eval), 8)).astype(np.float32))

    # Quickly fit base model so before_macro_f1 is high
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(40):
        opt.zero_grad()
        loss_fn(model(x_train), torch.from_numpy(y_train)).backward()
        opt.step()
    model.eval()

    honest = build_honest_client_updates(
        model,
        x_train,
        y_train,
        num_clients=3,
        samples_per_client=40,
        lr=1e-4,
        batch_size=16,
        seed=42,
    )
    return model, honest, x_train, y_train, x_eval, y_eval


def test_marked_ledger_allowlist_idempotency_and_replay_guards() -> None:
    model = _TinyContractModel()
    sd = model.export_cpu_state_dict()
    task_id = "SGOD-W09-TEST"
    ledger = MarkedContractV2Ledger(
        authorized_writers=["gw"],
        authorized_participants={task_id: ["client_0", "client_1"]},
        authorized_readers=["server"],
    )

    pkg0 = _make_package(
        task_id=task_id,
        round_id=2,
        client_id="client_0",
        update_id="u-001",
        nonce="n-001",
        model=model,
        state_dict=sd,
        num_samples=50,
    )
    meta0 = build_contract_v2_metadata(pkg0)

    # Unauthorized writer / reader / participant must be blocked
    with pytest.raises(PermissionError, match="WRITER_NOT_AUTHORIZED"):
        ledger.write_hash("rogue_writer", meta0)
    with pytest.raises(PermissionError, match="READER_NOT_AUTHORIZED"):
        ledger.read_hash("rogue_reader", task_id=task_id, update_id="u-001")

    pkg_rogue = _make_package(
        task_id=task_id,
        round_id=2,
        client_id="rogue_client",
        update_id="u-rogue",
        nonce="n-rogue",
        model=model,
        state_dict=sd,
        num_samples=50,
    )
    with pytest.raises(PermissionError, match="PARTICIPANT_NOT_AUTHORIZED"):
        ledger.write_hash("gw", build_contract_v2_metadata(pkg_rogue))

    # First write + exact canonical idempotent retry return identical receipt
    rec1 = ledger.write_hash("gw", meta0)
    rec1_retry = ledger.write_hash("gw", meta0)
    assert rec1.transaction_id == rec1_retry.transaction_id
    assert ledger.record_count == 1

    # Reusing update_id with modified metadata raises DUPLICATE_UPDATE_CONFLICT
    meta0_conflict = build_contract_v2_metadata(pkg0, num_samples_override=999)
    with pytest.raises(ValueError, match="DUPLICATE_UPDATE_CONFLICT"):
        ledger.write_hash("gw", meta0_conflict)

    # Reusing nonce on a new update_id raises NONCE_REUSE
    pkg0_nonce = _make_package(
        task_id=task_id,
        round_id=3,
        client_id="client_0",
        update_id="u-002",
        nonce="n-001",
        model=model,
        state_dict=sd,
        num_samples=50,
    )
    with pytest.raises(ValueError, match="NONCE_REUSE"):
        ledger.write_hash("gw", build_contract_v2_metadata(pkg0_nonce))

    # Second distinct update by same client in same round raises DUPLICATE_CLIENT_UPDATE
    pkg0_dup_round = _make_package(
        task_id=task_id,
        round_id=2,
        client_id="client_0",
        update_id="u-003",
        nonce="n-003",
        model=model,
        state_dict=sd,
        num_samples=50,
    )
    with pytest.raises(ValueError, match="DUPLICATE_CLIENT_UPDATE"):
        ledger.write_hash("gw", build_contract_v2_metadata(pkg0_dup_round))


def test_all_14_scenarios_synthetic_end_to_end_and_kpis() -> None:
    model, honest, _, _, x_eval, y_eval = _make_synthetic_bundle()
    before_snap, before_logits = evaluate_model_snapshot(model, x_eval, y_eval, temperature=1.0)
    assert before_snap.macro_f1 > 0.90

    rows: list[dict[str, object]] = []
    for sc_id, sc_group, mode in DEFAULT_SCENARIOS:
        res, events = run_fl_integrity_scenario(
            model_label="tiny_test",
            base_model=model,
            honest_updates=honest,
            x_eval=x_eval,
            y_eval=y_eval,
            before_snapshot=before_snap,
            before_logits=before_logits,
            scenario_id=sc_id,
            scenario_group=sc_group,
            defense_mode=mode,
            probe_x=x_eval,
            probe_y=y_eval,
            probe_ref_logits=before_logits,
            probe_slice_size=len(y_eval),
        )
        assert len(events) == res.total_submissions
        assert res.round_status == "completed"
        rows.append(res.to_dict())

    kpi = _compute_kpi_summary(rows)
    assert kpi["total_runs"] == 14
    assert kpi["intact_benign_false_rejections"] == 0
    assert kpi["transit_tampering_l1_blocked"] == "4/4"
    assert kpi["replay_and_metadata_l1_blocked"] == "6/6"
    assert kpi["valid_hash_poisoning_l1_bypassed"] == "2/2"
    assert kpi["valid_hash_poisoning_l123_quarantined"] == "2/2"


def test_gate_rejects_invalid_defense_mode_and_missing_probe_data() -> None:
    model = _TinyContractModel()
    ledger = MarkedContractV2Ledger(
        authorized_writers=["gw"],
        authorized_participants={"t1": ["c0"]},
        authorized_readers=["srv"],
    )
    with pytest.raises(ValueError, match="INVALID_DEFENSE_MODE"):
        FLIntegrityGate(
            task_id="t1",
            round_id=2,
            reference_model=model,
            defense_mode="invalid_mode",
            ledger=ledger,
            reader_id="srv",
        )

    gate = FLIntegrityGate(
        task_id="t1",
        round_id=2,
        reference_model=model,
        defense_mode="three_layer_gate",
        ledger=ledger,
        reader_id="srv",
    )
    sd = model.export_cpu_state_dict()
    pkg = _make_package(
        task_id="t1",
        round_id=2,
        client_id="c0",
        update_id="u1",
        nonce="n1",
        model=model,
        state_dict=sd,
        num_samples=10,
    )
    meta = build_contract_v2_metadata(pkg)
    ledger.write_hash("gw", meta)
    with pytest.raises(ValueError, match="THREE_LAYER_GATE_REQUIRES_PROBE_DATA"):
        gate.verify_submission(update=pkg, payload_bytes=serialize_weights(sd), metadata=meta)


def test_determinism_identical_runs_produce_identical_hashes_and_metrics() -> None:
    model, honest, _, _, x_eval, y_eval = _make_synthetic_bundle()
    before_snap, before_logits = evaluate_model_snapshot(model, x_eval, y_eval)
    r1, _ = run_fl_integrity_scenario(
        model_label="tiny_test",
        base_model=model,
        honest_updates=honest,
        x_eval=x_eval,
        y_eval=y_eval,
        before_snapshot=before_snap,
        before_logits=before_logits,
        scenario_id="transit_bit_flip_exp_verified",
        scenario_group="transit_tampering",
        defense_mode="layer1_hash_ledger",
    )
    r2, _ = run_fl_integrity_scenario(
        model_label="tiny_test",
        base_model=model,
        honest_updates=honest,
        x_eval=x_eval,
        y_eval=y_eval,
        before_snapshot=before_snap,
        before_logits=before_logits,
        scenario_id="transit_bit_flip_exp_verified",
        scenario_group="transit_tampering",
        defense_mode="layer1_hash_ledger",
    )
    assert r1.after.global_model_hash == r2.after.global_model_hash
    assert r1.after.macro_f1 == r2.after.macro_f1
    assert r1.reject_codes == ("WEIGHTS_HASH_MISMATCH",)


def test_run_w09_a2_audit_on_real_checkpoints_with_synthetic_export(tmp_path: Path) -> None:
    w05_pt = _PKG_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    w06_pt = _PKG_ROOT / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    if not w05_pt.is_file() or not w06_pt.is_file():
        pytest.skip("Frozen W05/W06 checkpoints not present in standalone worktree.")

    rng = np.random.default_rng(7)
    for split_name, n_rows in (("train", 45), ("val", 20), ("test", 20)):
        sdir = tmp_path / "export" / split_name
        sdir.mkdir(parents=True, exist_ok=True)
        np.save(sdir / "X.npy", rng.normal(0.0, 1.0, size=(n_rows, 18)).astype(np.float32))
        np.save(sdir / "y.npy", (np.arange(n_rows, dtype=np.int64) % 5))
        with (sdir / "metadata.csv").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("timestamp,source_file,source_line\n")
            for i in range(n_rows):
                fh.write(f"{1000.0 + i * 0.01:.6f},{split_name}.csv,{i}\n")

    out_root = tmp_path / "out"
    summary = run_w09_a2_audit(
        tmp_path / "export",
        out_root,
        checkpoint_root=_PKG_ROOT,
        samples_per_client=10,
        probe_slice_size=15,
        seed=42,
    )
    assert summary["task"] == "SGOD-P3-W09-A2"
    assert len(summary["runs"]) == 28
    assert (out_root / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv").is_file()
    assert (out_root / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl").is_file()


def test_real_w09_a2_exported_artifacts_and_sha256sums() -> None:
    res_dir = _PKG_ROOT / "results" / "w09_a2"
    csv_path = res_dir / "w09_a2_fl_integrity_matrix.csv"
    json_path = res_dir / "w09_a2_fl_integrity_summary.json"
    jsonl_path = res_dir / "w09_a2_verify_audit_log.jsonl"
    sums_path = res_dir / "SHA256SUMS.txt"
    if not csv_path.is_file() or not json_path.is_file():
        pytest.skip("Real W09-A2 audit artifacts not generated yet.")

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["task"] == "SGOD-P3-W09-A2"
    assert summary["requirement"] == "REQ-09"
    assert len(summary["runs"]) == 28
    kpi = summary["kpi_summary"]
    assert kpi["intact_benign_false_rejections"] == 0
    assert kpi["transit_tampering_l1_blocked"] == "8/8"
    assert kpi["replay_and_metadata_l1_blocked"] == "12/12"
    assert kpi["valid_hash_poisoning_l1_bypassed"] == "4/4"
    assert kpi["valid_hash_poisoning_l123_quarantined"] == "4/4"

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 28

    log_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(log_lines) == 92

    if sums_path.is_file():
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 11
        for ln in lines:
            expected_digest, rel_path = ln.split("  ", 1)
            target = _PKG_ROOT / rel_path
            assert target.is_file(), f"Missing manifest file: {rel_path}"
            assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_digest


# ---------------------------------------------------------------------------
# Hardening regression tests (P1-01..P1-04 and P2-01..P2-04)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "override"),
    [
        ("num_samples", 41),
        ("client_id", "client_1"),
        ("update_id", "u-forged"),
        ("nonce", "n-forged"),
        ("submitted_at_utc", "2026-12-28T03:59:59Z"),
        ("task_id", "SGOD-OTHER-TASK"),
    ],
)
def test_p1_01_gate_binds_package_fields_strictly_to_verified_metadata(
    field: str,
    override: Any,
) -> None:
    model = _TinyContractModel()
    sd = model.export_cpu_state_dict()
    task_id = "SGOD-P1-01-BIND"
    ledger = MarkedContractV2Ledger(
        authorized_writers=["gw"],
        authorized_participants={task_id: ["client_0", "client_1"]},
        authorized_readers=["srv"],
    )
    gate = FLIntegrityGate(
        task_id=task_id,
        round_id=2,
        reference_model=model,
        defense_mode="layer1_hash_ledger",
        ledger=ledger,
        reader_id="srv",
    )
    pkg_clean = _make_package(
        task_id=task_id,
        round_id=2,
        client_id="client_0",
        update_id="u-001",
        nonce="n-001",
        model=model,
        state_dict=sd,
        num_samples=40,
    )
    meta_clean = build_contract_v2_metadata(pkg_clean)
    ledger.write_hash("gw", meta_clean)

    kwargs: dict[str, Any] = {
        "task_id": pkg_clean.task_id,
        "round_id": pkg_clean.round_id,
        "client_id": pkg_clean.client_id,
        "update_id": pkg_clean.update_id,
        "nonce": pkg_clean.nonce,
        "model": model,
        "state_dict": sd,
        "num_samples": pkg_clean.num_samples,
        "submitted_at_utc": pkg_clean.submitted_at_utc,
    }
    kwargs[field] = override
    pkg_mismatch = _make_package(**kwargs)

    outcome, verified = gate.verify_submission(
        update=pkg_mismatch,
        payload_bytes=serialize_weights(sd),
        metadata=meta_clean,
    )
    assert not outcome.accepted
    assert verified is None
    assert outcome.status_code == "METADATA_MISMATCH"


def test_p1_02_gate_rejects_tampered_declared_metadata_hash() -> None:
    model = _TinyContractModel()
    sd = model.export_cpu_state_dict()
    task_id = "SGOD-P1-02-HASH"
    ledger = MarkedContractV2Ledger(
        authorized_writers=["gw"],
        authorized_participants={task_id: ["client_0"]},
        authorized_readers=["srv"],
    )
    gate = FLIntegrityGate(
        task_id=task_id,
        round_id=2,
        reference_model=model,
        defense_mode="layer1_hash_ledger",
        ledger=ledger,
        reader_id="srv",
    )
    pkg = _make_package(
        task_id=task_id,
        round_id=2,
        client_id="client_0",
        update_id="u-001",
        nonce="n-001",
        model=model,
        state_dict=sd,
        num_samples=40,
    )
    meta = build_contract_v2_metadata(pkg)
    ledger.write_hash("gw", meta)

    meta_bad_declared = dict(meta)
    meta_bad_declared["metadata_hash"] = "0" * 64
    outcome, verified = gate.verify_submission(
        update=pkg,
        payload_bytes=serialize_weights(sd),
        metadata=meta_bad_declared,
    )
    assert not outcome.accepted
    assert verified is None
    assert outcome.status_code == "METADATA_MISMATCH"
    assert outcome.reason == "DECLARED_METADATA_HASH_MISMATCH"


@pytest.mark.parametrize(
    ("pass_x", "pass_y", "pass_logits"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ],
)
def test_p1_03_three_layer_scenario_never_falls_back_to_eval_split(
    pass_x: bool,
    pass_y: bool,
    pass_logits: bool,
) -> None:
    model, honest, _, _, x_eval, y_eval = _make_synthetic_bundle()
    before_snap, before_logits = evaluate_model_snapshot(model, x_eval, y_eval)
    with pytest.raises(ValueError, match="THREE_LAYER_GATE_REQUIRES_PROBE_DATA"):
        run_fl_integrity_scenario(
            model_label="tiny_test",
            base_model=model,
            honest_updates=honest,
            x_eval=x_eval,
            y_eval=y_eval,
            before_snapshot=before_snap,
            before_logits=before_logits,
            scenario_id="intact_all_honest_l123",
            scenario_group="intact_baseline",
            defense_mode="three_layer_gate",
            probe_x=x_eval if pass_x else None,
            probe_y=y_eval if pass_y else None,
            probe_ref_logits=before_logits if pass_logits else None,
        )


def test_p1_04_marked_ledger_rejects_bad_allowlists_and_unsupported_metadata_fields() -> None:
    with pytest.raises(TypeError, match="WRITER_ALLOWLIST_MUST_BE_A_COLLECTION"):
        MarkedContractV2Ledger(authorized_writers="gw", authorized_participants={"t": ["c0"]}, authorized_readers=["srv"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="READER_ALLOWLIST_MUST_BE_A_COLLECTION"):
        MarkedContractV2Ledger(authorized_writers=["gw"], authorized_participants={"t": ["c0"]}, authorized_readers="srv")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PARTICIPANT_ALLOWLIST_MUST_BE_A_COLLECTION"):
        MarkedContractV2Ledger(authorized_writers=["gw"], authorized_participants={"t": "c0"}, authorized_readers=["srv"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="INVALID_WRITER_ALLOWLIST"):
        MarkedContractV2Ledger(authorized_writers=[" "], authorized_participants={"t": ["c0"]}, authorized_readers=["srv"])
    with pytest.raises(ValueError, match="INVALID_TASK_ALLOWLIST"):
        MarkedContractV2Ledger(authorized_writers=["gw"], authorized_participants={"": ["c0"]}, authorized_readers=["srv"])
    with pytest.raises(ValueError, match="INVALID_PARTICIPANT_ALLOWLIST"):
        MarkedContractV2Ledger(authorized_writers=["gw"], authorized_participants={"t": []}, authorized_readers=["srv"])

    model = _TinyContractModel()
    sd = model.export_cpu_state_dict()
    ledger = MarkedContractV2Ledger(
        authorized_writers=["gw"],
        authorized_participants={"t": ["c0"]},
        authorized_readers=["srv"],
    )
    pkg = _make_package(
        task_id="t",
        round_id=2,
        client_id="c0",
        update_id="u1",
        nonce="n1",
        model=model,
        state_dict=sd,
        num_samples=10,
    )
    meta_extra = dict(build_contract_v2_metadata(pkg))
    meta_extra["unexpected_field"] = "bad"
    with pytest.raises(ValueError, match="UNSUPPORTED_METADATA_FIELDS"):
        ledger.write_hash("gw", meta_extra)


def test_p2_01_and_p2_02_evaluate_snapshot_temperature_overflow_empty_and_missing_classes() -> None:
    model, _, _, _, x_eval, y_eval = _make_synthetic_bundle()
    with pytest.raises(TypeError, match="INVALID_TEMPERATURE"):
        evaluate_model_snapshot(model, x_eval, y_eval, temperature=True)
    with pytest.raises(ValueError, match="TEMPERATURE_SCALING_OVERFLOW"):
        evaluate_model_snapshot(model, x_eval, y_eval, temperature=1e-310)
    with pytest.raises(ValueError, match="EMPTY_OR_MISMATCHED_EVAL_SPLIT"):
        evaluate_model_snapshot(model, x_eval[:0], y_eval[:0])

    # Missing normal (0) and rpm (4) classes must return None rather than misleading 0.0
    mask = np.isin(y_eval, [1, 2])
    snap_sub, _ = evaluate_model_snapshot(model, x_eval[mask], y_eval[mask])
    assert snap_sub.benign_fpr is None
    assert snap_sub.per_class_fnr["normal"] is None
    assert snap_sub.per_class_fnr["rpm"] is None
    assert snap_sub.per_class_fnr["dos"] is not None


def test_p2_03_and_p2_04_honest_update_guards_and_failed_round_reports_zero_aggregated() -> None:
    model, honest, x_train, y_train, x_eval, y_eval = _make_synthetic_bundle()
    with pytest.raises(ValueError, match="INVALID_SAMPLES_PER_CLIENT"):
        build_honest_client_updates(model, x_train, y_train, samples_per_client=0)
    with pytest.raises(ValueError, match="INVALID_SAMPLES_PER_CLIENT"):
        build_honest_client_updates(model, x_train, y_train, samples_per_client=-1)
    with pytest.raises(TypeError, match="INVALID_SAMPLES_PER_CLIENT"):
        build_honest_client_updates(model, x_train, y_train, samples_per_client=True)
    with pytest.raises(ValueError, match="INVALID_LR"):
        build_honest_client_updates(model, x_train, y_train, lr=0.0)
    with pytest.raises(TypeError, match="INVALID_SEED"):
        build_honest_client_updates(model, x_train, y_train, seed=True)

    # P2-04: when accepted_clients < min_fit_clients, round_failed preserves hash AND aggregates 0 samples
    before_snap, before_logits = evaluate_model_snapshot(model, x_eval, y_eval)
    res_fail, _ = run_fl_integrity_scenario(
        model_label="tiny_test",
        base_model=model,
        honest_updates=honest,
        x_eval=x_eval,
        y_eval=y_eval,
        before_snapshot=before_snap,
        before_logits=before_logits,
        scenario_id="intact_all_honest_l1",
        scenario_group="intact_baseline",
        defense_mode="layer1_hash_ledger",
        min_fit_clients=5,
    )
    assert res_fail.round_status == "round_failed"
    assert res_fail.total_samples_aggregated == 0
    assert not res_fail.global_hash_changed
    assert res_fail.after.global_model_hash == before_snap.global_model_hash
