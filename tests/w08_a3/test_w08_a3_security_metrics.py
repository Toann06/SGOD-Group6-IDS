"""Automated unit tests for SGOD-P3-W08-A3 security metrics and Security Test Matrix."""

from __future__ import annotations

import pytest

from src.w08_a3.security_metrics import (
    DEFAULT_THRESHOLD_POLICY,
    REQUIRED_MATRIX_COLUMNS,
    SECURITY_METRIC_DEFINITIONS,
    audit_matrix_contract_coverage,
    build_default_security_test_matrix,
    compute_false_rejection_rate,
    compute_hash_mismatch_detection_rate,
    compute_model_degradation,
    compute_multi_seed_poison_degradation,
    compute_overhead_summary,
    compute_replay_rejection_rate,
    summarize_round_security_telemetry,
    validate_security_test_matrix,
)


def test_hmdr_frr_rrr_nominal_and_zero_denominators() -> None:
    hmdr = compute_hash_mismatch_detection_rate(total_tampered_updates=10, detected_hash_mismatches=9)
    assert hmdr["value"] == pytest.approx(0.9)
    assert hmdr["missed_tamper_updates"] == 1
    assert hmdr["threshold_status"] == DEFAULT_THRESHOLD_POLICY

    hmdr_zero = compute_hash_mismatch_detection_rate(0, 0)
    assert hmdr_zero["value"] is None
    assert hmdr_zero["status"] == "NOT_APPLICABLE_NO_TAMPER_CASES"

    frr = compute_false_rejection_rate(total_benign_valid_updates=20, falsely_rejected_valid_updates=1)
    assert frr["value"] == pytest.approx(0.05)
    assert frr["accepted_valid_updates"] == 19

    frr_zero = compute_false_rejection_rate(0, 0)
    assert frr_zero["value"] is None
    assert frr_zero["status"] == "NOT_APPLICABLE_NO_VALID_UPDATES"

    rrr = compute_replay_rejection_rate(total_replay_attempts=8, rejected_replay_attempts=8)
    assert rrr["value"] == pytest.approx(1.0)
    assert rrr["accepted_replay_breaches"] == 0

    rrr_zero = compute_replay_rejection_rate(0, 0)
    assert rrr_zero["value"] is None
    assert rrr_zero["status"] == "NOT_APPLICABLE_NO_REPLAY_CASES"


def test_rate_metrics_reject_invalid_counts() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        compute_hash_mismatch_detection_rate(3, 4)
    with pytest.raises(TypeError, match="strict int"):
        compute_false_rejection_rate(True, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        compute_replay_rejection_rate(-1, 0)


def test_model_degradation_clean_vs_poisoned_and_comparability() -> None:
    clean = {
        "model_profile": "b2_baseline_a_23",
        "task_mode": "multiclass",
        "dataset_split": "test",
        "sample_ids_sha256": "abc123",
        "sample_count": 15002,
        "f1_macro": 0.9450,
        "fnr_dos": 0.0,
        "fnr_fuzzy": 0.01,
        "fnr_gear": 0.0,
        "fnr_rpm": 0.0,
    }
    poisoned = {
        "model_profile": "b2_baseline_a_23",
        "task_mode": "multiclass",
        "dataset_split": "test",
        "sample_ids_sha256": "abc123",
        "sample_count": 15002,
        "f1_macro": 0.8150,
        "fnr_dos": 0.12,
        "fnr_fuzzy": 0.25,
        "fnr_gear": 0.02,
        "fnr_rpm": 0.0,
    }
    deg = compute_model_degradation(clean, poisoned)
    assert deg["status"] == "COMPUTED"
    assert deg["delta_macro_f1_degradation"] == pytest.approx(0.13)
    assert deg["signed_macro_f1_shift"] == pytest.approx(-0.13)
    assert deg["delta_fnr"]["fuzzy"]["delta_fnr_poison_minus_clean"] == pytest.approx(0.24)

    pending = compute_model_degradation(clean, None)
    assert pending["status"] == "PENDING_POISONING_RUNS"
    assert pending["delta_macro_f1_degradation"] is None

    mismatch = dict(poisoned, model_profile="b2_baseline_b_22")
    with pytest.raises(ValueError, match="COMPARABILITY_MISMATCH"):
        compute_model_degradation(clean, mismatch, require_comparable=True)


def test_overhead_summary_three_layers_and_ddof1() -> None:
    cfg_a = [
        {"ids_inference_ms": 10.0, "fl_communication_ms": 40.0, "blockchain_verify_ms": 0.0, "bytes_tx": 1000, "bytes_rx": 1000},
        {"ids_inference_ms": 12.0, "fl_communication_ms": 42.0, "blockchain_verify_ms": 0.0, "bytes_tx": 1000, "bytes_rx": 1000},
    ]
    cfg_b = [
        {"ids_inference_ms": 10.0, "fl_communication_ms": 40.0, "blockchain_verify_ms": 15.0, "bytes_tx": 1200, "bytes_rx": 1100},
        {"ids_inference_ms": 12.0, "fl_communication_ms": 42.0, "blockchain_verify_ms": 21.0, "bytes_tx": 1240, "bytes_rx": 1120},
    ]
    res = compute_overhead_summary(cfg_b, cfg_a_rounds=cfg_a, ddof=1)
    assert res["status"] == "COMPUTED"
    assert res["layers_ms"]["blockchain_verify_ms"]["mean"] == pytest.approx(18.0)
    assert res["layers_ms"]["blockchain_verify_ms"]["std"] == pytest.approx(4.242640687)
    assert res["delta_vs_cfg_a"]["delta_round_latency_ms"] == pytest.approx(18.0)

    pending = compute_overhead_summary([], cfg_a_rounds=cfg_a)
    assert pending["status"] == "PENDING_CFG_B_TELEMETRY"


def test_summarize_round_security_telemetry() -> None:
    events = [
        {"event_type": "benign_valid", "accepted": True, "error_code": ""},
        {"event_type": "benign_valid", "accepted": False, "error_code": "STATE_DICT_KEYS_MISMATCH"},
        {"event_type": "tampered_hash", "accepted": False, "error_code": "WEIGHTS_HASH_MISMATCH"},
        {"event_type": "replay", "accepted": False, "error_code": "ERR_DUPLICATE_CLIENT_UPDATE"},
        {"event_type": "replay", "accepted": True, "error_code": ""},
    ]
    summary = summarize_round_security_telemetry(events)
    assert summary["frr"]["value"] == pytest.approx(0.5)
    assert summary["hmdr"]["value"] == pytest.approx(1.0)
    assert summary["rrr"]["value"] == pytest.approx(0.5)


def test_security_test_matrix_and_metric_definitions_schema() -> None:
    assert len(SECURITY_METRIC_DEFINITIONS) == 6
    rows = build_default_security_test_matrix()
    validation = validate_security_test_matrix(rows)
    assert validation["valid"] is True
    assert validation["total_cases"] == 16
    assert all(col in rows[0] for col in REQUIRED_MATRIX_COLUMNS)
    coverage = audit_matrix_contract_coverage(rows)
    assert coverage["covered"] is True
    assert coverage["missing_metric_tokens"] == []
    assert coverage["missing_gate_tokens"] == []


def test_multi_seed_poison_degradation_and_overall_attack_fnr() -> None:
    clean_runs = [
        {
            "seed": s,
            "model_profile": "b2_baseline_a_23",
            "task_mode": "multiclass",
            "dataset_split": "test",
            "sample_ids_sha256": "abc123",
            "sample_count": 100,
            "f1_macro": 0.95 - 0.005 * i,
            "fnr_dos": 0.0,
            "fnr_fuzzy": 0.02,
            "confusion_matrix": [[70, 0, 0], [0, 15, 0], [1, 0, 14]],
        }
        for i, s in enumerate((42, 43, 44))
    ]
    poisoned_runs = [
        {
            "seed": s,
            "model_profile": "b2_baseline_a_23",
            "task_mode": "multiclass",
            "dataset_split": "test",
            "sample_ids_sha256": "abc123",
            "sample_count": 100,
            "f1_macro": 0.80 - 0.01 * i,
            "fnr_dos": 0.10 + 0.02 * i,
            "fnr_fuzzy": 0.20,
            "confusion_matrix": [[70, 0, 0], [3 + i, 12 - i, 0], [4, 0, 11]],
        }
        for i, s in enumerate((42, 43, 44))
    ]
    res = compute_multi_seed_poison_degradation(clean_runs, poisoned_runs, ddof=1)
    assert res["status"] == "COMPLETE (3/3 seeds)"
    assert res["ddof"] == 1
    assert res["summary"]["delta_macro_f1_degradation"]["mean"] == pytest.approx(0.155)
    assert res["summary"]["delta_macro_f1_degradation"]["std"] == pytest.approx(0.005)
    assert res["summary"]["delta_fnr"]["overall_attack"]["mean"] == pytest.approx(0.2333333333)
    assert compute_multi_seed_poison_degradation(clean_runs, [], ddof=1)["status"] == "PENDING_POISONING_RUNS"
