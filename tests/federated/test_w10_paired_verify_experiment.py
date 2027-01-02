"""Tests for SGOD-P3-W10-B2: paired FL verification evaluation (REQ-09, REQ-10)."""

from __future__ import annotations

from pathlib import Path

from src.federated.w10_paired_verify_experiment import (
    EXPERIMENT_METADATA,
    run_w10_b2_paired_suite,
)


def test_w10_b2_paired_verify_suite_invariants() -> None:
    repo = Path(__file__).resolve().parents[2]
    report = run_w10_b2_paired_suite(repo, seed=42, rounds=3)

    assert report["task_id"] == "SGOD-P3-W10-B2"
    assert report["execution_scope"] == EXPERIMENT_METADATA["execution_scope"]
    assert report["global_test_locked"] is True

    cmp = report["comparison"]
    # 1. Clean paired runs (A vs B) must yield identical model weights & metrics
    assert cmp["clean_accuracy_delta_B_minus_A"] == 0.0
    assert cmp["clean_macro_f1_delta_B_minus_A"] == 0.0
    assert cmp["clean_global_hash_identical_A_vs_B"] is True

    # 2. Verification overhead (REQ-10 / SEC-TM-15) must be positive and 3-layer separated
    assert cmp["verify_overhead_ms_per_round_B"] > 0.0
    assert cmp["ledger_metadata_bytes_overhead_total_B"] > 0
    assert cmp["bytes_tx_overhead_B_minus_A"] == cmp["ledger_metadata_bytes_overhead_total_B"]
    assert cmp["bytes_rx_overhead_B_minus_A"] == cmp["ledger_metadata_bytes_overhead_total_B"]
    a_run = report["runs"]["A_no_verify_clean"]
    b_run = report["runs"]["B_verify_on_clean"]
    assert b_run["total_fl_communication_ms"] > 0.0
    assert b_run["total_ids_inference_ms"] > 0.0
    assert a_run["total_model_payload_bytes"] == b_run["total_model_payload_bytes"] > 100_000
    assert a_run["total_ledger_metadata_bytes"] == 0
    assert b_run["total_bytes_tx"] == b_run["total_model_payload_bytes"] + b_run["total_envelope_header_bytes"] + b_run["total_ledger_metadata_bytes"]
    assert b_run["total_bytes_rx"] == b_run["total_bytes_tx"]
    assert all(0.0 < r["verify_share_ratio"] < 1.0 for r in b_run["round_logs"])

    # 3. Transit tamper must be rejected (C)
    assert cmp["transit_tamper_rejected_updates_C"] == 3
    assert report["runs"]["C_verify_on_transit_tamper"]["total_accepted_updates"] == 12

    # 4. Validly-hashed poisoning is accepted by hash verification alone (D) & degrades F1 (REQ-09)
    assert cmp["poison_valid_hash_accepted_updates_D"] == 15
    assert cmp["poison_macro_f1_drop_D_minus_B"] < 0.0

    # 5. Reproducibility: repeated run with identical seed yields identical hashes & metrics
    report_repeat = run_w10_b2_paired_suite(repo, seed=42, rounds=3)
    for key in report["runs"]:
        assert report["runs"][key]["final_global_model_hash"] == report_repeat["runs"][key]["final_global_model_hash"]
        assert report["runs"][key]["final_macro_f1"] == report_repeat["runs"][key]["final_macro_f1"]
        assert report["runs"][key]["total_accepted_updates"] == report_repeat["runs"][key]["total_accepted_updates"]
