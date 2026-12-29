"""Comprehensive unit, boundary, schema, comparability, and pipeline tests for SGOD-P3-W09-A3.

All synthetic inputs constructed inside this test file are strictly labeled FIXTURE_ONLY
and isolated to pytest `tmp_path` so they never contaminate official `results/w09_a3/` artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.w09_a3.run_w09_a3_before_after import (
    DELIVERY_PATHS,
    FIGURE_PATHS,
    GENERATED_PATHS,
)
from scripts.w09_a3.run_w09_a3_before_after import main as cli_main
from src.w09_a3.before_after_metrics import (
    REQUIRED_MATRIX_COLUMNS,
    ComparabilityError,
    MissingUpstreamDependencyError,
    NonFiniteMetricError,
    SchemaValidationError,
    assert_comparable_runs,
    compute_audit_log_security_kpis,
    compute_counterfactual_defense_pairs,
    evaluate_w09_a3_from_artifacts,
    load_and_validate_matrix_csv,
    safe_relative_change_pct,
)
from src.w09_a3.reporting import (
    render_before_after_analysis_markdown,
    run_w09_a3_pipeline,
)
from src.w09_a3.visualization import (
    plot_before_after_macro_f1_by_scenario,
    plot_counterfactual_defense_rescue,
    plot_security_rates_and_per_class_fnr,
)

_PKG_ROOT = Path(__file__).resolve().parents[2]


def _make_fixture_w09_a2_bundle(root: Path) -> Path:
    """Create a complete deterministic FIXTURE_ONLY W09-A2 bundle in `tmp_path`."""
    res = root / "results" / "w09_a2"
    res.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("intact_all_honest_l1", "intact_baseline", "layer1_hash_ledger", 3, 3, 0, 0, 0.99, 0.995, 0.96, 0.97, 0.01, 0.008, 0.0, 0.0, ""),
        ("intact_all_honest_l123", "intact_baseline", "three_layer_gate", 3, 3, 0, 0, 0.99, 0.995, 0.96, 0.97, 0.01, 0.008, 0.0, 0.0, ""),
        ("transit_bit_flip_lsb_no_verify", "transit_tampering", "no_verify", 3, 3, 0, 0, 0.99, 0.995, 0.96, 0.97, 0.01, 0.008, 0.0, 0.0, ""),
        ("transit_bit_flip_lsb_verified", "transit_tampering", "layer1_hash_ledger", 3, 2, 1, 0, 0.99, 0.994, 0.96, 0.969, 0.01, 0.0085, 0.0, 0.0, "WEIGHTS_HASH_MISMATCH"),
        ("transit_bit_flip_exp_no_verify", "transit_tampering", "no_verify", 3, 3, 0, 0, 0.99, 0.85, 0.96, 0.72, 0.01, 0.14, 0.05, 0.60, ""),
        ("transit_bit_flip_exp_verified", "transit_tampering", "layer1_hash_ledger", 3, 2, 1, 0, 0.99, 0.994, 0.96, 0.969, 0.01, 0.0085, 0.0, 0.0, "WEIGHTS_HASH_MISMATCH"),
        ("replay_duplicate_and_nonce_verified", "replay_and_metadata", "layer1_hash_ledger", 5, 2, 3, 0, 0.99, 0.994, 0.96, 0.969, 0.01, 0.0085, 0.0, 0.0, "NONCE_REUSE|NOT_FOUND|ROUND_ID_MISMATCH"),
        ("poison_sign_flip_valid_hash_l1_only", "valid_hash_poisoning", "layer1_hash_ledger", 3, 3, 0, 0, 0.99, 0.01, 0.96, 0.005, 0.01, 0.99, 1.0, 1.0, ""),
        ("poison_sign_flip_valid_hash_l123", "valid_hash_poisoning", "three_layer_gate", 3, 2, 1, 1, 0.99, 0.994, 0.96, 0.969, 0.01, 0.0085, 0.0, 0.0, "QUARANTINE_SUSPECTED_POISONING"),
        ("poison_head_valid_hash_l1_only", "valid_hash_poisoning", "layer1_hash_ledger", 3, 3, 0, 0, 0.99, 0.02, 0.96, 0.01, 0.01, 0.98, 1.0, 1.0, ""),
        ("poison_head_valid_hash_l123", "valid_hash_poisoning", "three_layer_gate", 3, 2, 1, 1, 0.99, 0.994, 0.96, 0.969, 0.01, 0.0085, 0.0, 0.0, "QUARANTINE_SUSPECTED_POISONING"),
    ]
    models = [("cnn1d_23f", "cnn1d_seq", "2.0.0", "basehash_cnn_fixture")]

    csv_path = res / "w09_a2_fl_integrity_matrix.csv"
    runs_json: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(REQUIRED_MATRIX_COLUMNS)
        for mlabel, mid, mver, bhash in models:
            for sc_id, sc_grp, mode, tot, acc, rej, quar, b_acc, a_acc, b_f1, a_f1, b_fpr, a_fpr, d_dos, d_fuz, rcodes in scenarios:
                w.writerow([
                    mlabel, mid, mver, sc_id, sc_grp, mode, "marked_local_mock_v2", "completed",
                    tot, acc, rej, quar, acc * 100, "True",
                    f"{b_acc:.6f}", f"{a_acc:.6f}", f"{a_acc - b_acc:.6f}",
                    f"{b_f1:.6f}", f"{a_f1:.6f}", f"{a_f1 - b_f1:.6f}",
                    f"{b_fpr:.6f}", f"{a_fpr:.6f}", f"{a_fpr - b_fpr:.6f}",
                    f"{d_dos:.6f}", f"{d_fuz:.6f}", "0.000000", "0.000000",
                    rcodes,
                ])
                runs_json.append(
                    {
                        "model_label": mlabel,
                        "model_id": mid,
                        "model_version": mver,
                        "scenario_id": sc_id,
                        "scenario_group": sc_grp,
                        "defense_mode": mode,
                        "ledger_backend": "marked_local_mock_v2",
                        "round_id": 2,
                        "round_status": "completed",
                        "total_submissions": tot,
                        "accepted_clients": acc,
                        "rejected_submissions": rej,
                        "quarantined_submissions": quar,
                        "total_samples_aggregated": acc * 100,
                        "global_hash_changed": True,
                        "reject_codes": [c for c in rcodes.split("|") if c],
                        "delta_accuracy": a_acc - b_acc,
                        "delta_macro_f1": a_f1 - b_f1,
                        "delta_benign_fpr": a_fpr - b_fpr,
                        "before": {
                            "accuracy": b_acc,
                            "macro_f1": b_f1,
                            "benign_fpr": b_fpr,
                            "per_class_fnr": {"normal": b_fpr, "dos": 0.0, "fuzzy": 0.0, "gear": 0.0, "rpm": 0.0},
                            "global_model_hash": bhash,
                        },
                        "after": {
                            "accuracy": a_acc,
                            "macro_f1": a_f1,
                            "benign_fpr": a_fpr,
                            "per_class_fnr": {"normal": a_fpr, "dos": d_dos, "fuzzy": d_fuz, "gear": 0.0, "rpm": 0.0},
                            "global_model_hash": "afterhash_fixture",
                        },
                        "delta_per_class_fnr": {
                            "normal": a_fpr - b_fpr,
                            "dos": d_dos,
                            "fuzzy": d_fuz,
                            "gear": 0.0,
                            "rpm": 0.0,
                        },
                    }
                )
                # Populate matching verification events (2 honest clients whenever an adversarial client is appended)
                honest_cnt = acc if sc_grp == "intact_baseline" else 2
                for i in range(honest_cnt):
                    events.append(
                        {
                            "model_label": mlabel,
                            "scenario_id": sc_id,
                            "defense_mode": mode,
                            "ledger_backend": "marked_local_mock_v2",
                            "round_id": 2,
                            "client_id": f"c{i}",
                            "update_id": f"{sc_id}-h{i}",
                            "submission_role": "honest_client",
                            "accepted": True,
                            "status_code": "VALID" if mode != "no_verify" else "ACCEPTED_NO_VERIFY",
                            "rejection_layer": "none",
                        }
                    )
                if "transit_bit_flip_exp" in sc_id:
                    events.append(
                        {
                            "model_label": mlabel,
                            "scenario_id": sc_id,
                            "defense_mode": mode,
                            "ledger_backend": "marked_local_mock_v2",
                            "round_id": 2,
                            "client_id": "c2",
                            "update_id": f"{sc_id}-t",
                            "submission_role": "tampered_transit_exp",
                            "accepted": mode == "no_verify",
                            "status_code": "ACCEPTED_NO_VERIFY" if mode == "no_verify" else "WEIGHTS_HASH_MISMATCH",
                            "rejection_layer": "none" if mode == "no_verify" else "layer1_ledger",
                        }
                    )
                elif "transit_bit_flip_lsb" in sc_id:
                    events.append(
                        {
                            "model_label": mlabel,
                            "scenario_id": sc_id,
                            "defense_mode": mode,
                            "ledger_backend": "marked_local_mock_v2",
                            "round_id": 2,
                            "client_id": "c2",
                            "update_id": f"{sc_id}-t",
                            "submission_role": "tampered_transit_lsb",
                            "accepted": mode == "no_verify",
                            "status_code": "ACCEPTED_NO_VERIFY" if mode == "no_verify" else "WEIGHTS_HASH_MISMATCH",
                            "rejection_layer": "none" if mode == "no_verify" else "layer1_ledger",
                        }
                    )
                elif sc_id == "replay_duplicate_and_nonce_verified":
                    replay_specs = (
                        ("replay_same_round_exact", "NONCE_REUSE", "layer1_replay"),
                        ("replay_stale_round_id", "ROUND_ID_MISMATCH", "layer1_metadata"),
                        ("replay_second_update_same_client", "NOT_FOUND", "layer1_ledger"),
                    )
                    for idx_r, (role, scode, rlayer) in enumerate(replay_specs):
                        events.append(
                            {
                                "model_label": mlabel,
                                "scenario_id": sc_id,
                                "defense_mode": mode,
                                "ledger_backend": "marked_local_mock_v2",
                                "round_id": 2,
                                "client_id": "c2",
                                "update_id": f"{sc_id}-r{idx_r}",
                                "submission_role": role,
                                "accepted": False,
                                "status_code": scode,
                                "rejection_layer": rlayer,
                            }
                        )
                elif sc_grp == "valid_hash_poisoning":
                    prole = "poisoned_sign_flip_valid_hash" if "sign_flip" in sc_id else "poisoned_head_valid_hash"
                    events.append(
                        {
                            "model_label": mlabel,
                            "scenario_id": sc_id,
                            "defense_mode": mode,
                            "ledger_backend": "marked_local_mock_v2",
                            "round_id": 2,
                            "client_id": "c2",
                            "update_id": f"{sc_id}-p",
                            "submission_role": prole,
                            "accepted": mode == "layer1_hash_ledger",
                            "status_code": "VALID" if mode == "layer1_hash_ledger" else "QUARANTINE_SUSPECTED_POISONING",
                            "rejection_layer": "none" if mode == "layer1_hash_ledger" else "layer2_3_probe",
                        }
                    )

    summary = {
        "task": "FIXTURE_ONLY_W09_A2",
        "requirement": "REQ-09",
        "dataset_scope": "FIXTURE_ONLY_SYNTHETIC_SPLIT",
        "ledger_backend": "marked_local_mock_v2",
        "seed": 42,
        "runs": runs_json,
        "kpi_summary": {"total_runs": len(runs_json)},
    }
    (res / "w09_a2_fl_integrity_summary.json").write_text(json.dumps(summary), encoding="utf-8", newline="\n")
    (res / "w09_a2_verify_audit_log.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8", newline="\n"
    )
    return root


def test_valid_fixture_pipeline_and_reproducibility(tmp_path: Path) -> None:
    """Verify full pipeline execution, outputs, zero personal paths, and byte-identical determinism on CSV."""
    src_root = _make_fixture_w09_a2_bundle(tmp_path / "upstream")
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    res1 = run_w09_a3_pipeline(src_root, out1)
    res2 = run_w09_a3_pipeline(src_root, out2)

    assert res1["headline_findings"] == res2["headline_findings"]
    assert res1["headline_findings"]["total_runs_evaluated"] == 11
    assert res1["overhead_cfg_b_vs_cfg_a"]["status"] == "PENDING_CFG_B_ONLINE_TELEMETRY"
    assert res1["security_kpis"]["all_models"]["hmdr_after_l1_verified"]["value"] == pytest.approx(1.0)
    assert res1["security_kpis"]["all_models"]["frr_benign_honest"]["value"] == pytest.approx(0.0)
    assert res1["security_kpis"]["all_models"]["poisoning_l1_only"]["detection_rate"] == pytest.approx(0.0)
    assert res1["security_kpis"]["all_models"]["poisoning_three_layer_gate"]["quarantine_rate"] == pytest.approx(1.0)

    # Reproducibility: CSVs must be byte-identical
    for name in ("w09_a3_within_round_before_after.csv", "w09_a3_defense_counterfactual_pairs.csv"):
        b1 = (out1 / "results" / "w09_a3" / name).read_bytes()
        b2 = (out2 / "results" / "w09_a3" / name).read_bytes()
        assert b1 == b2
        assert b"\r\n" not in b1

    # Check figures exist and no private Windows path leaked
    for fig in res1["generated_outputs"]["figures"]:
        assert (out1 / fig).is_file()
    md_text = (out1 / "reports" / "a3" / "week09" / "W09_A3_BEFORE_AFTER_ANALYSIS.md").read_text(encoding="utf-8")
    assert "C:" + chr(92) + "Users" + chr(92) not in md_text
    assert "PENDING_CFG_B_ONLINE_TELEMETRY" in md_text


def test_division_by_zero_and_boundary_values() -> None:
    """Ensure zero baseline never triggers ZeroDivisionError and empty telemetry gives N/A."""
    rel_zero, st_zero = safe_relative_change_pct(0.0, 0.25)
    assert rel_zero is None
    assert st_zero == "N/A_ZERO_BASELINE"

    rel_miss, st_miss = safe_relative_change_pct(None, 0.5)
    assert rel_miss is None
    assert st_miss == "N/A_MISSING_VALUE"

    rel_ok, st_ok = safe_relative_change_pct(0.80, 0.96)
    assert st_ok == "COMPUTED"
    assert rel_ok == pytest.approx(20.0)

    kpis_empty = compute_audit_log_security_kpis([], models=[])
    assert kpis_empty["all_models"]["hmdr_after_l1_verified"]["status"] == "NOT_APPLICABLE_NO_TAMPER_CASES"
    assert kpis_empty["all_models"]["frr_benign_honest"]["status"] == "NOT_APPLICABLE_NO_VALID_UPDATES"
    assert kpis_empty["all_models"]["rrr_replay_and_metadata"]["status"] == "NOT_APPLICABLE_NO_REPLAY_CASES"


def test_missing_upstream_artifacts_fails_closed_with_exit_2(tmp_path: Path) -> None:
    """CLI must exit with code 2 (PENDING_UPSTREAM_DEPENDENCY) rather than fabricating data."""
    with pytest.raises(MissingUpstreamDependencyError):
        evaluate_w09_a3_from_artifacts(tmp_path)
    code = cli_main(["--w09-a2-root", str(tmp_path), "--out-root", str(tmp_path / "out")])
    assert code == 2


def test_invalid_inputs_non_finite_empty_and_duplicate_rows(tmp_path: Path) -> None:
    """Validate rejection of NaN/Inf, bool-as-int, empty CSV, duplicate keys, and CSV/JSON mismatch."""
    root = _make_fixture_w09_a2_bundle(tmp_path)
    csv_path = root / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"

    # 1. CSV/JSON mismatch raises SchemaValidationError and CLI exits 3
    bad_summary_root = tmp_path / "bad_mismatch"
    _make_fixture_w09_a2_bundle(bad_summary_root)
    jpath = bad_summary_root / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jdata = json.loads(jpath.read_text(encoding="utf-8"))
    jdata["runs"][0]["after"]["macro_f1"] = 0.123456
    jpath.write_text(json.dumps(jdata), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="CSV_JSON_METRIC_MISMATCH"):
        evaluate_w09_a3_from_artifacts(bad_summary_root)
    assert cli_main(["--w09-a2-root", str(bad_summary_root), "--out-root", str(tmp_path / "o1")]) == 3

    # 2. NaN metric fails with NonFiniteMetricError
    nan_csv = tmp_path / "nan.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    nan_csv.write_text("\n".join([lines[0], lines[1].replace("0.990000", "NaN")]) + "\n", encoding="utf-8")
    with pytest.raises(NonFiniteMetricError):
        load_and_validate_matrix_csv(nan_csv)

    # 3. Duplicate row fails closed
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("\n".join([lines[0], lines[1], lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="DUPLICATE_RUN_RECORD"):
        load_and_validate_matrix_csv(dup_csv)

    # 4. Empty dataset fails closed
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(lines[0] + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="EMPTY_DATASET"):
        load_and_validate_matrix_csv(empty_csv)


def test_comparability_gate_blocks_incompatible_before_after_pairs() -> None:
    """Reject Before-After counterfactual pairing if baseline checkpoint hash or model version differs."""
    b_run = {
        "model_label": "cnn1d_23f",
        "model_id": "cnn1d_seq",
        "model_version": "2.0.0",
        "ledger_backend": "marked_local_mock_v2",
        "before": {"global_model_hash": "hash_A", "accuracy": 0.99, "macro_f1": 0.98, "benign_fpr": 0.004, "per_class_fnr": {}},
        "after": {"accuracy": 0.85, "macro_f1": 0.80, "benign_fpr": 0.05, "per_class_fnr": {}},
        "accepted_clients": 3,
        "rejected_submissions": 0,
        "quarantined_submissions": 0,
    }
    a_run_bad_hash = {**b_run, "before": {**b_run["before"], "global_model_hash": "hash_B"}}
    with pytest.raises(ComparabilityError, match="BASELINE_CHECKPOINT_MISMATCH"):
        assert_comparable_runs(b_run, a_run_bad_hash)

    runs_map = {
        ("cnn1d_23f", "transit_bit_flip_exp_no_verify"): b_run,
        ("cnn1d_23f", "transit_bit_flip_exp_verified"): a_run_bad_hash,
    }
    with pytest.raises(ComparabilityError):
        compute_counterfactual_defense_pairs(runs_map, models=["cnn1d_23f"])


def test_missing_columns_and_cli_refresh_checksums(tmp_path: Path) -> None:
    """Validate missing CSV header detection and --refresh-checksums-only exit 0."""
    bad_csv = tmp_path / "missing_col.csv"
    bad_csv.write_text("model_label,scenario_id\ncnn1d_23f,intact\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="MISSING_CSV_COLUMNS"):
        load_and_validate_matrix_csv(bad_csv)

    src_root = _make_fixture_w09_a2_bundle(tmp_path / "src")
    out_root = tmp_path / "out"
    assert cli_main(["--w09-a2-root", str(src_root), "--out-root", str(out_root)]) == 0
    assert cli_main(["--out-root", str(out_root), "--refresh-checksums-only"]) == 0
    sha_lines = (out_root / "results" / "w09_a3" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    assert {line.split("  ", 1)[1] for line in sha_lines} == set(GENERATED_PATHS)
    for line in sha_lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out_root / rel).read_bytes()).hexdigest() == digest


def test_repo_w09_a3_generated_artifacts_match_sha256sums() -> None:
    """Verify committed/generated official W09-A3 outputs match exact 23-entry SHA256SUMS.txt."""
    sha_file = _PKG_ROOT / "results" / "w09_a3" / "SHA256SUMS.txt"
    assert sha_file.is_file(), "Missing official W09-A3 manifest"
    lines = [ln for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {ln.split("  ", 1)[1] for ln in lines} == set(DELIVERY_PATHS), "Unexpected delivery paths"
    assert len(lines) == 23, f"Expected exact 23 tracked deliverables in SHA256SUMS.txt, got {len(lines)}"
    for line in lines:
        digest, rel = line.split("  ", 1)
        target = _PKG_ROOT / rel
        assert target.is_file(), f"Missing checksummed file: {rel}"
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch on {rel}"


def test_csv_internal_delta_and_metadata_cross_validation_fail_closed(tmp_path: Path) -> None:
    """Reject inconsistent CSV deltas, FNR deltas, and CSV/JSON metadata mismatches."""
    # 1. CSV delta_macro_f1 != after - before
    r1 = _make_fixture_w09_a2_bundle(tmp_path / "bad_delta")
    c1 = r1 / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"
    rows = list(csv.DictReader(c1.open(encoding="utf-8")))
    rows[0]["delta_macro_f1"] = "0.500000"
    with c1.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SchemaValidationError, match="CSV_DELTA_INCONSISTENT"):
        evaluate_w09_a3_from_artifacts(r1)

    # 2. CSV delta_fnr_dos != JSON after.per_class_fnr.dos - before.per_class_fnr.dos
    r2 = _make_fixture_w09_a2_bundle(tmp_path / "bad_fnr")
    c2 = r2 / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"
    rows = list(csv.DictReader(c2.open(encoding="utf-8")))
    rows[0]["delta_fnr_dos"] = "0.420000"
    with c2.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SchemaValidationError, match="CSV_JSON_FNR_DELTA_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r2)

    # 3. CSV defense_mode != JSON defense_mode
    r3 = _make_fixture_w09_a2_bundle(tmp_path / "bad_mode")
    c3 = r3 / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"
    rows = list(csv.DictReader(c3.open(encoding="utf-8")))
    rows[0]["defense_mode"] = "no_verify"
    with c3.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SchemaValidationError, match="CSV_JSON_METADATA_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r3)


def test_audit_jsonl_rejects_extra_runs_unknown_roles_and_quarantine_mismatch(tmp_path: Path) -> None:
    """Reject unknown scenarios, unknown submission_roles, and mismatched quarantine counts in JSONL."""
    # 1. Extra event for scenario not in CSV
    r1 = _make_fixture_w09_a2_bundle(tmp_path / "extra_ev")
    jl1 = r1 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs1 = [json.loads(ln) for ln in jl1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ghost = {**evs1[0], "scenario_id": "ghost_unknown_scenario"}
    jl1.write_text("\n".join(json.dumps(e) for e in [*evs1, ghost]) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="EXTRA_AUDIT_EVENTS_FOR_UNKNOWN_RUN"):
        evaluate_w09_a3_from_artifacts(r1)

    # 2. Unknown submission_role
    r2 = _make_fixture_w09_a2_bundle(tmp_path / "bad_role")
    jl2 = r2 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs2 = [json.loads(ln) for ln in jl2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs2[0]["submission_role"] = "unknown_mystery_role"
    jl2.write_text("\n".join(json.dumps(e) for e in evs2) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="UNKNOWN_SUBMISSION_ROLE"):
        evaluate_w09_a3_from_artifacts(r2)

    # 3. Quarantine status mismatch between JSONL and CSV
    r3 = _make_fixture_w09_a2_bundle(tmp_path / "bad_quar")
    jl3 = r3 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs3 = [json.loads(ln) for ln in jl3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ev in evs3:
        if ev["status_code"] == "QUARANTINE_SUSPECTED_POISONING":
            ev["status_code"] = "WEIGHTS_HASH_MISMATCH"
            break
    jl3.write_text("\n".join(json.dumps(e) for e in evs3) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="AUDIT_COUNT_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r3)


def test_dynamic_markdown_handles_none_rates_and_mutated_metrics_without_hardcoding(tmp_path: Path) -> None:
    """Ensure Markdown rendering never crashes on None rates and reflects mutated inputs dynamically."""
    root = _make_fixture_w09_a2_bundle(tmp_path / "dyn")
    report = evaluate_w09_a3_from_artifacts(root)

    # 1. None KPI rates render cleanly as N/A without TypeError
    report_none = json.loads(json.dumps(report))
    report_none["security_kpis"]["all_models"]["hmdr_before_no_verify"]["value"] = None
    report_none["security_kpis"]["all_models"]["hmdr_before_no_verify"]["total_tampered_updates"] = 0
    md_none = render_before_after_analysis_markdown(report_none)
    assert "(N/A)" in md_none

    # 2. Mutated values appear dynamically in Markdown conclusion instead of hardcoded W09-A2 constants
    md_dyn = render_before_after_analysis_markdown(report)
    assert "72.00% -> 96.90%" in md_dyn
    assert "0.50%–1.00%" in md_dyn
    assert "96.90%" in md_dyn
    assert "83.06%" not in md_dyn
    assert "`11` lượt" in md_dyn


def test_plot_counterfactual_handles_partial_pending_pairs_without_shape_crash(tmp_path: Path) -> None:
    """Ensure Fig 2 renders cleanly when one or more counterfactual pairs are PENDING_SCENARIO_PAIR."""
    root = _make_fixture_w09_a2_bundle(tmp_path / "plot_partial")
    report = evaluate_w09_a3_from_artifacts(root)
    pairs_partial = [dict(p) for p in report["counterfactual_defense_pairs"]]
    pairs_partial[0]["status"] = "PENDING_SCENARIO_PAIR"

    out_png = tmp_path / "fig2_partial.png"
    res_path = plot_counterfactual_defense_rescue(pairs_partial, out_png)
    assert res_path.is_file() and res_path.stat().st_size > 0


def test_p1_01_json_deltas_normal_fnr_zero_support_and_strict_json(tmp_path: Path) -> None:
    """Close P1-01/P2-01: reject tampered/missing JSON deltas, normal FNR, NaN, extra CSV fields, hash flag drift."""
    for field in ("delta_accuracy", "delta_macro_f1", "delta_benign_fpr"):
        r = _make_fixture_w09_a2_bundle(tmp_path / f"bad_{field}")
        jp = r / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
        jd = json.loads(jp.read_text(encoding="utf-8"))
        jd["runs"][0][field] = 0.5
        jp.write_text(json.dumps(jd), encoding="utf-8")
        with pytest.raises(SchemaValidationError, match="JSON_DELTA_INCONSISTENT"):
            evaluate_w09_a3_from_artifacts(r)

        r_miss = _make_fixture_w09_a2_bundle(tmp_path / f"miss_{field}")
        jp2 = r_miss / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
        jd2 = json.loads(jp2.read_text(encoding="utf-8"))
        del jd2["runs"][0][field]
        jp2.write_text(json.dumps(jd2), encoding="utf-8")
        with pytest.raises(SchemaValidationError, match="MISSING_JSON_DELTA"):
            evaluate_w09_a3_from_artifacts(r_miss)

    # Normal FNR delta mismatch and null+NaN combo must both fail closed
    r_norm = _make_fixture_w09_a2_bundle(tmp_path / "bad_norm_fnr")
    jp_n = r_norm / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd_n = json.loads(jp_n.read_text(encoding="utf-8"))
    jd_n["runs"][0]["delta_per_class_fnr"]["normal"] = 0.5
    jp_n.write_text(json.dumps(jd_n), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="JSON_FNR_DELTA_INCONSISTENT"):
        evaluate_w09_a3_from_artifacts(r_norm)

    r_nan = _make_fixture_w09_a2_bundle(tmp_path / "null_nan_fnr")
    jp_nan = r_nan / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd_nan = json.loads(jp_nan.read_text(encoding="utf-8"))
    jd_nan["runs"][0]["before"]["per_class_fnr"]["normal"] = None
    jd_nan["runs"][0]["delta_per_class_fnr"]["normal"] = float("nan")
    jp_nan.write_text(json.dumps(jd_nan), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="JSON_FNR_DELTA_MUST_BE_NULL_WHEN_SUPPORT_ZERO"):
        evaluate_w09_a3_from_artifacts(r_nan)

    # Extra CSV field and inconsistent global_hash_changed fail closed
    r_extra = _make_fixture_w09_a2_bundle(tmp_path / "extra_csv")
    cp = r_extra / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"
    lns = cp.read_text(encoding="utf-8").splitlines()
    lns[1] = lns[1] + ",UNEXPECTED_EXTRA"
    cp.write_text("\n".join(lns) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="CSV_EXTRA_FIELDS"):
        load_and_validate_matrix_csv(cp)

    r_ghc = _make_fixture_w09_a2_bundle(tmp_path / "bad_ghc")
    jp_g = r_ghc / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd_g = json.loads(jp_g.read_text(encoding="utf-8"))
    jd_g["runs"][0]["after"]["global_model_hash"] = jd_g["runs"][0]["before"]["global_model_hash"]
    jp_g.write_text(json.dumps(jd_g), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="GLOBAL_HASH_CHANGED_INCONSISTENT"):
        evaluate_w09_a3_from_artifacts(r_ghc)


def test_p1_02_comparability_gate_blocks_null_hash_seed_ledger_and_mode_drift(tmp_path: Path) -> None:
    """Close P1-02: reject null baseline hash, whitespace scope, bool/null seed, ledger mismatch, defense mode drift."""
    base_run = {
        "model_label": "cnn1d_23f",
        "model_id": "cnn1d_seq",
        "model_version": "2.0.0",
        "ledger_backend": "marked_local_mock_v2",
        "defense_mode": "no_verify",
        "before": {"global_model_hash": None},
        "after": {"global_model_hash": "h2"},
    }
    with pytest.raises(ComparabilityError, match="MISSING_OR_INVALID_BASELINE_HASH"):
        assert_comparable_runs(base_run, dict(base_run))

    valid_b = {**base_run, "before": {"global_model_hash": "h1"}}
    valid_a = {**valid_b, "defense_mode": "no_verify"}
    with pytest.raises(ComparabilityError, match="DEFENSE_MODE_SPEC_MISMATCH"):
        assert_comparable_runs(
            valid_b,
            valid_a,
            summary_context={"dataset_scope": "ok", "seed": 42, "ledger_backend": "marked_local_mock_v2"},
            expected_before_mode="no_verify",
            expected_after_mode="layer1_hash_ledger",
        )
    with pytest.raises(ComparabilityError, match="MISSING_DATASET_SCOPE"):
        assert_comparable_runs(valid_b, valid_b, summary_context={"dataset_scope": "   ", "seed": 42, "ledger_backend": "marked_local_mock_v2"})
    with pytest.raises(ComparabilityError, match="INVALID_SEED"):
        assert_comparable_runs(valid_b, valid_b, summary_context={"dataset_scope": "ok", "seed": True, "ledger_backend": "marked_local_mock_v2"})

    # End-to-end summary ledger mismatch fails closed
    r_led = _make_fixture_w09_a2_bundle(tmp_path / "bad_led")
    jp = r_led / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd = json.loads(jp.read_text(encoding="utf-8"))
    jd["ledger_backend"] = "other_ledger_v99"
    jp.write_text(json.dumps(jd), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="SUMMARY_RUN_LEDGER_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r_led)


def test_p1_02_models_audited_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    """Close P1-02: baseline hash must match models_audited when declared."""
    r = _make_fixture_w09_a2_bundle(tmp_path / "bad_ma")
    jp = r / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd = json.loads(jp.read_text(encoding="utf-8"))
    jd["models_audited"] = [
        {
            "label": "cnn1d_23f",
            "model_id": "cnn1d_seq",
            "model_version": "2.0.0",
            "state_dict_sha256": "different_checkpoint_hash",
        }
    ]
    jp.write_text(json.dumps(jd), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="BASELINE_HASH_MODEL_AUDIT_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r)


def test_p1_03_jsonl_semantics_round_id_roles_duplicates_and_reject_codes(tmp_path: Path) -> None:
    """Close P1-03: reject round_id drift, duplicate events, semantic status mismatch, role/scenario drift, whitespace."""
    # 1. round_id mismatch
    r1 = _make_fixture_w09_a2_bundle(tmp_path / "bad_round")
    jl1 = r1 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs1 = [json.loads(ln) for ln in jl1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs1[0]["round_id"] = 999
    jl1.write_text("\n".join(json.dumps(e) for e in evs1) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="AUDIT_ROUND_ID_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r1)

    # 2. Duplicate event replacing another
    r2 = _make_fixture_w09_a2_bundle(tmp_path / "dup_ev")
    jl2 = r2 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs2 = [json.loads(ln) for ln in jl2.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs2[1] = dict(evs2[0])
    jl2.write_text("\n".join(json.dumps(e) for e in evs2) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="DUPLICATE_AUDIT_EVENT_IDENTITY"):
        evaluate_w09_a3_from_artifacts(r2)

    # 3. Accepted event with WEIGHTS_HASH_MISMATCH
    r3 = _make_fixture_w09_a2_bundle(tmp_path / "bad_acc_status")
    jl3 = r3 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs3 = [json.loads(ln) for ln in jl3.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs3[0]["status_code"] = "WEIGHTS_HASH_MISMATCH"
    jl3.write_text("\n".join(json.dumps(e) for e in evs3) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="AUDIT_ACCEPTED_SEMANTIC_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r3)

    # 4. Wrong role in intact scenario
    r4 = _make_fixture_w09_a2_bundle(tmp_path / "bad_role_intact")
    jl4 = r4 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs4 = [json.loads(ln) for ln in jl4.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs4[0]["submission_role"] = "tampered_transit_exp"
    jl4.write_text("\n".join(json.dumps(e) for e in evs4) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="AUDIT_ROLE_SCENARIO_GROUP_MISMATCH"):
        evaluate_w09_a3_from_artifacts(r4)

    # 5. Trailing whitespace in submission_role
    r5 = _make_fixture_w09_a2_bundle(tmp_path / "ws_role")
    jl5 = r5 / "results" / "w09_a2" / "w09_a2_verify_audit_log.jsonl"
    evs5 = [json.loads(ln) for ln in jl5.read_text(encoding="utf-8").splitlines() if ln.strip()]
    evs5[0]["submission_role"] = "honest_client "
    jl5.write_text("\n".join(json.dumps(e) for e in evs5) + "\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="UNNORMALIZED_SUBMISSION_ROLE"):
        evaluate_w09_a3_from_artifacts(r5)


def test_p1_04_dynamic_conclusions_for_degradation_partial_block_zero_events_and_probe(tmp_path: Path) -> None:
    """Close P1-04/P2-03: ensure Markdown adapts conclusions on negative gain, partial block, 0 events, custom probe."""
    r = _make_fixture_w09_a2_bundle(tmp_path / "p104")
    jp = r / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd = json.loads(jp.read_text(encoding="utf-8"))
    jd["probe_slice_size"] = 333
    jp.write_text(json.dumps(jd), encoding="utf-8")
    rep = evaluate_w09_a3_from_artifacts(r)
    assert any("333 samples" in item for item in rep["limitations_and_pending"])

    # Negative defense gain must say 'làm giảm', never 'cứu'
    rep_deg = json.loads(json.dumps(rep))
    for p in rep_deg["counterfactual_defense_pairs"]:
        if p["pair_id"] == "CF-TRANSIT-EXP":
            p["after_defense_macro_f1"] = 0.4567
            p["defense_gain_macro_f1"] = 0.4567 - p["before_defense_macro_f1"]
    rep_deg["security_kpis"]["all_models"]["hmdr_after_l1_verified"]["detected_hash_mismatches"] = 1
    rep_deg["security_kpis"]["all_models"]["hmdr_after_l1_verified"]["total_tampered_updates"] = 2
    md_deg = render_before_after_analysis_markdown(rep_deg)
    assert "làm giảm `Macro-F1`" in md_deg
    assert "Chặn một phần" in md_deg
    assert "Ngăn triệt để" not in md_deg

    # Zero events must report insufficient evidence
    rep_zero = json.loads(json.dumps(rep))
    ak = rep_zero["security_kpis"]["all_models"]
    ak["hmdr_after_l1_verified"]["detected_hash_mismatches"] = 0
    ak["hmdr_after_l1_verified"]["total_tampered_updates"] = 0
    ak["hmdr_after_l1_verified"]["value"] = None
    ak["rrr_replay_and_metadata"]["rejected_replay_attempts"] = 0
    ak["rrr_replay_and_metadata"]["total_replay_attempts"] = 0
    ak["rrr_replay_and_metadata"]["value"] = None
    ak["poisoning_l1_only"]["total"] = 0
    ak["poisoning_l1_only"]["bypassed"] = 0
    ak["poisoning_l1_only"]["detection_rate"] = None
    ak["poisoning_three_layer_gate"]["total"] = 0
    ak["poisoning_three_layer_gate"]["quarantined"] = 0
    ak["poisoning_three_layer_gate"]["quarantine_rate"] = None
    md_zero = render_before_after_analysis_markdown(rep_zero)
    assert "Chưa đủ bằng chứng" in md_zero


def test_p1_05_charts_handle_missing_none_all_pending_and_custom_models(tmp_path: Path) -> None:
    """Close P1-05: charts render N/A/notices cleanly for None KPIs, all-pending pairs, and custom models."""
    r = _make_fixture_w09_a2_bundle(tmp_path / "p105")
    rep = evaluate_w09_a3_from_artifacts(r)

    # All-pending counterfactual chart
    all_pend = [{**p, "status": "PENDING_SCENARIO_PAIR"} for p in rep["counterfactual_defense_pairs"]]
    f2 = plot_counterfactual_defense_rescue(all_pend, tmp_path / "f2_all_pending.png")
    assert f2.is_file() and f2.stat().st_size > 0

    # Custom model + custom dataset scope in Fig 1 and Fig 3 with None KPIs
    custom_within = [
        {**rep["within_round_metrics"][0], "model_label": "custom_gru_23f"},
        *rep["within_round_metrics"][:2],
    ]
    f1 = plot_before_after_macro_f1_by_scenario(
        custom_within,
        tmp_path / "f1_custom.png",
        dataset_scope="custom split (test=1,234 samples)",
    )
    assert f1.is_file() and f1.stat().st_size > 0

    none_kpis = json.loads(json.dumps(rep["security_kpis"]))
    none_kpis["all_models"]["hmdr_before_no_verify"]["value"] = None
    none_kpis["all_models"]["poisoning_l1_only"]["detection_rate"] = None
    f3 = plot_security_rates_and_per_class_fnr(none_kpis, custom_within[:1], tmp_path / "f3_none_custom.png")
    assert f3.is_file() and f3.stat().st_size > 0


def test_p2_02_null_fnr_when_class_support_is_zero_roundtrip(tmp_path: Path) -> None:
    """Close P2-02: consistent None FNR across CSV and JSON passes validation cleanly."""
    r = _make_fixture_w09_a2_bundle(tmp_path / "zero_sup")
    jp = r / "results" / "w09_a2" / "w09_a2_fl_integrity_summary.json"
    jd = json.loads(jp.read_text(encoding="utf-8"))
    jd["runs"][0]["before"]["per_class_fnr"]["gear"] = None
    jd["runs"][0]["after"]["per_class_fnr"]["gear"] = None
    jd["runs"][0]["delta_per_class_fnr"]["gear"] = None
    jp.write_text(json.dumps(jd), encoding="utf-8")

    cp = r / "results" / "w09_a2" / "w09_a2_fl_integrity_matrix.csv"
    rows = list(csv.DictReader(cp.open(encoding="utf-8")))
    rows[0]["delta_fnr_gear"] = "N/A"
    with cp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    rep = evaluate_w09_a3_from_artifacts(r)
    assert rep["within_round_metrics"][0]["per_class_fnr"]["gear"]["delta"] is None


def test_p2_04_refresh_checksums_only_fails_closed_on_empty_dir(tmp_path: Path) -> None:
    """Close P2-04: --refresh-checksums-only must exit 2 on an empty directory."""
    empty_dir = tmp_path / "empty_out"
    empty_dir.mkdir()
    assert cli_main(["--out-root", str(empty_dir), "--refresh-checksums-only"]) == 2


@pytest.mark.parametrize(
    ("role", "changes", "error"),
    [
        ("tampered_transit_exp", {"submission_role": "honest_client"}, "AUDIT_ROLE_COUNT_MISMATCH"),
        ("poisoned_head_valid_hash", {"submission_role": "honest_client"}, "AUDIT_ROLE_COUNT_MISMATCH"),
        ("replay_stale_round_id", {"submission_role": "tampered_model_version"}, "AUDIT_ROLE_SCENARIO_MISMATCH"),
        ("tampered_transit_lsb", {"rejection_layer": "layer2_3_probe"}, "AUDIT_REJECTION_LAYER_MISMATCH"),
    ],
)
def test_p1_r01_reject_role_and_layer_drift(tmp_path: Path, role: str, changes: dict, error: str) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    log = next((root / "results/w09_a2").glob("*.jsonl"))
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    next(e for e in events if e["submission_role"] == role and not e["accepted"]).update(changes)
    log.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match=error):
        evaluate_w09_a3_from_artifacts(root)


@pytest.mark.parametrize("duplicate", [True, False])
def test_p1_r02_audited_model_membership(tmp_path: Path, duplicate: bool) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    summary = next((root / "results/w09_a2").glob("*.json"))
    data = json.loads(summary.read_text(encoding="utf-8"))
    data["models_audited"] = [{"label": "another_model"}] * (2 if duplicate else 1)
    summary.write_text(json.dumps(data), encoding="utf-8")
    error = "DUPLICATE_AUDITED_MODEL" if duplicate else "MISSING_AUDITED_MODEL"
    with pytest.raises(SchemaValidationError, match=error):
        evaluate_w09_a3_from_artifacts(root)


def test_p1_r02_forbid_cross_round_pair(tmp_path: Path) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    runs = json.loads(next((root / "results/w09_a2").glob("*.json")).read_text(encoding="utf-8"))["runs"]
    assert_comparable_runs(runs[0], runs[1])
    with pytest.raises(ComparabilityError, match="ROUND_ID_MISMATCH"):
        assert_comparable_runs(runs[0], dict(runs[1], round_id=3))


@pytest.mark.parametrize("absent", ["transit", "replay"])
def test_p1_r03_independent_evidence(tmp_path: Path, absent: str) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    report = evaluate_w09_a3_from_artifacts(root)
    events = [json.loads(line) for line in next(root.rglob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    report["security_kpis"] = compute_audit_log_security_kpis(
        [ev for ev in events if not ev["scenario_id"].startswith(absent)]
    )
    text = render_before_after_analysis_markdown(report).split("## 5.")[1]
    missing = "sửa đổi đường truyền" if absent == "transit" else "replay/metadata"
    assert f"Chưa đủ bằng chứng về {missing}" in text
    assert text.count("Chặn toàn bộ") == 1


def test_p1_r03_probe_source_and_distinct_rounds(tmp_path: Path) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    summary = next(root.rglob("*.json"))
    data = json.loads(summary.read_text(encoding="utf-8"))
    data.update(layer3_probe_split="train_fallback (333 samples; Test 100% locked)", probe_slice_size=333)
    for run in data["runs"][:2]:
        run["round_id"] = 3
    summary.write_text(json.dumps(data), encoding="utf-8")
    log = next(root.rglob("*.jsonl"))
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for ev in events:
        if ev["scenario_id"].startswith("intact_"):
            ev["round_id"] = 3
    log.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    md = render_before_after_analysis_markdown(evaluate_w09_a3_from_artifacts(root))
    assert "2 offline FL rounds (round_ids=[2, 3]" in md
    assert "train_fallback probe of 333 samples" in md
    assert "val-only" not in md and "0 Gear/RPM" not in md


@pytest.mark.parametrize("missing", GENERATED_PATHS)
def test_p2_r01_refresh_requires_every_output(tmp_path: Path, missing: str) -> None:
    for rel in GENERATED_PATHS:
        if rel != missing:
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"FIXTURE_ONLY")
    (tmp_path / "results/w09_a3/figures/other.png").write_bytes(b"FIXTURE_ONLY")
    manifest = tmp_path / "results/w09_a3/SHA256SUMS.txt"
    manifest.write_bytes(b"original")
    assert cli_main(["--out-root", str(tmp_path), "--refresh-checksums-only"]) == 2
    assert manifest.read_bytes() == b"original"


def test_p2_r01_manifest_rejects_renamed_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = []
    for rel in DELIVERY_PATHS:
        name = "results/w09_a3/figures/other.png" if rel == FIGURE_PATHS[0] else rel
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"FIXTURE_ONLY")
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    manifest = tmp_path / "results/w09_a3/SHA256SUMS.txt"
    manifest.write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.setitem(globals(), "_PKG_ROOT", tmp_path)
    with pytest.raises(AssertionError, match="Unexpected delivery paths"):
        test_repo_w09_a3_generated_artifacts_match_sha256sums()


def test_p2_r02_chart_pending_model_and_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    save = Figure.savefig

    def inspect_axes(fig, *args, **kwargs):
        captured.extend((ax.get_title(), [t.get_text() for t in ax.texts], len(ax.patches)) for ax in fig.axes)
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_axes)
    pairs = [
        {"model_label": "offline", "status": "PENDING_SCENARIO_PAIR", "pair_id": "A"},
        {"model_label": "live", "status": "COMPUTED", "pair_id": "A",
             "before_defense_macro_f1": None, "after_defense_macro_f1": 0.5},
        {"model_label": "live", "status": "COMPUTED", "pair_id": "B",
             "before_defense_macro_f1": 0.5, "after_defense_macro_f1": None},
        {"model_label": "live", "status": "COMPUTED", "pair_id": "C",
             "before_defense_macro_f1": 0.0, "after_defense_macro_f1": 0.7},
    ]
    plot_counterfactual_defense_rescue(pairs, tmp_path / "test.png")
    assert captured[0] == ("offline", ["N/A — ALL PENDING"], 0)
    assert captured[1][0] == "live" and captured[1][1].count("N/A") == 2
    assert captured[1][2] == 2 and "0.0%" in captured[1][1]


@pytest.mark.parametrize("phase", ["before", "after"])
def test_p2_r03_normal_fnr_matches_benign_fpr(tmp_path: Path, phase: str) -> None:
    root = _make_fixture_w09_a2_bundle(tmp_path)
    summary = next(root.rglob("*.json"))
    data = json.loads(summary.read_text(encoding="utf-8"))
    run = data["runs"][0]
    run[phase]["per_class_fnr"]["normal"] = 0.8
    run["delta_per_class_fnr"]["normal"] = (
        run["after"]["per_class_fnr"]["normal"] - run["before"]["per_class_fnr"]["normal"]
    )
    summary.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match=f"NORMAL_FNR_FPR_MISMATCH.*{phase}"):
        evaluate_w09_a3_from_artifacts(root)
