"""Unit and edge-case tests for FL partition validation (SGOD-P2-W04-B2)."""

from __future__ import annotations

import copy

from src.federated.contracts import (
    DataAdapter,
    MembershipEvidence,
    PartitionBundle,
    PartitionContract,
    ValidationStatus,
)
from src.federated.mock_fixtures import build_clean_mock_scenario
from src.federated.partition_validator import validate_partitions


def _check_map(report):
    return {c.check_id: c for c in report.checks}


def test_valid_partition_passes():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    report = validate_partitions(bundle, evidence, contract)
    assert report.overall_status == ValidationStatus.PASS.value
    assert all(
        c.status == ValidationStatus.PASS.value for c in report.checks
    )


def test_test_leakage_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    leaked_id = next(iter(evidence.test_ids))
    bundle.clients[0]["samples"].append(
        {"source_file": leaked_id[0], "source_line": leaked_id[1], "label": 0, "attack_type": "normal"}
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV06"].status == ValidationStatus.FAIL.value
    assert checks["PV04"].status == ValidationStatus.FAIL.value


def test_validation_leakage_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    leaked_id = next(iter(evidence.val_ids))
    bundle.clients[0]["samples"].append(
        {"source_file": leaked_id[0], "source_line": leaked_id[1], "label": 0, "attack_type": "normal"}
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV05"].status == ValidationStatus.FAIL.value


def test_purged_observation_leakage_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    leaked_id = next(iter(evidence.purged_ids))
    bundle.clients[0]["samples"].append(
        {"source_file": leaked_id[0], "source_line": leaked_id[1], "label": 0, "attack_type": "normal"}
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV07"].status == ValidationStatus.FAIL.value


def test_excluded_observation_leakage_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    leaked_id = next(iter(evidence.excluded_ids))
    bundle.clients[0]["samples"].append(
        {"source_file": leaked_id[0], "source_line": leaked_id[1], "label": 0, "attack_type": "normal"}
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV07"].status == ValidationStatus.FAIL.value


def test_non_train_and_unknown_observation_identity_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    bundle.clients[0]["samples"].append(
        {"source_file": "DoS_dataset.csv", "source_line": 999999, "label": 0, "attack_type": "normal"}
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV04"].status == ValidationStatus.FAIL.value
    assert checks["PV08"].status == ValidationStatus.FAIL.value


def test_intra_client_duplicate_detected():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    dup_rec = copy.deepcopy(bundle.clients[0]["samples"][0])
    bundle.clients[0]["samples"].append(dup_rec)
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV09"].status == ValidationStatus.FAIL.value


def test_cross_client_overlap_forbidden_vs_allowed():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    shared_rec = copy.deepcopy(bundle.clients[0]["samples"][0])
    bundle.clients[1]["samples"].append(shared_rec)

    # Forbidden by default
    report_forbidden = validate_partitions(bundle, evidence, contract)
    assert _check_map(report_forbidden)["PV10"].status == ValidationStatus.FAIL.value

    # Allowed when PartitionContract permits overlap
    allowed_contract = PartitionContract(
        expected_dataset_version="v1",
        expected_schema_version="v1",
        expected_dataset_identity_hash="MOCK_DATASET_HASH_V1",
        allow_cross_client_overlap=True,
        require_full_train_coverage=True,
        data_source_type="MOCK",
    )
    report_allowed = validate_partitions(bundle, evidence, allowed_contract)
    assert _check_map(report_allowed)["PV10"].status == ValidationStatus.PASS.value
    assert report_allowed.overall_status == ValidationStatus.PASS.value


def test_empty_partition_rejected_by_default_and_warned_when_allowed():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    bundle.clients.append({"client_id": "mock-empty-05", "samples": []})

    report_strict = validate_partitions(bundle, evidence, contract)
    assert _check_map(report_strict)["PV16"].status == ValidationStatus.FAIL.value

    warn_contract = PartitionContract(
        expected_dataset_version="v1",
        expected_schema_version="v1",
        expected_dataset_identity_hash="MOCK_DATASET_HASH_V1",
        allow_empty_client=True,
        data_source_type="MOCK",
    )
    report_warn = validate_partitions(bundle, evidence, warn_contract)
    assert _check_map(report_warn)["PV16"].status == ValidationStatus.WARNING.value


def test_missing_and_duplicate_client_ids():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    bundle.clients[0]["client_id"] = "   "
    bundle.clients[2]["client_id"] = bundle.clients[1]["client_id"]
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert checks["PV01"].status == ValidationStatus.FAIL.value
    assert checks["PV02"].status == ValidationStatus.FAIL.value


def test_unknown_missing_and_mismatched_labels():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    # Unknown label (e.g. 99)
    bundle.clients[0]["samples"][0]["label"] = 99
    # Missing label
    bundle.clients[0]["samples"][1]["label"] = None
    # Label mismatch against evidence.label_map
    rec2 = bundle.clients[1]["samples"][0]
    rec2["label"] = 1 - evidence.label_map[(rec2["source_file"], rec2["source_line"])]

    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert checks["PV13"].status == ValidationStatus.FAIL.value
    assert checks["PV13"].evidence["unknown_label_count"] == 1
    assert checks["PV13"].evidence["missing_labels"] == 1
    assert checks["PV13"].evidence["evidence_label_mismatches"] == 1


def test_same_observation_identity_different_label_across_clients():
    bundle, evidence, _ = build_clean_mock_scenario(seed=42)
    rec = copy.deepcopy(bundle.clients[0]["samples"][0])
    rec["label"] = 1 - rec["label"]
    bundle.clients[1]["samples"].append(rec)

    contract = PartitionContract(
        expected_dataset_version="v1",
        expected_schema_version="v1",
        expected_dataset_identity_hash="MOCK_DATASET_HASH_V1",
        allow_cross_client_overlap=True,
        data_source_type="MOCK",
    )
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert checks["PV13"].status == ValidationStatus.FAIL.value
    assert checks["PV13"].evidence["same_id_different_label_count"] >= 1


def test_same_payload_different_observation_identity_is_not_leakage():
    """Repeated CAN payloads with distinct (source_file, source_line) must PASS."""
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    # Verify normal samples actually share identical payload_hash across clients
    hashes_c0 = {
        r["payload_hash"] for r in bundle.clients[0]["samples"] if r["label"] == 0
    }
    hashes_c1 = {
        r["payload_hash"] for r in bundle.clients[1]["samples"] if r["label"] == 0
    }
    assert len(hashes_c0 & hashes_c1) > 0
    report = validate_partitions(bundle, evidence, contract)
    assert report.overall_status == ValidationStatus.PASS.value


def test_dataset_and_schema_version_mismatch():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    bundle.dataset_version = "v999"
    bundle.schema_version = "v0"
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert checks["PV14"].status == ValidationStatus.FAIL.value
    assert checks["PV15"].status == ValidationStatus.FAIL.value


def test_missing_membership_evidence_never_returns_pass():
    """Even with zero cross-client overlap, missing evidence MUST return NOT_VERIFIABLE."""
    bundle, _, contract = build_clean_mock_scenario(seed=42)
    report_none = validate_partitions(bundle, None, contract)
    assert report_none.overall_status == ValidationStatus.NOT_VERIFIABLE.value
    assert _check_map(report_none)["PV17"].status == ValidationStatus.NOT_VERIFIABLE.value

    incomplete_evidence = MembershipEvidence(is_complete=False)
    report_inc = validate_partitions(bundle, incomplete_evidence, contract)
    assert report_inc.overall_status == ValidationStatus.NOT_VERIFIABLE.value


def test_partial_train_coverage_and_data_accounting_mismatch():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    bundle.clients[0]["samples"].pop()

    # Strict full coverage required -> FAIL on PV11 & PV12
    report_strict = validate_partitions(bundle, evidence, contract)
    checks_strict = _check_map(report_strict)
    assert checks_strict["PV11"].status == ValidationStatus.FAIL.value
    assert checks_strict["PV12"].status == ValidationStatus.FAIL.value

    # Partial coverage allowed -> WARNING on PV11, PASS on PV12
    partial_contract = PartitionContract(
        expected_dataset_version="v1",
        expected_schema_version="v1",
        expected_dataset_identity_hash="MOCK_DATASET_HASH_V1",
        require_full_train_coverage=False,
        data_source_type="MOCK",
    )
    report_partial = validate_partitions(bundle, evidence, partial_contract)
    checks_partial = _check_map(report_partial)
    assert checks_partial["PV11"].status == ValidationStatus.WARNING.value
    assert checks_partial["PV12"].status == ValidationStatus.PASS.value


def test_malformed_partition_data_detected():
    bundle = PartitionBundle(
        dataset_version="v1",
        schema_version="v1",
        clients=[{"client_id": "c1", "samples": ["not_a_dict", {"source_file": "", "source_line": -5}]}],
    )
    _, evidence, contract = build_clean_mock_scenario(seed=42)
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV03"].status == ValidationStatus.FAIL.value
    assert checks["PV18"].status == ValidationStatus.FAIL.value


def test_stage1_aggregate_hash_manifest_is_not_verifiable(tmp_path):
    """Stage 1 split_manifest.json only has aggregate hashes -> NOT_VERIFIABLE."""
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(
        '{"dataset_version":"v1","schema_version":"v1","membership_hashes":{"train":"abc"}}',
        encoding="utf-8",
    )
    evidence = DataAdapter.load_membership_evidence(manifest_path)
    assert evidence.is_complete is False
    bundle, _, contract = build_clean_mock_scenario(seed=42)
    report = validate_partitions(bundle, evidence, contract)
    assert report.overall_status == ValidationStatus.NOT_VERIFIABLE.value


def test_observation_in_both_train_and_test_membership_fails_pv19():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    # Inject same observation ID into both train_ids and test_ids
    dup_id = next(iter(evidence.train_ids))
    evidence.test_ids.add(dup_id)
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert report.overall_status == ValidationStatus.FAIL.value
    assert checks["PV19"].status == ValidationStatus.FAIL.value
    assert checks["PV19"].evidence["split_overlap_counts"]["train_test"] == 1


def test_malformed_membership_json_and_csv_detected(tmp_path):
    import pytest

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        DataAdapter.load_membership_evidence(bad_root)

    malformed_ev_json = tmp_path / "malformed_ev.json"
    malformed_ev_json.write_text(
        '{"train_ids": [["DoS_dataset.csv", 1], "bad_entry"], "val_ids": [], "test_ids": []}',
        encoding="utf-8",
    )
    ev = DataAdapter.load_membership_evidence(malformed_ev_json)
    assert len(ev.malformed_entries) == 1
    bundle, _, contract = build_clean_mock_scenario(seed=42)
    report = validate_partitions(bundle, ev, contract)
    assert _check_map(report)["PV19"].status == ValidationStatus.FAIL.value

    bad_csv = tmp_path / "bad_membership.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    ev_csv = DataAdapter.load_membership_evidence(bad_csv)
    assert ev_csv.is_complete is False
    assert len(ev_csv.malformed_entries) >= 1


def test_evidence_version_mismatch_fails_pv14_and_pv15():
    bundle, evidence, contract = build_clean_mock_scenario(seed=42)
    evidence.dataset_version = "v2_wrong"
    evidence.schema_version = "v2_wrong"
    report = validate_partitions(bundle, evidence, contract)
    checks = _check_map(report)
    assert checks["PV14"].status == ValidationStatus.FAIL.value
    assert checks["PV15"].status == ValidationStatus.FAIL.value
