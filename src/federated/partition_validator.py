"""Core FL partition validator independent of B1's partitioning strategy."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from src.federated.contracts import (
    STATUS_DEFINITIONS,
    MembershipEvidence,
    ObservationId,
    PartitionBundle,
    PartitionContract,
    ValidationStatus,
    parse_observation_id,
)


@dataclass
class CheckResult:
    """Result of a single partition validation check."""

    check_id: str
    name: str
    status: str  # PASS | FAIL | WARNING | NOT_VERIFIABLE | NOT_APPLICABLE
    detail: str
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PartitionValidationReport:
    """Complete validation report for an FL partition bundle."""

    task_id: str
    data_source_type: str
    partition_strategy: str
    overall_status: str
    timestamp_utc: str
    dataset_version: Optional[str]
    schema_version: Optional[str]
    client_count: int
    total_partition_rows: int
    unique_observation_count: int
    checks: List[CheckResult]
    status_definitions: Dict[str, str] = field(
        default_factory=lambda: dict(STATUS_DEFINITIONS)
    )
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "data_source_type": self.data_source_type,
            "partition_strategy": self.partition_strategy,
            "overall_status": self.overall_status,
            "timestamp_utc": self.timestamp_utc,
            "dataset_version": self.dataset_version,
            "schema_version": self.schema_version,
            "client_count": self.client_count,
            "total_partition_rows": self.total_partition_rows,
            "unique_observation_count": self.unique_observation_count,
            "checks": [asdict(c) for c in self.checks],
            "status_definitions": self.status_definitions,
            "provenance": self.provenance,
        }


def _derive_overall_status(checks: List[CheckResult]) -> str:
    statuses = {c.status for c in checks}
    if ValidationStatus.FAIL.value in statuses:
        return ValidationStatus.FAIL.value
    if ValidationStatus.NOT_VERIFIABLE.value in statuses:
        return ValidationStatus.NOT_VERIFIABLE.value
    if ValidationStatus.WARNING.value in statuses:
        return ValidationStatus.WARNING.value
    return ValidationStatus.PASS.value


def validate_partitions(
    bundle: PartitionBundle,
    evidence: Optional[MembershipEvidence],
    contract: Optional[PartitionContract] = None,
) -> PartitionValidationReport:
    """Validate FL client partitions against split membership and contract rules.

    Never uses payload hash alone as leakage evidence and never uses local row
    indices as global observation identities. Returns NOT_VERIFIABLE when
    membership evidence is missing or incomplete.
    """
    cfg = contract or PartitionContract(data_source_type=bundle.data_source_type)
    checks: List[CheckResult] = []

    # ------------------------------------------------------------------
    # Structural & Malformed Data Checks (PV01, PV02, PV03, PV16, PV18)
    # ------------------------------------------------------------------
    malformed_errors: List[str] = []
    invalid_client_ids: List[Any] = []
    client_ids_seen: List[str] = []
    empty_clients: List[str] = []

    if not isinstance(bundle.clients, list):
        malformed_errors.append("bundle.clients must be a list")
        clients_list: List[Any] = []
    else:
        clients_list = bundle.clients

    if len(clients_list) < cfg.min_clients:
        malformed_errors.append(
            f"client count {len(clients_list)} < min_clients {cfg.min_clients}"
        )

    parsed_clients: List[Tuple[str, List[Tuple[ObservationId, Dict[str, Any]]]]] = []
    total_rows = 0

    for idx, client_obj in enumerate(clients_list):
        if not isinstance(client_obj, dict):
            malformed_errors.append(f"client[{idx}] is not a dict")
            continue

        cid = client_obj.get("client_id")
        if not isinstance(cid, str) or not cid.strip():
            invalid_client_ids.append({"index": idx, "client_id": cid})
            cid_str = f"<invalid_{idx}>"
        else:
            cid_str = cid.strip()
            client_ids_seen.append(cid_str)

        samples = client_obj.get("samples")
        if not isinstance(samples, list):
            malformed_errors.append(f"client '{cid_str}' samples must be a list")
            continue

        if len(samples) == 0:
            empty_clients.append(cid_str)

        parsed_samples: List[Tuple[ObservationId, Dict[str, Any]]] = []
        for s_idx, rec in enumerate(samples):
            total_rows += 1
            obs_id, err = parse_observation_id(rec)
            if obs_id is None or err is not None:
                malformed_errors.append(
                    f"client '{cid_str}' sample[{s_idx}]: {err}"
                )
                continue
            parsed_samples.append((obs_id, rec))

        parsed_clients.append((cid_str, parsed_samples))

    # PV01: Valid Client ID
    checks.append(
        CheckResult(
            check_id="PV01",
            name="valid_client_id",
            status=(
                ValidationStatus.PASS.value
                if not invalid_client_ids and len(clients_list) > 0
                else ValidationStatus.FAIL.value
            ),
            detail=(
                "All client IDs are valid non-empty strings."
                if not invalid_client_ids and len(clients_list) > 0
                else f"Invalid or missing client IDs: {invalid_client_ids[:5]}"
            ),
            evidence={"invalid_client_ids": invalid_client_ids[:20]},
        )
    )

    # PV02: Unique Client IDs
    cid_counts = Counter(client_ids_seen)
    dup_cids = [cid for cid, cnt in cid_counts.items() if cnt > 1]
    checks.append(
        CheckResult(
            check_id="PV02",
            name="unique_client_ids",
            status=(
                ValidationStatus.PASS.value
                if not dup_cids
                else ValidationStatus.FAIL.value
            ),
            detail=(
                "All client IDs are unique."
                if not dup_cids
                else f"Duplicate client IDs detected: {dup_cids}"
            ),
            evidence={"duplicate_client_ids": dup_cids},
        )
    )

    # PV03 & PV18: Valid Partition Structure & Malformed Partition Data
    struct_ok = len(malformed_errors) == 0 and len(clients_list) > 0
    checks.append(
        CheckResult(
            check_id="PV03",
            name="valid_partition_structure",
            status=(
                ValidationStatus.PASS.value
                if struct_ok
                else ValidationStatus.FAIL.value
            ),
            detail=(
                f"Partition structure valid for {len(parsed_clients)} clients."
                if struct_ok
                else f"Partition structure errors ({len(malformed_errors)}): {malformed_errors[:5]}"
            ),
            evidence={"error_count": len(malformed_errors), "sample_errors": malformed_errors[:10]},
        )
    )
    checks.append(
        CheckResult(
            check_id="PV18",
            name="malformed_partition_data",
            status=(
                ValidationStatus.PASS.value
                if not malformed_errors
                else ValidationStatus.FAIL.value
            ),
            detail=(
                "No malformed partition records detected."
                if not malformed_errors
                else f"Malformed partition data ({len(malformed_errors)} issues)."
            ),
            evidence={"malformed_count": len(malformed_errors), "examples": malformed_errors[:10]},
        )
    )

    # PV16: Empty Partition Check
    if not empty_clients:
        pv16_status = ValidationStatus.PASS.value
        pv16_detail = "No empty client partitions."
    elif cfg.allow_empty_client:
        pv16_status = ValidationStatus.WARNING.value
        pv16_detail = f"Empty client partitions allowed by contract: {empty_clients}"
    else:
        pv16_status = ValidationStatus.FAIL.value
        pv16_detail = f"Empty client partitions not allowed: {empty_clients}"
    checks.append(
        CheckResult(
            check_id="PV16",
            name="non_empty_partitions",
            status=pv16_status,
            detail=pv16_detail,
            evidence={"empty_clients": empty_clients},
        )
    )

    # ------------------------------------------------------------------
    # Metadata Checks (PV14, PV15)
    # ------------------------------------------------------------------
    ds_ok = bundle.dataset_version == cfg.expected_dataset_version
    if cfg.expected_dataset_identity_hash and bundle.dataset_identity_hash:
        ds_ok = ds_ok and (
            bundle.dataset_identity_hash == cfg.expected_dataset_identity_hash
        )
    if evidence is not None:
        if evidence.dataset_version is not None and evidence.dataset_version != cfg.expected_dataset_version:
            ds_ok = False
        if (
            cfg.expected_dataset_identity_hash
            and evidence.dataset_identity_hash
            and evidence.dataset_identity_hash != cfg.expected_dataset_identity_hash
        ):
            ds_ok = False
    checks.append(
        CheckResult(
            check_id="PV14",
            name="dataset_version_match",
            status=(
                ValidationStatus.PASS.value if ds_ok else ValidationStatus.FAIL.value
            ),
            detail=(
                f"Dataset version '{bundle.dataset_version}' matches expected '{cfg.expected_dataset_version}'."
                if ds_ok
                else f"Dataset version/hash mismatch: bundle='{bundle.dataset_version}', evidence='{evidence.dataset_version if evidence else None}', expected='{cfg.expected_dataset_version}'."
            ),
            evidence={
                "actual_dataset_version": bundle.dataset_version,
                "evidence_dataset_version": evidence.dataset_version if evidence else None,
                "expected_dataset_version": cfg.expected_dataset_version,
                "actual_hash": bundle.dataset_identity_hash,
                "expected_hash": cfg.expected_dataset_identity_hash,
            },
        )
    )

    schema_ok = bundle.schema_version == cfg.expected_schema_version
    if evidence is not None and evidence.schema_version is not None:
        if evidence.schema_version != cfg.expected_schema_version:
            schema_ok = False
    checks.append(
        CheckResult(
            check_id="PV15",
            name="schema_version_match",
            status=(
                ValidationStatus.PASS.value
                if schema_ok
                else ValidationStatus.FAIL.value
            ),
            detail=(
                f"Schema version '{bundle.schema_version}' matches expected '{cfg.expected_schema_version}'."
                if schema_ok
                else f"Schema version mismatch: bundle='{bundle.schema_version}', evidence='{evidence.schema_version if evidence else None}', expected='{cfg.expected_schema_version}'."
            ),
            evidence={
                "actual_schema_version": bundle.schema_version,
                "evidence_schema_version": evidence.schema_version if evidence else None,
                "expected_schema_version": cfg.expected_schema_version,
            },
        )
    )

    # ------------------------------------------------------------------
    # Intra-client Duplicates & Cross-client Overlap (PV09, PV10)
    # ------------------------------------------------------------------
    intra_client_dups: Dict[str, int] = {}
    client_id_sets: Dict[str, Set[ObservationId]] = {}
    obs_to_clients: Dict[ObservationId, List[str]] = defaultdict(list)
    all_partition_ids: Set[ObservationId] = set()

    for cid_str, samples in parsed_clients:
        seen_in_client: Set[ObservationId] = set()
        dup_count = 0
        for obs_id, _ in samples:
            if obs_id in seen_in_client:
                dup_count += 1
            else:
                seen_in_client.add(obs_id)
                obs_to_clients[obs_id].append(cid_str)
            all_partition_ids.add(obs_id)
        if dup_count > 0:
            intra_client_dups[cid_str] = dup_count
        client_id_sets[cid_str] = seen_in_client

    # PV09: Intra-client duplicates
    checks.append(
        CheckResult(
            check_id="PV09",
            name="no_intra_client_duplicates",
            status=(
                ValidationStatus.PASS.value
                if not intra_client_dups
                else ValidationStatus.FAIL.value
            ),
            detail=(
                "No duplicate observation identities within any client."
                if not intra_client_dups
                else f"Duplicate observation identities within clients: {intra_client_dups}"
            ),
            evidence={"intra_client_duplicate_counts": intra_client_dups},
        )
    )

    # PV10: Cross-client overlap
    overlapping_obs = {
        obs_id: cids for obs_id, cids in obs_to_clients.items() if len(cids) > 1
    }
    if len(parsed_clients) < 2:
        pv10_status = ValidationStatus.NOT_APPLICABLE.value
        pv10_detail = "Fewer than 2 clients; cross-client overlap not applicable."
    elif not overlapping_obs:
        pv10_status = ValidationStatus.PASS.value
        pv10_detail = "Zero cross-client observation overlap."
    elif cfg.allow_cross_client_overlap:
        pv10_status = ValidationStatus.PASS.value
        pv10_detail = (
            f"Cross-client overlap ({len(overlapping_obs)} observations) "
            f"is permitted by PartitionContract."
        )
    else:
        pv10_status = ValidationStatus.FAIL.value
        pv10_detail = (
            f"Forbidden cross-client overlap detected for {len(overlapping_obs)} observations."
        )
    checks.append(
        CheckResult(
            check_id="PV10",
            name="cross_client_overlap",
            status=pv10_status,
            detail=pv10_detail,
            evidence={
                "overlap_observation_count": len(overlapping_obs),
                "allow_cross_client_overlap": cfg.allow_cross_client_overlap,
            },
        )
    )

    # ------------------------------------------------------------------
    # Label Integrity & Consistency (PV13)
    # ------------------------------------------------------------------
    missing_labels = 0
    unknown_labels: List[Any] = []
    unknown_attack_types: List[Any] = []
    label_mismatches_evidence: int = 0
    obs_first_label: Dict[ObservationId, int] = {}
    inconsistent_obs_labels: Set[ObservationId] = set()

    for _, samples in parsed_clients:
        for obs_id, rec in samples:
            lbl = rec.get("label")
            if lbl is None:
                missing_labels += 1
            elif isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in cfg.allowed_labels:
                unknown_labels.append(lbl)
            else:
                prev_lbl = obs_first_label.get(obs_id)
                if prev_lbl is None:
                    obs_first_label[obs_id] = lbl
                elif prev_lbl != lbl:
                    inconsistent_obs_labels.add(obs_id)
                if evidence and evidence.label_map is not None and obs_id in evidence.label_map:
                    if evidence.label_map[obs_id] != lbl:
                        label_mismatches_evidence += 1

            atype = rec.get("attack_type")
            if atype is not None and atype not in cfg.allowed_attack_types:
                unknown_attack_types.append(atype)
    pv13_ok = (
        missing_labels == 0
        and len(unknown_labels) == 0
        and len(unknown_attack_types) == 0
        and label_mismatches_evidence == 0
        and len(inconsistent_obs_labels) == 0
    )
    checks.append(
        CheckResult(
            check_id="PV13",
            name="label_integrity_and_consistency",
            status=ValidationStatus.PASS.value if pv13_ok else ValidationStatus.FAIL.value,
            detail=(
                "All labels and attack types are valid and consistent."
                if pv13_ok
                else (
                    f"Label issues: missing={missing_labels}, "
                    f"unknown_labels={len(unknown_labels)}, "
                    f"unknown_attack_types={len(unknown_attack_types)}, "
                    f"evidence_mismatches={label_mismatches_evidence}, "
                    f"same_id_diff_label={len(inconsistent_obs_labels)}"
                )
            ),
            evidence={
                "missing_labels": missing_labels,
                "unknown_label_count": len(unknown_labels),
                "unknown_attack_type_count": len(unknown_attack_types),
                "evidence_label_mismatches": label_mismatches_evidence,
                "same_id_different_label_count": len(inconsistent_obs_labels),
            },
        )
    )

    # ------------------------------------------------------------------
    # Membership Evidence Checks (PV17, PV19, PV04..PV08, PV11, PV12)
    # ------------------------------------------------------------------
    has_complete_evidence = (
        evidence is not None
        and evidence.is_complete
        and len(evidence.train_ids) > 0
    )

    checks.append(
        CheckResult(
            check_id="PV17",
            name="membership_evidence_completeness",
            status=(
                ValidationStatus.PASS.value
                if has_complete_evidence
                else ValidationStatus.NOT_VERIFIABLE.value
            ),
            detail=(
                f"Complete membership evidence provided ({evidence.evidence_source})."
                if has_complete_evidence
                else (
                    "Missing or incomplete split membership evidence; cannot verify "
                    "train/val/test/purged/excluded membership."
                )
            ),
            evidence={
                "evidence_present": evidence is not None,
                "is_complete": evidence.is_complete if evidence else False,
                "train_id_count": len(evidence.train_ids) if evidence else 0,
            },
        )
    )

    # PV19: Membership Evidence Internal Consistency (disjointness & malformed entries)
    if evidence is None:
        checks.append(
            CheckResult(
                check_id="PV19",
                name="membership_evidence_consistency",
                status=ValidationStatus.NOT_VERIFIABLE.value,
                detail="Membership evidence not provided.",
                evidence={},
            )
        )
    else:
        split_pairs = [
            ("train_val", evidence.train_ids & evidence.val_ids),
            ("train_test", evidence.train_ids & evidence.test_ids),
            ("val_test", evidence.val_ids & evidence.test_ids),
            ("train_purged", evidence.train_ids & evidence.purged_ids),
            ("train_excluded", evidence.train_ids & evidence.excluded_ids),
            ("val_purged", evidence.val_ids & evidence.purged_ids),
            ("val_excluded", evidence.val_ids & evidence.excluded_ids),
            ("test_purged", evidence.test_ids & evidence.purged_ids),
            ("test_excluded", evidence.test_ids & evidence.excluded_ids),
            ("purged_excluded", evidence.purged_ids & evidence.excluded_ids),
        ]
        overlap_summary = {name: len(ov) for name, ov in split_pairs if len(ov) > 0}
        malformed_ev_count = len(evidence.malformed_entries)
        ev_consistent = (len(overlap_summary) == 0) and (malformed_ev_count == 0)
        checks.append(
            CheckResult(
                check_id="PV19",
                name="membership_evidence_consistency",
                status=(
                    ValidationStatus.PASS.value
                    if ev_consistent
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    "Membership evidence splits are mutually disjoint and well-formed."
                    if ev_consistent
                    else (
                        f"Membership evidence corruption: split_overlaps={overlap_summary}, "
                        f"malformed_entries={malformed_ev_count}."
                    )
                ),
                evidence={
                    "split_overlap_counts": overlap_summary,
                    "malformed_entry_count": malformed_ev_count,
                    "malformed_examples": evidence.malformed_entries[:10],
                },
            )
        )

    if not has_complete_evidence or evidence is None:
        for cid, cname in [
            ("PV04", "observations_in_train"),
            ("PV05", "no_validation_leakage"),
            ("PV06", "no_test_leakage"),
            ("PV07", "no_purged_or_excluded_leakage"),
            ("PV08", "no_unknown_observation_identity"),
            ("PV11", "train_coverage"),
        ]:
            checks.append(
                CheckResult(
                    check_id=cid,
                    name=cname,
                    status=ValidationStatus.NOT_VERIFIABLE.value,
                    detail="Membership evidence is missing or incomplete.",
                    evidence={},
                )
            )
    else:
        known_ids = evidence.all_known_ids()
        in_val = all_partition_ids & evidence.val_ids
        in_test = all_partition_ids & evidence.test_ids
        in_purged = all_partition_ids & evidence.purged_ids
        in_excluded = all_partition_ids & evidence.excluded_ids
        unknown_obs = all_partition_ids - known_ids
        not_in_train = all_partition_ids - evidence.train_ids

        # PV04: Observations in train
        checks.append(
            CheckResult(
                check_id="PV04",
                name="observations_in_train",
                status=(
                    ValidationStatus.PASS.value
                    if len(not_in_train) == 0 and len(all_partition_ids) > 0
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    f"All {len(all_partition_ids)} unique partitioned observations belong to train."
                    if len(not_in_train) == 0 and len(all_partition_ids) > 0
                    else f"{len(not_in_train)} observations do not belong to train set."
                ),
                evidence={"non_train_count": len(not_in_train)},
            )
        )

        # PV05: No validation leakage
        checks.append(
            CheckResult(
                check_id="PV05",
                name="no_validation_leakage",
                status=(
                    ValidationStatus.PASS.value
                    if not in_val
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    "Zero validation observations in client partitions."
                    if not in_val
                    else f"LEAKAGE: {len(in_val)} validation observations found in client partitions."
                ),
                evidence={"val_leakage_count": len(in_val)},
            )
        )

        # PV06: No test leakage
        checks.append(
            CheckResult(
                check_id="PV06",
                name="no_test_leakage",
                status=(
                    ValidationStatus.PASS.value
                    if not in_test
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    "Zero test observations in client partitions."
                    if not in_test
                    else f"LEAKAGE: {len(in_test)} test observations found in client partitions."
                ),
                evidence={"test_leakage_count": len(in_test)},
            )
        )

        # PV07: No purged or excluded leakage
        purged_or_excl = in_purged | in_excluded
        checks.append(
            CheckResult(
                check_id="PV07",
                name="no_purged_or_excluded_leakage",
                status=(
                    ValidationStatus.PASS.value
                    if not purged_or_excl
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    "Zero purged or excluded observations in client partitions."
                    if not purged_or_excl
                    else f"LEAKAGE: {len(in_purged)} purged and {len(in_excluded)} excluded observations found."
                ),
                evidence={
                    "purged_leakage_count": len(in_purged),
                    "excluded_leakage_count": len(in_excluded),
                },
            )
        )

        # PV08: Unknown observation identity
        checks.append(
            CheckResult(
                check_id="PV08",
                name="no_unknown_observation_identity",
                status=(
                    ValidationStatus.PASS.value
                    if not unknown_obs
                    else ValidationStatus.FAIL.value
                ),
                detail=(
                    "All observation identities are known in membership evidence."
                    if not unknown_obs
                    else f"{len(unknown_obs)} unknown observation identities not in split evidence."
                ),
                evidence={"unknown_identity_count": len(unknown_obs)},
            )
        )

        # PV11: Train coverage
        covered_train = all_partition_ids & evidence.train_ids
        missing_train = evidence.train_ids - all_partition_ids
        coverage_ratio = (
            len(covered_train) / len(evidence.train_ids)
            if len(evidence.train_ids) > 0
            else 0.0
        )
        if not missing_train:
            pv11_status = ValidationStatus.PASS.value
            pv11_detail = "100% of train observations are covered by client partitions."
        elif cfg.require_full_train_coverage:
            pv11_status = ValidationStatus.FAIL.value
            pv11_detail = (
                f"Incomplete train coverage: {len(missing_train)} train observations missing "
                f"(coverage={coverage_ratio:.4f})."
            )
        else:
            pv11_status = ValidationStatus.WARNING.value
            pv11_detail = (
                f"Partial train coverage allowed by contract: {len(missing_train)} train "
                f"observations omitted (coverage={coverage_ratio:.4f})."
            )
        checks.append(
            CheckResult(
                check_id="PV11",
                name="train_coverage",
                status=pv11_status,
                detail=pv11_detail,
                evidence={
                    "train_total": len(evidence.train_ids),
                    "train_covered": len(covered_train),
                    "train_missing": len(missing_train),
                    "coverage_ratio": round(coverage_ratio, 6),
                },
            )
        )

    # PV12: Data Accounting
    sum_client_rows = sum(len(samples) for _, samples in parsed_clients)
    total_intra_dups = sum(intra_client_dups.values())
    total_cross_overlaps = sum(len(cids) - 1 for cids in overlapping_obs.values())
    expected_reconciled_rows = len(all_partition_ids) + total_intra_dups + total_cross_overlaps
    accounting_ok = (sum_client_rows == total_rows) and (
        sum_client_rows == expected_reconciled_rows
    )
    if has_complete_evidence and evidence is not None and cfg.require_full_train_coverage:
        if len(all_partition_ids) != len(evidence.train_ids):
            accounting_ok = False

    checks.append(
        CheckResult(
            check_id="PV12",
            name="data_accounting",
            status=(
                ValidationStatus.PASS.value
                if accounting_ok
                else ValidationStatus.FAIL.value
            ),
            detail=(
                f"Data accounting reconciled: total_rows={total_rows}, "
                f"unique_ids={len(all_partition_ids)}."
                if accounting_ok
                else (
                    f"Data accounting mismatch: total_rows={total_rows}, "
                    f"parsed_rows={sum_client_rows}, unique_ids={len(all_partition_ids)}."
                )
            ),
            evidence={
                "total_rows": total_rows,
                "parsed_rows": sum_client_rows,
                "unique_observation_count": len(all_partition_ids),
                "expected_train_count": len(evidence.train_ids) if has_complete_evidence and evidence else None,
            },
        )
    )

    overall_status = _derive_overall_status(checks)
    return PartitionValidationReport(
        task_id="SGOD-P2-W04-B2",
        data_source_type=cfg.data_source_type,
        partition_strategy=bundle.partition_strategy,
        overall_status=overall_status,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        dataset_version=bundle.dataset_version,
        schema_version=bundle.schema_version,
        client_count=len(parsed_clients),
        total_partition_rows=total_rows,
        unique_observation_count=len(all_partition_ids),
        checks=checks,
        provenance={
            "bundle_provenance": bundle.provenance,
            "evidence_source": evidence.evidence_source if evidence else None,
            "seed": bundle.seed,
        },
    )
