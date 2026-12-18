"""Deterministic synthetic mock fixtures for SGOD-P2-W04-B2."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Tuple

from src.federated.contracts import (
    MembershipEvidence,
    ObservationId,
    PartitionBundle,
    PartitionContract,
)

MOCK_SOURCES = (
    ("DoS_dataset.csv", "dos"),
    ("Fuzzy_dataset.csv", "fuzzy"),
    ("gear_dataset.csv", "gear"),
    ("RPM_dataset.csv", "rpm"),
    ("normal_run_data.txt", "normal"),
)


def _payload_hash(can_id: str, data_hex: str) -> str:
    return hashlib.sha256(f"{can_id}|{data_hex}".encode("utf-8")).hexdigest()[:16]


def build_clean_mock_scenario(
    seed: int = 42,
    num_clients: int = 4,
    train_per_source: int = 24,
) -> Tuple[PartitionBundle, MembershipEvidence, PartitionContract]:
    """Build a deterministic, leak-free synthetic FL partition scenario (MOCK)."""
    rng = random.Random(seed)

    train_records: List[Dict[str, Any]] = []
    train_ids = set()
    val_ids = set()
    test_ids = set()
    purged_ids = set()
    excluded_ids = set()
    label_map: Dict[ObservationId, int] = {}
    attack_type_map: Dict[ObservationId, str] = {}

    for src_file, atk_type in MOCK_SOURCES:
        line = 1
        # Train rows
        for i in range(train_per_source):
            is_attack = (atk_type != "normal") and (i % 3 == 0)
            lbl = 1 if is_attack else 0
            row_atk = atk_type if is_attack else "normal"
            # Intentionally repeat payloads across normal rows to test
            # that payload repetition != observation leakage.
            ph = _payload_hash("0316", "0000000000000000" if lbl == 0 else f"ff00{i:04x}")
            obs_id = (src_file, line)
            train_ids.add(obs_id)
            label_map[obs_id] = lbl
            attack_type_map[obs_id] = row_atk
            train_records.append(
                {
                    "source_file": src_file,
                    "source_line": line,
                    "label": lbl,
                    "attack_type": row_atk,
                    "payload_hash": ph,
                }
            )
            line += 1

        # Purged gap rows
        for _ in range(2):
            obs_id = (src_file, line)
            purged_ids.add(obs_id)
            label_map[obs_id] = 0
            attack_type_map[obs_id] = "normal"
            line += 1

        # Validation rows
        for _ in range(4):
            obs_id = (src_file, line)
            val_ids.add(obs_id)
            label_map[obs_id] = 0
            attack_type_map[obs_id] = "normal"
            line += 1

        # Test rows
        for _ in range(4):
            obs_id = (src_file, line)
            test_ids.add(obs_id)
            label_map[obs_id] = 0
            attack_type_map[obs_id] = "normal"
            line += 1

        # Excluded shared-tail rows (CSV only)
        if src_file.endswith(".csv"):
            for _ in range(2):
                obs_id = (src_file, line)
                excluded_ids.add(obs_id)
                label_map[obs_id] = 0
                attack_type_map[obs_id] = "normal"
                line += 1

    # Deterministic seeded shuffle for allocating train rows to simulated clients
    shuffled = list(train_records)
    rng.shuffle(shuffled)

    clients: List[Dict[str, Any]] = [
        {"client_id": f"mock-client-{i + 1:02d}", "samples": []}
        for i in range(num_clients)
    ]
    for idx, rec in enumerate(shuffled):
        clients[idx % num_clients]["samples"].append(rec)

    bundle = PartitionBundle(
        dataset_version="v1",
        schema_version="v1",
        dataset_identity_hash="MOCK_DATASET_HASH_V1",
        partition_strategy="mock_seeded_stratified",
        data_source_type="MOCK",
        seed=seed,
        clients=clients,
        provenance={
            "generator": "src.federated.mock_fixtures.build_clean_mock_scenario",
            "seed": seed,
            "is_mock": True,
        },
    )

    evidence = MembershipEvidence(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        purged_ids=purged_ids,
        excluded_ids=excluded_ids,
        label_map=label_map,
        attack_type_map=attack_type_map,
        dataset_version="v1",
        schema_version="v1",
        dataset_identity_hash="MOCK_DATASET_HASH_V1",
        is_complete=True,
        evidence_source="synthetic_mock_fixture",
        notes=f"Deterministic synthetic mock fixture (seed={seed}).",
    )

    contract = PartitionContract(
        expected_dataset_version="v1",
        expected_schema_version="v1",
        expected_dataset_identity_hash="MOCK_DATASET_HASH_V1",
        allow_cross_client_overlap=False,
        require_full_train_coverage=True,
        allow_empty_client=False,
        min_clients=1,
        data_source_type="MOCK",
        partition_strategy="mock_seeded_stratified",
    )

    return bundle, evidence, contract
