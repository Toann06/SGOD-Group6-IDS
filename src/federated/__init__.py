"""Federated Learning partition validation and client distribution analysis (SGOD-P2-W04-B2)."""

from src.federated.contracts import (
    STATUS_DEFINITIONS,
    DataAdapter,
    MembershipEvidence,
    ObservationId,
    PartitionBundle,
    PartitionContract,
    ValidationStatus,
)
from src.federated.partition_validator import (
    CheckResult,
    PartitionValidationReport,
    validate_partitions,
)
from src.federated.client_distribution import (
    analyze_client_distribution,
    export_distribution_artifacts,
)
from src.federated.packed_validator import (
    PackedIndex,
    load_packed_b1_index,
    validate_b1_packed_scenario,
)
from src.federated.partition_leakage_audit import run_partition_leakage_audit

__all__ = [
    "ValidationStatus",
    "STATUS_DEFINITIONS",
    "ObservationId",
    "PartitionContract",
    "MembershipEvidence",
    "PartitionBundle",
    "DataAdapter",
    "CheckResult",
    "PartitionValidationReport",
    "validate_partitions",
    "analyze_client_distribution",
    "export_distribution_artifacts",
    "run_partition_leakage_audit",
    "PackedIndex",
    "load_packed_b1_index",
    "validate_b1_packed_scenario",
]
