"""SGOD-P3-W08-A3 Phase 3 security metrics and Security Test Matrix utilities."""

from src.w08_a3.security_metrics import (
    ATTACK_CLASSES,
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

__all__ = [
    "ATTACK_CLASSES",
    "DEFAULT_THRESHOLD_POLICY",
    "REQUIRED_MATRIX_COLUMNS",
    "SECURITY_METRIC_DEFINITIONS",
    "audit_matrix_contract_coverage",
    "build_default_security_test_matrix",
    "compute_false_rejection_rate",
    "compute_hash_mismatch_detection_rate",
    "compute_model_degradation",
    "compute_multi_seed_poison_degradation",
    "compute_overhead_summary",
    "compute_replay_rejection_rate",
    "summarize_round_security_telemetry",
    "validate_security_test_matrix",
]
