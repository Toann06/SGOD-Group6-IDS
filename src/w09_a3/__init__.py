"""SGOD-P3-W09-A3 Before-After Metrics Evaluation & Integrity Defense Analytics."""

from src.w09_a3.before_after_metrics import (
    ATTACK_CLASSES,
    CLASS_ORDER_MULTICLASS,
    COUNTERFACTUAL_DEFENSE_PAIRS,
    DEFAULT_METRIC_TOLERANCE,
    KNOWN_SUBMISSION_ROLES,
    ComparabilityError,
    MissingUpstreamDependencyError,
    NonFiniteMetricError,
    SchemaValidationError,
    compute_audit_log_security_kpis,
    compute_counterfactual_defense_pairs,
    compute_within_round_records,
    evaluate_w09_a3_from_artifacts,
    safe_relative_change_pct,
)

__all__ = [
    "ATTACK_CLASSES",
    "CLASS_ORDER_MULTICLASS",
    "COUNTERFACTUAL_DEFENSE_PAIRS",
    "DEFAULT_METRIC_TOLERANCE",
    "KNOWN_SUBMISSION_ROLES",
    "ComparabilityError",
    "MissingUpstreamDependencyError",
    "NonFiniteMetricError",
    "SchemaValidationError",
    "compute_audit_log_security_kpis",
    "compute_counterfactual_defense_pairs",
    "compute_within_round_records",
    "evaluate_w09_a3_from_artifacts",
    "safe_relative_change_pct",
]
