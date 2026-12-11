"""SGOD Phase 2 Week 5 A3: Metrics v1, Confusion Matrix, Evaluator & CAN-ID Ablation."""

from .can_id_ablation import (
    AblationReport,
    FeatureCompatibilityError,
    FeatureIssue,
    audit_feature_compatibility,
    run_can_id_ablation,
)
from .confusion_matrix import (
    ConfusionMatrixResult,
    build_confusion_matrix,
    render_confusion_matrix_figure,
    save_confusion_matrix_bundle,
)
from .metrics import (
    MetricsValidationError,
    aggregate_three_seed_runs,
    compute_binary_roc_ap,
    compute_metrics_v1,
)
from .phase2_evaluator import (
    ComparabilityError,
    CheckpointIntegrityError,
    Phase2Evaluator,
    compute_model_signature,
    sha256_file,
)

__all__ = [
    "AblationReport",
    "CheckpointIntegrityError",
    "ComparabilityError",
    "ConfusionMatrixResult",
    "FeatureCompatibilityError",
    "FeatureIssue",
    "MetricsValidationError",
    "Phase2Evaluator",
    "aggregate_three_seed_runs",
    "audit_feature_compatibility",
    "build_confusion_matrix",
    "compute_binary_roc_ap",
    "compute_metrics_v1",
    "compute_model_signature",
    "render_confusion_matrix_figure",
    "run_can_id_ablation",
    "save_confusion_matrix_bundle",
    "sha256_file",
]
