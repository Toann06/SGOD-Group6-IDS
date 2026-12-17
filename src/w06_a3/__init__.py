"""SGOD-P2-W06-A3 fair model comparison framework (MLPBaseline W5 vs 1D-CNN/LSTM W6)."""

from src.w06_a3.model_comparison import (
    DEFAULT_PROFILES,
    DEFAULT_SEEDS,
    ModelComparisonSpec,
    compare_architecture_pair,
    discover_candidate_runs,
    evaluate_model_group,
    plot_model_comparison_charts,
    run_w06_a3_pipeline,
)

__all__ = [
    "DEFAULT_PROFILES",
    "DEFAULT_SEEDS",
    "ModelComparisonSpec",
    "compare_architecture_pair",
    "discover_candidate_runs",
    "evaluate_model_group",
    "plot_model_comparison_charts",
    "run_w06_a3_pipeline",
]
