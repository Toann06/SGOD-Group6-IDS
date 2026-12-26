"""SGOD-P2-W07-A3: Phase 2 Final Metrics Aggregation, Charts, and Interpretation."""

from .phase2_metrics_summary import (
    DEFAULT_REQUIRED_CENTRALIZED_METRICS,
    MissingArtifactError,
    NonFiniteMetricError,
    SchemaValidationError,
    aggregate_phase2_metrics,
    build_centralized_table,
    build_demo_readiness_table,
    build_fl_scaled_table,
    generate_all_figures,
    render_markdown_report,
    write_sha256sums,
)

__all__ = [
    "DEFAULT_REQUIRED_CENTRALIZED_METRICS",
    "MissingArtifactError",
    "NonFiniteMetricError",
    "SchemaValidationError",
    "aggregate_phase2_metrics",
    "build_centralized_table",
    "build_demo_readiness_table",
    "build_fl_scaled_table",
    "generate_all_figures",
    "render_markdown_report",
    "write_sha256sums",
]
