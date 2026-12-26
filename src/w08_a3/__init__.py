"""SGOD-P3-W08-A3: Security Deviation Metrics and 3-Layer Security Test Matrix."""

from .security_test_matrix import (
    EXPECTED_MODELS,
    EXPECTED_SCENARIOS,
    MissingArtifactError,
    NonFiniteMetricError,
    SchemaValidationError,
    build_security_test_matrix,
    compute_security_kpis,
    generate_w08_figures,
    render_w08_markdown_report,
    run_w08_a3_pipeline,
    write_sha256sums,
)

__all__ = [
    "EXPECTED_MODELS",
    "EXPECTED_SCENARIOS",
    "MissingArtifactError",
    "NonFiniteMetricError",
    "SchemaValidationError",
    "build_security_test_matrix",
    "compute_security_kpis",
    "generate_w08_figures",
    "render_w08_markdown_report",
    "run_w08_a3_pipeline",
    "write_sha256sums",
]
