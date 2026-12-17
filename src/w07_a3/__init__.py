"""SGOD-P2-W07-A3 Phase 2 final metrics aggregator and FL convergence parser."""

from src.w07_a3.fl_convergence import (
    ATTACK_CLASSES_W07,
    REQUIRED_FL_LOG_FIELDS,
    aggregate_fl_convergence,
    discover_fl_log_files,
    extract_per_class_attack_summary,
    parse_fl_log_file,
    plot_fl_convergence,
    run_w07_a3_pipeline,
)

__all__ = [
    "ATTACK_CLASSES_W07",
    "REQUIRED_FL_LOG_FIELDS",
    "aggregate_fl_convergence",
    "discover_fl_log_files",
    "extract_per_class_attack_summary",
    "parse_fl_log_file",
    "plot_fl_convergence",
    "run_w07_a3_pipeline",
]
