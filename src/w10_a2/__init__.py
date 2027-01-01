"""SGOD-P3-W10-A2: Multi-round noisy/poisoned FL stress testing & 5-class stratified probe."""

from src.w10_a2.poisoning_stress_runner import (
    CLASS_NAMES,
    DEFAULT_W10_SCENARIOS,
    MODULE_VERSION,
    MultiRoundScenarioResult,
    RoundTrajectoryPoint,
    StratifiedProbeMetadata,
    aggregate_coordinate_trimmed_mean,
    build_client_partitions,
    build_prefix_val_probe,
    build_stratified_val_probe,
    result_to_json_dict,
    run_multiround_stress_scenario,
)

__all__ = [
    "CLASS_NAMES",
    "DEFAULT_W10_SCENARIOS",
    "MODULE_VERSION",
    "MultiRoundScenarioResult",
    "RoundTrajectoryPoint",
    "StratifiedProbeMetadata",
    "aggregate_coordinate_trimmed_mean",
    "build_client_partitions",
    "build_prefix_val_probe",
    "build_stratified_val_probe",
    "result_to_json_dict",
    "run_multiround_stress_scenario",
]
