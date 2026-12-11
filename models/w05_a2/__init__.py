"""SGOD-P2-W05-A2: Canonical 23f/22f feature profiles & Python 3.10+ MLPBaseline."""

from models.w05_a2.feature_profiles import (
    CLASS_ORDER_MULTICLASS,
    FEATURE_ORDER_18,
    FEATURE_ORDER_22,
    FEATURE_ORDER_23,
    ScalerStats,
    apply_scaler,
    build_causal_23_and_22_features,
    fit_train_scaler,
    transform_18f_stream_to_profile,
)
from models.w05_a2.mlp_model import (
    MLPBaseline,
    MLPConfig,
    compute_state_dict_sha256,
    reorder_state_dict_for_model,
    save_checkpoint,
    verify_checkpoint,
)

__all__ = [
    "CLASS_ORDER_MULTICLASS",
    "FEATURE_ORDER_18",
    "FEATURE_ORDER_22",
    "FEATURE_ORDER_23",
    "MLPBaseline",
    "MLPConfig",
    "ScalerStats",
    "apply_scaler",
    "build_causal_23_and_22_features",
    "compute_state_dict_sha256",
    "fit_train_scaler",
    "reorder_state_dict_for_model",
    "save_checkpoint",
    "transform_18f_stream_to_profile",
    "verify_checkpoint",
]
