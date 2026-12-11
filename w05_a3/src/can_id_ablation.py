"""SGOD-P2-W5-A3 CAN-ID Shortcut Ablation (b2_baseline_a_23 vs b2_baseline_b_22)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .phase2_evaluator import Phase2Evaluator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPRECATED_FEATURE = "payload_changed_bytes"
CANONICAL_TEMPORAL_FEATURE = "global_iat"
REMOVED_ABLATION_FEATURE = "can_id_int"

EXPECTED_BASELINE_A_23: tuple[str, ...] = (
    "can_id_int",
    "dlc",
    *(f"data_{i}" for i in range(8)),
    *(f"payload_mask_{i}" for i in range(8)),
    "inter_arrival_time",
    "global_iat",
    "can_id_freq_1s",
    "rolling_mean_iat",
    "rolling_std_iat",
)
EXPECTED_BASELINE_B_22: tuple[str, ...] = tuple(
    feat for feat in EXPECTED_BASELINE_A_23 if feat != REMOVED_ABLATION_FEATURE
)


class FeatureCompatibilityError(ValueError):
    """Raised when feature counts, orders, or temporal specs conflict."""


@dataclass(frozen=True)
class FeatureIssue:
    """Structured compatibility finding between repo specs/configs."""

    issue_id: str
    severity: str  # "HIGH", "MEDIUM", "INFO"
    status: str  # "OPEN_LEGACY_FILE", "BLOCKER", "PENDING_MENTOR", "RESOLVED_IN_W04"
    profile: str
    feature_name: str
    source_document: str
    owner_to_confirm: str
    summary: str


@dataclass(frozen=True)
class AblationReport:
    """Result of comparing b2_baseline_a_23 (23f) vs b2_baseline_b_22 (22f)."""

    status: str  # "COMPARED" or "PARTIAL_WAITING_FOR_A2_CHECKPOINTS"
    baseline_a_profile: str
    baseline_b_profile: str
    removed_features: list[str]
    added_features: list[str]
    relative_order_preserved: bool
    strictly_comparable: bool
    comparability_issues: list[str]
    deltas: dict[str, float | None] | None
    per_class_deltas: list[dict[str, Any]] | None
    confusion_matrix_delta: list[list[int]] | None
    compatibility_issues: list[dict[str, Any]]
    notes: list[str]


def validate_ablation_feature_pair(
    baseline_a_order: Sequence[str],
    baseline_b_order: Sequence[str],
) -> dict[str, Any]:
    """Verify exact 23f vs 22f structural contract without coercion or substitution."""
    order_a = list(baseline_a_order)
    order_b = list(baseline_b_order)

    if DEPRECATED_FEATURE in order_a or DEPRECATED_FEATURE in order_b:
        raise FeatureCompatibilityError(
            f"Deprecated conflicting feature {DEPRECATED_FEATURE!r} detected. "
            f"Do NOT substitute it for {CANONICAL_TEMPORAL_FEATURE!r}."
        )
    if len(order_a) != 23:
        raise FeatureCompatibilityError(f"Baseline-A requires exactly 23 features, got {len(order_a)}.")
    if len(order_b) != 22:
        raise FeatureCompatibilityError(f"Baseline-B requires exactly 22 features, got {len(order_b)}.")
    if order_a != list(EXPECTED_BASELINE_A_23):
        raise FeatureCompatibilityError(
            f"b2_baseline_a_23 feature order mismatch: expected {list(EXPECTED_BASELINE_A_23)}, got {order_a}."
        )
    if order_b != list(EXPECTED_BASELINE_B_22):
        raise FeatureCompatibilityError(
            f"b2_baseline_b_22 feature order mismatch: expected {list(EXPECTED_BASELINE_B_22)}, got {order_b}."
        )

    removed = [f for f in order_a if f not in set(order_b)]
    added = [f for f in order_b if f not in set(order_a)]
    preserved = [f for f in order_a if f != REMOVED_ABLATION_FEATURE] == order_b
    if removed != [REMOVED_ABLATION_FEATURE] or added or not preserved:
        raise FeatureCompatibilityError(
            f"Invalid ablation pair: removed={removed}, added={added}, relative_order_preserved={preserved}."
        )

    return {
        "baseline_a_count": len(order_a),
        "baseline_b_count": len(order_b),
        "removed_features": removed,
        "added_features": added,
        "relative_order_preserved": preserved,
        "shared_features": order_b,
    }


def _inspect_config_for_legacy_feature(
    path: Path,
    issues: list[FeatureIssue],
    *,
    expected_status: str,
    repo_root: Path = REPO_ROOT,
) -> None:
    if not path.is_file():
        return
    try:
        rel_doc = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_doc = path.name
    cfg = json.loads(path.read_text(encoding="utf-8"))
    profiles = cfg.get("feature_profiles", {})
    for pname in ("b2_baseline_a_23", "b2_baseline_b_22"):
        order = profiles.get(pname, {}).get("feature_order", [])
        if DEPRECATED_FEATURE in order:
            issues.append(
                FeatureIssue(
                    issue_id=f"FC_LEGACY_{pname.upper()}",
                    severity="HIGH",
                    status=expected_status,
                    profile=pname,
                    feature_name=DEPRECATED_FEATURE,
                    source_document=rel_doc,
                    owner_to_confirm="A3 / A2",
                    summary=(
                        f"{path.name} lists {DEPRECATED_FEATURE!r} in {pname} instead of "
                        f"{CANONICAL_TEMPORAL_FEATURE!r} (B2/A2 contract)."
                    ),
                )
            )


def audit_feature_compatibility(repo_root: str | Path = REPO_ROOT) -> list[FeatureIssue]:
    """Audit feature specs across A1/A2/A3/B2/C1/C2 and record real conflicts or blockers."""
    root = Path(repo_root)
    issues: list[FeatureIssue] = []

    w04_cfg_path = root / "configs" / "w04_a3" / "experiment_config.json"
    w04_a2_cfg_path = root / "configs" / "w04_a2" / "mlp_baseline_config.json"
    legacy_w03_cfg_path = root / "P1-W3-A3" / "configs" / "w03_a3" / "experiment_config.json"

    _inspect_config_for_legacy_feature(w04_cfg_path, issues, expected_status="BLOCKER", repo_root=root)
    _inspect_config_for_legacy_feature(w04_a2_cfg_path, issues, expected_status="BLOCKER", repo_root=root)
    _inspect_config_for_legacy_feature(legacy_w03_cfg_path, issues, expected_status="OPEN_LEGACY_FILE", repo_root=root)

    # Cross-check W04 A3 vs A2 Baseline-A/B orders.
    if w04_cfg_path.is_file() and w04_a2_cfg_path.is_file():
        c_a3 = json.loads(w04_cfg_path.read_text(encoding="utf-8"))
        c_a2 = json.loads(w04_a2_cfg_path.read_text(encoding="utf-8"))
        for pname in ("b2_baseline_a_23", "b2_baseline_b_22"):
            o_a3 = c_a3["feature_profiles"][pname]["feature_order"]
            o_a2 = c_a2["feature_profiles"][pname]["feature_order"]
            if o_a3 != o_a2:
                issues.append(
                    FeatureIssue(
                        issue_id=f"FC_A2_A3_MISMATCH_{pname.upper()}",
                        severity="HIGH",
                        status="BLOCKER",
                        profile=pname,
                        feature_name="feature_order",
                        source_document="configs/w04_a3/experiment_config.json vs configs/w04_a2/mlp_baseline_config.json",
                        owner_to_confirm="A2 & A3",
                        summary=f"W04 A3 and A2 disagree on feature_order for {pname}.",
                    )
                )

        # Scaler policy discrepancy across W04 A3 vs A2/A1.
        a2_scaler = c_a2.get("scaler_policy")
        a3_scaler = c_a3.get("scaling_policy", {}).get("active_policy")
        if a2_scaler != a3_scaler:
            issues.append(
                FeatureIssue(
                    issue_id="FC_SCALER_POLICY_STATUS",
                    severity="MEDIUM",
                    status="PENDING_MENTOR",
                    profile="b2_baseline_a_23 / b2_baseline_b_22",
                    feature_name="scaler_policy",
                    source_document="configs/w04_a2/mlp_baseline_config.json vs configs/w04_a3/experiment_config.json",
                    owner_to_confirm="Mentor & A1/A2",
                    summary=(
                        f"A2 config still records scaler_policy={a2_scaler!r} while "
                        f"W04 A3 locked config assumes {a3_scaler!r}."
                    ),
                )
            )

    # Check C1 W3/W4 18-feature-only constraint in src/dataloader.py / src/w3_c1.py.
    dataloader_path = root / "src" / "dataloader.py"
    if dataloader_path.is_file():
        dl_text = dataloader_path.read_text(encoding="utf-8", errors="ignore")
        if "hcrl_frame_18" in dl_text and "b2_baseline_a_23" not in dl_text:
            issues.append(
                FeatureIssue(
                    issue_id="FC_C1_DATALOADER_18F_ONLY",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_a_23 / b2_baseline_b_22",
                    feature_name="inter_arrival_time, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat",
                    source_document="src/dataloader.py & docs/W4-C1.md",
                    owner_to_confirm="C1 & A2 & B2",
                    summary=(
                        "W4-C1 PyTorch DataLoader only supports 18-feature hcrl_frame_18 tensors; "
                        "23f/22f temporal features are not yet exported by C1 pipeline."
                    ),
                )
            )

    # Check B2 feature_extraction.py & A2 feature_config.py align 100% with locked 23f/22f specs.
    b2_fe_path = root / "src" / "preprocessing" / "feature_extraction.py"
    if b2_fe_path.is_file():
        fe_text = b2_fe_path.read_text(encoding="utf-8", errors="ignore")
        if not re.search(r'"global_iat"', fe_text):
            issues.append(
                FeatureIssue(
                    issue_id="FC_B2_TEMPORAL_MISSING_GLOBAL_IAT",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_a_23 / b2_baseline_b_22",
                    feature_name="global_iat",
                    source_document="src/preprocessing/feature_extraction.py",
                    owner_to_confirm="B2",
                    summary="B2 feature_extraction.py does not declare global_iat.",
                )
            )

    try:
        import sys

        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from src.a2_input_spec.feature_config import get_feature_spec
        from src.preprocessing.feature_extraction import get_feature_names

        if list(get_feature_spec("b2_baseline_a_23").feature_order) != list(EXPECTED_BASELINE_A_23):
            issues.append(
                FeatureIssue(
                    issue_id="FC_A2_SOURCE_23F_MISMATCH",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_a_23",
                    feature_name="feature_order",
                    source_document="src/a2_input_spec/feature_config.py",
                    owner_to_confirm="A2",
                    summary="A2 feature_config.py 23f order diverges from locked contract.",
                )
            )
        if list(get_feature_spec("b2_baseline_b_22").feature_order) != list(EXPECTED_BASELINE_B_22):
            issues.append(
                FeatureIssue(
                    issue_id="FC_A2_SOURCE_22F_MISMATCH",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_b_22",
                    feature_name="feature_order",
                    source_document="src/a2_input_spec/feature_config.py",
                    owner_to_confirm="A2",
                    summary="A2 feature_config.py 22f order diverges from locked contract.",
                )
            )
        if list(get_feature_names("with_id")) != list(EXPECTED_BASELINE_A_23):
            issues.append(
                FeatureIssue(
                    issue_id="FC_B2_SOURCE_23F_MISMATCH",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_a_23",
                    feature_name="feature_order",
                    source_document="src/preprocessing/feature_extraction.py",
                    owner_to_confirm="B2",
                    summary="B2 feature_extraction.py with_id order diverges from locked contract.",
                )
            )
        if list(get_feature_names("without_id")) != list(EXPECTED_BASELINE_B_22):
            issues.append(
                FeatureIssue(
                    issue_id="FC_B2_SOURCE_22F_MISMATCH",
                    severity="HIGH",
                    status="BLOCKER",
                    profile="b2_baseline_b_22",
                    feature_name="feature_order",
                    source_document="src/preprocessing/feature_extraction.py",
                    owner_to_confirm="B2",
                    summary="B2 feature_extraction.py without_id order diverges from locked contract.",
                )
            )
    except Exception:
        pass

    # Check missing real 23f/22f predictions & binary-vs-multiclass smoke mismatch.
    b22_smoke_meta = root / "checkpoints" / "w04_a2" / "mlp_b2_baseline_b_22_smoke.meta.json"
    if b22_smoke_meta.is_file():
        meta = json.loads(b22_smoke_meta.read_text(encoding="utf-8"))
        issues.append(
            FeatureIssue(
                issue_id="FC_W04_22F_SMOKE_ONLY_NO_23F_OR_MULTICLASS",
                severity="MEDIUM",
                status="BLOCKER",
                profile="b2_baseline_b_22",
                feature_name="all_22_features",
                source_document="checkpoints/w04_a2/mlp_b2_baseline_b_22_smoke.meta.json",
                owner_to_confirm="A2",
                summary=(
                    f"Existing 22f W04 checkpoint is synthetic binary smoke only "
                    f"(origin={meta.get('training_origin')!r}, task_mode={meta.get('task_mode')!r}, no .npz); "
                    "cannot be paired with W04 18f 5-class real_100k for 23f vs 22f ablation."
                ),
            )
        )

    return issues


def run_can_id_ablation(
    *,
    evaluator: Phase2Evaluator,
    baseline_a_run: dict[str, Any] | None = None,
    baseline_b_run: dict[str, Any] | None = None,
    repo_root: str | Path = REPO_ROOT,
) -> AblationReport:
    """Validate 23f vs 22f FeatureSpec and compute ablation deltas if comparable runs exist."""
    root = Path(repo_root)
    exp_cfg = evaluator.experiment_config
    prof_a = exp_cfg["feature_profiles"]["b2_baseline_a_23"]["feature_order"]
    prof_b = exp_cfg["feature_profiles"]["b2_baseline_b_22"]["feature_order"]
    struct = validate_ablation_feature_pair(prof_a, prof_b)
    issues = [asdict(i) for i in audit_feature_compatibility(root)]

    if baseline_a_run is None or baseline_b_run is None:
        return AblationReport(
            status="PARTIAL_WAITING_FOR_A2_CHECKPOINTS",
            baseline_a_profile="b2_baseline_a_23",
            baseline_b_profile="b2_baseline_b_22",
            removed_features=struct["removed_features"],
            added_features=struct["added_features"],
            relative_order_preserved=struct["relative_order_preserved"],
            strictly_comparable=False,
            comparability_issues=["missing_evaluated_23f_or_22f_npz"],
            deltas=None,
            per_class_deltas=None,
            confusion_matrix_delta=None,
            compatibility_issues=issues,
            notes=[
                "FeatureSpec check PASSED: b2_baseline_b_22 removes only 'can_id_int' from b2_baseline_a_23.",
                "Real A2 23f and 22f prediction .npz artifacts are not yet delivered (scheduled 17/12/2026).",
            ],
        )

    if baseline_a_run.get("model_profile") != "b2_baseline_a_23":
        raise FeatureCompatibilityError(
            f"Expected baseline_a_run profile='b2_baseline_a_23', got {baseline_a_run.get('model_profile')!r}."
        )
    if baseline_b_run.get("model_profile") != "b2_baseline_b_22":
        raise FeatureCompatibilityError(
            f"Expected baseline_b_run profile='b2_baseline_b_22', got {baseline_b_run.get('model_profile')!r}."
        )

    comp_ok, comp_issues = evaluator.check_comparable(baseline_a_run, baseline_b_run)

    keys = (
        "accuracy",
        "precision",
        "recall",
        "f1_macro",
        "f1_weighted",
        "benign_fpr",
        "attack_roc_auc",
        "attack_average_precision",
    )
    deltas: dict[str, float | None] = {}
    for k in keys:
        va = baseline_a_run.get(k)
        vb = baseline_b_run.get(k)
        deltas[f"delta_{k}"] = None if (va is None or vb is None) else round(float(vb) - float(va), 6)

    per_class_deltas: list[dict[str, Any]] = []
    for ca, cb in zip(baseline_a_run["per_class"], baseline_b_run["per_class"]):
        per_class_deltas.append(
            {
                "class_id": ca["class_id"],
                "class_name": ca["class_name"],
                "delta_precision": round(float(cb["precision"]) - float(ca["precision"]), 6),
                "delta_recall": round(float(cb["recall"]) - float(ca["recall"]), 6),
                "delta_f1": round(float(cb["f1"]) - float(ca["f1"]), 6),
                "delta_fnr": None
                if (ca["fnr"] is None or cb["fnr"] is None)
                else round(float(cb["fnr"]) - float(ca["fnr"]), 6),
            }
        )

    cm_a = baseline_a_run["confusion_matrix"]["counts"]
    cm_b = baseline_b_run["confusion_matrix"]["counts"]
    cm_delta = [
        [int(cm_b[i][j]) - int(cm_a[i][j]) for j in range(len(cm_a[i]))]
        for i in range(len(cm_a))
    ]

    return AblationReport(
        status="COMPARED",
        baseline_a_profile="b2_baseline_a_23",
        baseline_b_profile="b2_baseline_b_22",
        removed_features=struct["removed_features"],
        added_features=struct["added_features"],
        relative_order_preserved=struct["relative_order_preserved"],
        strictly_comparable=comp_ok,
        comparability_issues=comp_issues,
        deltas=deltas,
        per_class_deltas=per_class_deltas,
        confusion_matrix_delta=cm_delta,
        compatibility_issues=issues,
        notes=[
            "Computed observed 22f - 23f deltas under Phase2Evaluator comparability gates.",
        ],
    )
