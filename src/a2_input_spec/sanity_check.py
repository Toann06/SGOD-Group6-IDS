"""Comprehensive Input Tensor Sanity Check suite for SGOD A2 (REQ-01).

Directly executes the actual A2 preprocessing pipelines (`0.1.0-mock` and Schema
`1.0.0` B1/B2 contracts), validates generated input/label tensors, checks
artifact compatibility and column-order invariance, runs controlled failure probes,
explicitly marks real-data checks as SKIP when raw HCRL files are absent, and
writes versioned tensor artifacts, structured JSON summaries, and text logs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.a2_input_spec.adapter import AdapterParseError, adapt_normalized_to_features
from src.a2_input_spec.feature_config import (
    EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
    FEATURE_ORDER,
    FORBIDDEN_TARGET_NAMES,
    INTEGRATION_SCHEMA_VERSION,
    NORMALIZED_COLUMNS_18,
    SCHEMA_VERSION,
    FeatureProfile,
    FeatureSpec,
    get_default_feature_spec,
    get_feature_order,
    get_feature_spec,
)
from src.a2_input_spec.mock_data import generate_mock_can_dataset
from src.a2_input_spec.preprocessing import (
    ArtifactCompatibilityError,
    IDSPreprocessingPipeline,
    purged_temporal_split,
    run_integrated_v1_pipeline,
)
from src.a2_input_spec.schema import (
    DataLeakageError,
    SchemaValidationError,
    assert_no_label_or_leakage_in_features,
    validate_normalized_input_dataframe,
)
from src.a2_input_spec.tensor_validation import (
    TensorValidationError,
    build_causal_3d_sequences,
    validate_feature_tensor,
    validate_label_tensor,
    validate_tensor_pair,
)

SANITY_CHECK_VERSION: str = "1.1.1-sanity"
CheckStatus = Literal["PASS", "FAIL", "SKIP"]
ALLOWED_DATA_ORIGINS: frozenset[str] = frozenset(
    {"MOCK DATA", "SYNTHETIC_B1_B2", "B1_FIXTURE_12_ROWS", "GROUP_C_C1_C2", "REAL_RAW_HCRL"}
)

def _rel_display(path: Path, root: Path) -> str:
    """Return workspace-relative POSIX path when inside repo root to avoid host-specific paths."""
    try:
        return "./" + path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()

REAL_HCRL_RAW_FILENAMES: Tuple[str, ...] = (
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
    "normal_run_data.txt",
)


@dataclass
class SanityCheckItem:
    """Single sanity-check assertion result with explicit PASS/FAIL/SKIP status."""

    check_id: str
    category: str
    description: str
    status: CheckStatus
    data_origin: str  # "MOCK DATA" | "SYNTHETIC_B1_B2" | "B1_FIXTURE_12_ROWS" | "REAL_RAW_HCRL" | "ARTIFACT"
    details: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SanityCheckReport:
    """Structured end-to-end report produced by the A2 Input Tensor Sanity Check."""

    sanity_check_version: str
    executed_at_utc: str
    environment: Dict[str, str]
    overall_status: Literal["PASS", "FAIL"]
    exit_code: int
    counts: Dict[str, int]
    items: List[SanityCheckItem] = field(default_factory=list)
    tensor_summaries: Dict[str, Any] = field(default_factory=dict)
    artifact_paths: Dict[str, str] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sanity_check_version": self.sanity_check_version,
            "executed_at_utc": self.executed_at_utc,
            "environment": self.environment,
            "overall_status": self.overall_status,
            "exit_code": self.exit_code,
            "counts": self.counts,
            "items": [asdict(item) for item in self.items],
            "tensor_summaries": self.tensor_summaries,
            "artifact_paths": self.artifact_paths,
            "limitations": self.limitations,
        }


def compute_array_sha256(tensor: np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest over shape, dtype, and raw C-order bytes."""
    if not isinstance(tensor, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(tensor).__name__}.")
    h = hashlib.sha256()
    header = f"{tuple(tensor.shape)}|{tensor.dtype.str}|".encode("utf-8")
    h.update(header)
    contig = np.ascontiguousarray(tensor)
    h.update(contig.view(np.uint8).data)
    return h.hexdigest()


def compute_tensor_statistics(tensor: np.ndarray) -> Dict[str, Any]:
    """Compute shape, dtype, finiteness, and summary stats without copying large tensors."""
    if not isinstance(tensor, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(tensor).__name__}.")
    size = int(tensor.size)
    is_float = bool(np.issubdtype(tensor.dtype, np.floating))
    nan_count = int(np.isnan(tensor).sum()) if is_float else 0
    posinf_count = int(np.isposinf(tensor).sum()) if is_float else 0
    neginf_count = int(np.isneginf(tensor).sum()) if is_float else 0
    finite_ok = (nan_count == 0) and (posinf_count == 0) and (neginf_count == 0)
    stats: Dict[str, Any] = {
        "shape": list(tensor.shape),
        "ndim": int(tensor.ndim),
        "size": size,
        "dtype": str(tensor.dtype),
        "nan_count": nan_count,
        "posinf_count": posinf_count,
        "neginf_count": neginf_count,
        "finite_ok": finite_ok,
    }
    if size > 0 and finite_ok and bool(np.issubdtype(tensor.dtype, np.number)):
        stats["min"] = float(tensor.min())
        stats["max"] = float(tensor.max())
        stats["mean"] = float(tensor.mean(dtype=np.float64))
        stats["std"] = float(tensor.std(dtype=np.float64))
    return stats


def verify_purge_gap_coverage(
    df: pd.DataFrame,
    split_labels: pd.Series,
    *,
    gap_seconds: float = 1.0,
    iat_window: int = 10,
    seq_len: int = 4,
    check_id: str = "INP05_PURGE_GAP_COVERAGE",
    data_origin: str = "SYNTHETIC_B1_B2",
) -> SanityCheckItem:
    """Verify INP-05 quantitatively: 1% purge gap strictly exceeds max causal window duration per source."""
    if "timestamp" not in df.columns:
        return _fail_item(
            check_id,
            "Anti-Leakage & Split",
            "Verify Purge Gap 1% exceeds max causal temporal window & sequence duration (INP-05)",
            "Missing required 'timestamp' column.",
        )

    ts_all = pd.to_numeric(df["timestamp"], errors="coerce")
    sources = df["source_file"].unique().tolist() if "source_file" in df.columns else [None]
    per_source_metrics: Dict[str, Dict[str, float]] = {}
    failing_sources: List[str] = []

    for src in sources:
        mask = (df["source_file"] == src) if src is not None else pd.Series(True, index=df.index)
        src_key = str(src) if src is not None else "<global>"
        src_ts = ts_all.loc[mask]
        src_splits = split_labels.loc[mask]

        tr_ts = src_ts.loc[src_splits == "train"].dropna().sort_values(kind="mergesort")
        va_ts = src_ts.loc[src_splits == "val"].dropna().sort_values(kind="mergesort")
        te_ts = src_ts.loc[src_splits == "test"].dropna().sort_values(kind="mergesort")

        if tr_ts.empty or va_ts.empty or te_ts.empty:
            failing_sources.append(f"{src_key}:missing_split")
            continue

        gap_tv = float(va_ts.iloc[0] - tr_ts.iloc[-1])
        gap_vt = float(te_ts.iloc[0] - va_ts.iloc[-1])
        min_purge_gap = min(gap_tv, gap_vt)

        # Compute max empirical rolling/sequence duration bounded by gap_seconds reset
        sorted_vals = src_ts.dropna().sort_values(kind="mergesort").to_numpy(dtype=np.float64)
        diffs = np.diff(sorted_vals)
        valid_diffs = diffs[(diffs >= 0.0) & (diffs <= gap_seconds)]
        p99_dt = float(np.percentile(valid_diffs, 99)) if valid_diffs.size > 0 else 0.0
        est_rolling_s = min(gap_seconds, p99_dt * float(iat_window))
        est_seq_s = min(gap_seconds, p99_dt * float(max(0, seq_len - 1)))
        max_causal_window_s = max(float(gap_seconds), est_rolling_s, est_seq_s)

        ok_src = min_purge_gap > max_causal_window_s
        if not ok_src:
            failing_sources.append(
                f"{src_key}(min_purge={min_purge_gap:.4f}s<=max_win={max_causal_window_s:.4f}s)"
            )
        per_source_metrics[src_key] = {
            "gap_train_val_s": gap_tv,
            "gap_val_test_s": gap_vt,
            "min_purge_gap_s": min_purge_gap,
            "max_causal_window_s": max_causal_window_s,
        }

    all_ok = len(failing_sources) == 0 and len(per_source_metrics) > 0
    return SanityCheckItem(
        check_id=check_id,
        category="Anti-Leakage & Split",
        description="Purge Gap 1% strictly exceeds max(window_1s, rolling_iat, seq_len) per source (INP-05)",
        status="PASS" if all_ok else "FAIL",
        data_origin=data_origin,
        details=(
            f"All {len(per_source_metrics)} sources satisfy min_purge_gap > max_causal_window ({per_source_metrics})"
            if all_ok
            else f"Purge gap violations: {failing_sources}"
        ),
        metrics={"per_source": per_source_metrics, "failing": failing_sources},
    )


def _resolve_default_num_classes(
    expected_profile: FeatureProfile,
    task_mode: Optional[Literal["binary", "multiclass"]] = None,
    num_classes: Optional[int] = None,
) -> int:
    """Resolve explicit expected num_classes strictly from contract (NEVER from max(y)+1)."""
    if num_classes is not None:
        if isinstance(num_classes, bool) or int(num_classes) < 2:
            raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}.")
        return int(num_classes)
    if task_mode == "multiclass":
        return 6 if expected_profile == "mock_10" else 5
    if task_mode == "binary":
        return 2
    # Default contract fallback when caller did not override task_mode:
    # 6 classes for legacy 0.1.0-mock multiclass, 2 (binary) for Schema 1.0.0 profiles.
    return 6 if expected_profile == "mock_10" else 2


_WIDTH_TO_PROFILE: Dict[int, FeatureProfile] = {
    23: "b2_baseline_a_23",
    22: "b2_baseline_b_22",
    18: "hcrl_frame_18",
    10: "mock_10",
}


def _build_external_report(
    items: List[SanityCheckItem],
    summaries: Dict[str, Any],
    artifact_paths: Dict[str, str],
) -> SanityCheckReport:
    """Build a SanityCheckReport from external validation checks."""
    fail_cnt = sum(1 for it in items if it.status == "FAIL")
    return SanityCheckReport(
        sanity_check_version=SANITY_CHECK_VERSION,
        executed_at_utc=datetime.now(timezone.utc).isoformat(),
        environment={"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__},
        overall_status="FAIL" if fail_cnt > 0 else "PASS",
        exit_code=1 if fail_cnt > 0 else 0,
        counts={
            "total": len(items),
            "PASS": sum(1 for it in items if it.status == "PASS"),
            "FAIL": fail_cnt,
            "SKIP": sum(1 for it in items if it.status == "SKIP"),
        },
        items=items,
        tensor_summaries=summaries,
        artifact_paths=artifact_paths,
    )


def _verify_external_npy_dir(
    path: Path,
    *,
    expected_profile: Optional[FeatureProfile] = None,
    task_mode: Optional[Literal["binary", "multiclass"]] = None,
    num_classes: Optional[int] = None,
    data_origin: str = "GROUP_C_C1_C2",
) -> SanityCheckReport:
    """Validate a Group C (C2) output directory containing X.npy and y.npy (optional report/meta JSON)."""
    items: List[SanityCheckItem] = []
    summaries: Dict[str, Any] = {}
    x_path = path / "X.npy"
    y_path = path / "y.npy"
    artifact_paths: Dict[str, str] = {"external_input": path.name}

    missing = [name for name, p in (("X.npy", x_path), ("y.npy", y_path)) if not p.is_file()]
    if missing:
        items.append(
            _fail_item(
                "EXT_NPY_PAIR_PRESENT",
                "External Pipeline Output",
                "External pipeline directory contains both X.npy and y.npy",
                f"Directory '{path.name}' is missing required files: {missing}.",
            )
        )
        return _build_external_report(items, summaries, artifact_paths)

    artifact_paths["x_npy"] = f"{path.name}/X.npy"
    artifact_paths["y_npy"] = f"{path.name}/y.npy"

    meta: Dict[str, Any] = {}
    for meta_name in ("report.json", "meta.json", "metadata.json"):
        candidate = path / meta_name
        if candidate.is_file():
            try:
                loaded_meta = json.loads(candidate.read_text(encoding="utf-8"))
                if not isinstance(loaded_meta, dict):
                    raise ValueError(f"{meta_name} root must be a JSON object.")
                meta = loaded_meta
                artifact_paths["metadata_json"] = f"{path.name}/{meta_name}"
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                items.append(
                    _fail_item(
                        "EXT_DIR_META_READABLE",
                        "External Pipeline Output",
                        "Optional directory metadata JSON parses cleanly",
                        f"Failed reading {meta_name}: {exc}",
                    )
                )
            break

    X_ext: Optional[np.ndarray] = None
    y_ext: Optional[np.ndarray] = None
    try:
        X_ext = np.load(x_path, allow_pickle=False)
        y_ext = np.load(y_path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - report unreadable .npy cleanly
        items.append(
            _fail_item(
                "EXT_NPY_READABLE",
                "External Pipeline Output",
                "External X.npy and y.npy load cleanly without pickle",
                f"Failed loading X.npy/y.npy from '{path.name}': {exc}",
            )
        )
        return _build_external_report(items, summaries, artifact_paths)

    active_profile: FeatureProfile = expected_profile or "b2_baseline_b_22"
    if expected_profile is None:
        meta_profile = meta.get("profile")
        if meta_profile is not None:
            if isinstance(meta_profile, str) and meta_profile in _WIDTH_TO_PROFILE.values():
                active_profile = meta_profile  # type: ignore[assignment]
            else:
                items.append(
                    _fail_item(
                        "EXT_METADATA_PROFILE",
                        "External Pipeline Output",
                        "Directory metadata profile matches a known A2 FeatureProfile",
                        f"Unrecognized metadata profile: {meta_profile!r}.",
                    )
                )
        elif X_ext.ndim in (2, 3) and int(X_ext.shape[-1]) in _WIDTH_TO_PROFILE:
            active_profile = _WIDTH_TO_PROFILE[int(X_ext.shape[-1])]

    effective_mode = task_mode
    if effective_mode is None and meta.get("label_mode") in ("binary", "multiclass"):
        effective_mode = meta["label_mode"]  # type: ignore[assignment]

    resolved_n_cls = _resolve_default_num_classes(
        active_profile, task_mode=effective_mode, num_classes=num_classes
    )
    if num_classes is None and task_mode is None:
        meta_cls = meta.get("num_classes")
        if isinstance(meta_cls, int) and not isinstance(meta_cls, bool) and meta_cls >= 2:
            resolved_n_cls = int(meta_cls)
        elif isinstance(meta.get("label_mapping"), dict):
            mapping = meta["label_mapping"].get("mapping")
            if isinstance(mapping, dict) and len(mapping) >= 2:
                resolved_n_cls = len(mapping)

    spec = get_feature_spec(active_profile)
    items.append(
        SanityCheckItem(
            check_id="EXT_INPUT_STAGE",
            category="External Pipeline Output",
            description="Detected Group C NPY tensor directory (X.npy + y.npy)",
            status="PASS",
            data_origin=data_origin,
            details=(
                f"Loaded {path.name}/X.npy shape={tuple(X_ext.shape)} dtype={X_ext.dtype} and "
                f"y.npy shape={tuple(y_ext.shape)} dtype={y_ext.dtype} for profile='{active_profile}' "
                f"(num_classes={resolved_n_cls})."
            ),
        )
    )
    if isinstance(meta.get("feature_order"), list):
        meta_order = list(meta["feature_order"])
        canonical_order = list(spec.feature_order)
        items.append(
            SanityCheckItem(
                check_id="EXT_METADATA_FEATURE_ORDER",
                category="Feature Order",
                description="Directory metadata feature_order matches target FeatureSpec",
                status="PASS" if meta_order == canonical_order else "FAIL",
                data_origin=data_origin,
                details=(
                    f"Metadata feature_order matches {active_profile} ({len(canonical_order)} cols)."
                    if meta_order == canonical_order
                    else f"Metadata feature_order mismatch against {active_profile}."
                ),
            )
        )
    items.append(
        verify_feature_order_integrity(
            spec,
            profile_name=active_profile,
            check_prefix="EXT_FEATURE_ORDER",
            data_origin=data_origin,
        )
    )
    items.extend(
        evaluate_tensor_sanity(
            X_ext,
            y_ext,
            expected_spec=spec,
            num_classes=resolved_n_cls,
            expected_batch_size=int(X_ext.shape[0]) if X_ext.ndim >= 2 else None,
            allow_sequence_3d=(X_ext.ndim == 3),
            expected_seq_len=int(X_ext.shape[1]) if X_ext.ndim == 3 else None,
            check_prefix="GROUP_C_OUTPUT",
            data_origin=data_origin,
            require_non_constant=True,
        )
    )
    summaries["external_features"] = {
        **compute_tensor_statistics(X_ext),
        "sha256": compute_array_sha256(X_ext),
    }
    label_summary: Dict[str, Any] = {
        **compute_tensor_statistics(y_ext),
        "sha256": compute_array_sha256(y_ext),
    }
    if y_ext.size > 0 and np.issubdtype(y_ext.dtype, np.integer):
        label_summary["unique_classes"] = [int(c) for c in np.unique(y_ext)]
    summaries["external_labels"] = label_summary
    return _build_external_report(items, summaries, artifact_paths)


def verify_external_tensor_source(
    input_path: Path,
    *,
    expected_profile: Optional[FeatureProfile] = None,
    task_mode: Optional[Literal["binary", "multiclass"]] = None,
    num_classes: Optional[int] = None,
    payload_encoding: Literal["auto", "hex", "decimal"] = "auto",
    data_origin: str = "GROUP_C_C1_C2",
) -> SanityCheckReport:
    """Validate an external Group C (C1/C2) output (.npz, .csv, .parquet, or X.npy+y.npy dir) for IR-07 / INP-08.

    Supports:
    - Group C (C2) output directories containing `X.npy` + `y.npy` (with optional `report.json`),
    - G2 extracted feature/tensor files (`.npz`, `.parquet`, or `.csv` with profile feature columns), and
    - G1 normalized CAN CSVs (C1/B1/B3 16-18 column format) adapted via `adapt_normalized_to_features`.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"External pipeline output not found: {path}")

    if path.is_dir():
        return _verify_external_npy_dir(
            path,
            expected_profile=expected_profile,
            task_mode=task_mode,
            num_classes=num_classes,
            data_origin=data_origin,
        )

    suffix = path.suffix.lower()
    if suffix == ".npz":
        prof: FeatureProfile = expected_profile or "b2_baseline_b_22"
        resolved_n_cls = _resolve_default_num_classes(
            prof, task_mode=task_mode, num_classes=num_classes
        )
        return verify_saved_npz_artifact(
            path,
            expected_profile=prof,
            require_metadata=False,
            default_num_classes=resolved_n_cls,
        )

    items: List[SanityCheckItem] = []
    summaries: Dict[str, Any] = {}
    df: Optional[pd.DataFrame] = None

    try:
        if suffix == ".csv":
            # Read with dtype=str & keep_default_na=False so G1 2-char hex tokens ("00", "08", "10")
            # and empty DLC padding ("") are preserved faithfully for both G1 and G2 paths.
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        elif suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            items.append(
                _fail_item(
                    "EXT_FORMAT_SUPPORTED",
                    "External Pipeline Output",
                    "External pipeline output has supported format (.npz, .csv, .parquet)",
                    f"Unsupported extension '{suffix}' for {path.name}.",
                )
            )
    except Exception as exc:  # noqa: BLE001 - report corrupted external file cleanly
        items.append(
            _fail_item(
                "EXT_FILE_READABLE",
                "External Pipeline Output",
                "External pipeline output file loads cleanly",
                f"Failed loading {path.name}: {exc}",
            )
        )
        df = None

    # Auto-resolve expected_profile if omitted: detect G2 (23/22/18/10) vs G1 normalized (hcrl_frame_18)
    # G1 normalized tables carry schema metadata columns beyond the 10 CAN feature columns shared with mock_10.
    g1_metadata_markers = (
        "flag_raw",
        "attack_type",
        "source_file",
        "source_line",
        "label_provenance",
        "segment_id",
    )
    active_profile: FeatureProfile = expected_profile or "b2_baseline_b_22"
    if expected_profile is None and df is not None and not df.empty:
        col_set = set(df.columns)
        if all(c in col_set for c in get_feature_spec("b2_baseline_a_23").feature_order):
            active_profile = "b2_baseline_a_23"
        elif all(c in col_set for c in get_feature_spec("b2_baseline_b_22").feature_order):
            active_profile = "b2_baseline_b_22"
        elif all(c in col_set for c in get_feature_spec("hcrl_frame_18").feature_order):
            active_profile = "hcrl_frame_18"
        elif all(c in col_set for c in ["can_id", "dlc", *(f"data_{i}" for i in range(8))]) and any(
            m in col_set for m in g1_metadata_markers
        ):
            active_profile = "hcrl_frame_18"
        elif all(c in col_set for c in get_feature_spec("mock_10").feature_order):
            active_profile = "mock_10"

    resolved_n_cls = _resolve_default_num_classes(
        active_profile, task_mode=task_mode, num_classes=num_classes
    )
    spec = get_feature_spec(active_profile)
    items.append(
        verify_feature_order_integrity(
            spec,
            profile_name=active_profile,
            check_prefix="EXT_FEATURE_ORDER",
            data_origin=data_origin,
        )
    )

    if df is not None:
        if df.empty:
            items.append(
                _fail_item(
                    "EXT_NONEMPTY_ROWS",
                    "Tensor Structure",
                    "External pipeline table contains rows",
                    "External table is empty (0 rows).",
                )
            )
        else:
            feature_cols = list(spec.feature_order)
            missing_g2 = [c for c in feature_cols if c not in df.columns]
            g1_core_cols = ["can_id", "dlc"] + [f"data_{i}" for i in range(8)]
            is_g1_normalized = bool(missing_g2) and all(c in df.columns for c in g1_core_cols)

            X_ext: Optional[np.ndarray] = None
            target_col_used: Optional[str] = (
                "attack_type"
                if (task_mode == "multiclass" and "attack_type" in df.columns)
                else (
                    "label"
                    if "label" in df.columns
                    else ("mapped_label" if "mapped_label" in df.columns else None)
                )
            )
            y_ext: Optional[np.ndarray] = None

            if not missing_g2:
                items.append(
                    SanityCheckItem(
                        check_id="EXT_INPUT_STAGE",
                        category="External Pipeline Output",
                        description="Detected G2 extracted feature/tensor table",
                        status="PASS",
                        data_origin=data_origin,
                        details=f"All {len(feature_cols)} features for {active_profile} present directly.",
                    )
                )
                feat_work = df[feature_cols].copy()
                if suffix == ".csv":
                    feat_work = feat_work.replace(r"(?i)^\s*(?:|na|nan|null|none)\s*$", np.nan, regex=True)
                feat_num = feat_work.apply(pd.to_numeric, errors="coerce")
                X_ext = feat_num.to_numpy(dtype=np.float32)
            elif is_g1_normalized:
                include_can_id = "can_id_int" in feature_cols
                include_temporal = "inter_arrival_time" in feature_cols
                try:
                    g1_work = df.copy()
                    if suffix == ".csv" and "timestamp" in g1_work.columns:
                        g1_work["timestamp"] = g1_work["timestamp"].replace(
                            r"(?i)^\s*(?:|na|nan|null|none)\s*$", np.nan, regex=True
                        )
                    g1_infer = g1_work.drop(
                        columns=[c for c in ("label", "attack_type", "flag_raw") if c in g1_work.columns]
                    )
                    validate_normalized_input_dataframe(
                        g1_infer,
                        require_label=False,
                        require_timestamp=include_temporal,
                    )
                    adapted, _ = adapt_normalized_to_features(
                        g1_infer,
                        include_can_id=include_can_id,
                        include_temporal=include_temporal,
                        payload_encoding=payload_encoding,
                    )
                    X_ext = adapted.features_df[feature_cols].to_numpy(dtype=np.float32)
                    items.append(
                        SanityCheckItem(
                            check_id="EXT_INPUT_STAGE",
                            category="External Pipeline Output",
                            description="Detected G1 normalized CSV (C1/B1/B3) and adapted to target FeatureSpec",
                            status="PASS",
                            data_origin=data_origin,
                            details=f"Adapted {len(X_ext)} G1 rows into profile '{active_profile}' ({len(feature_cols)} features).",
                        )
                    )
                except (SchemaValidationError, AdapterParseError, ValueError) as exc:
                    items.append(
                        _fail_item(
                            "EXT_G1_ADAPTATION",
                            "External Pipeline Output",
                            "G1 normalized CSV adapts cleanly into target FeatureSpec",
                            f"Failed adapting G1 CSV ({type(exc).__name__}): {exc}",
                        )
                    )
            else:
                items.append(
                    _fail_item(
                        "EXT_REQUIRED_FEATURES",
                        "Feature Order",
                        "All expected feature columns (or G1 16-18 normalized columns) exist in Group C output",
                        f"Missing required feature columns for {active_profile}: {missing_g2}",
                    )
                )

            if X_ext is not None:
                if target_col_used in ("label", "mapped_label"):
                    lbl_series = df[target_col_used]
                    if suffix == ".csv":
                        lbl_series = lbl_series.replace(r"(?i)^\s*(?:|na|nan|null|none)\s*$", np.nan, regex=True)
                    y_num = pd.to_numeric(lbl_series, errors="coerce")
                    if y_num.isna().any() or not np.isfinite(y_num.to_numpy(dtype=np.float64)).all() or (np.abs(y_num.to_numpy(dtype=np.float64) % 1.0) > 1e-9).any():
                        items.append(
                            _fail_item(
                                "EXT_LABEL_NUMERIC",
                                "Target Tensor",
                                "External label column parses cleanly to integers",
                                f"Column '{target_col_used}' contains non-numeric, fractional, or missing values.",
                            )
                        )
                    else:
                        y_ext = y_num.to_numpy(dtype=np.int64)
                elif target_col_used == "attack_type":
                    from src.a2_input_spec.label_mapping import InvalidLabelError, LabelMapper

                    try:
                        mapper = LabelMapper.for_hcrl(mode="multiclass")
                        y_ext = mapper.transform(df["attack_type"].tolist())
                        resolved_n_cls = mapper.num_classes
                    except InvalidLabelError as exc:
                        items.append(
                            _fail_item(
                                "EXT_LABEL_MAPPING",
                                "Target Tensor",
                                "External attack_type strings map cleanly to HCRL multiclass indices",
                                str(exc),
                            )
                        )

                items.extend(
                    evaluate_tensor_sanity(
                        X_ext,
                        y_ext,
                        expected_spec=spec,
                        num_classes=resolved_n_cls if y_ext is not None else None,
                        expected_batch_size=len(df),
                        check_prefix="GROUP_C_OUTPUT",
                        data_origin=data_origin,
                        require_non_constant=True,
                    )
                )
                leaked_cols = [
                    c
                    for c in df.columns
                    if c in set(EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS).union(FORBIDDEN_TARGET_NAMES)
                    and c not in ("label", "attack_type")
                ]
                if leaked_cols:
                    items.append(
                        SanityCheckItem(
                            check_id="GROUP_C_METADATA_SEPARATION",
                            category="Anti-Leakage & Split",
                            description="Notice if raw table still carries metadata columns alongside features",
                            status="PASS",
                            data_origin=data_origin,
                            details=f"Metadata columns excluded before building X_ext: {leaked_cols}",
                        )
                    )
                summaries["external_features"] = {
                    **compute_tensor_statistics(X_ext),
                    "sha256": compute_array_sha256(X_ext),
                }

    return _build_external_report(items, summaries, {"external_input": path.name})


def verify_feature_order_integrity(
    spec: FeatureSpec,
    *,
    profile_name: FeatureProfile,
    check_prefix: str = "FEATURE_ORDER",
    data_origin: str = "MOCK DATA",
) -> SanityCheckItem:
    """Verify exact FeatureSpec order, uniqueness, count, and anti-leakage boundaries."""
    canonical = get_feature_order(get_feature_spec(profile_name))
    actual = tuple(spec.feature_order)
    duplicates = len(actual) != len(set(actual))
    forbidden_overlap = sorted(
        set(actual).intersection(
            set(EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS).union(FORBIDDEN_TARGET_NAMES)
        )
    )
    ok = (not duplicates) and (actual == canonical) and (len(forbidden_overlap) == 0)
    details = (
        f"profile={profile_name}, n_features={len(actual)}, canonical_match=True, zero_leak_overlap=True"
        if ok
        else (
            f"profile={profile_name}, duplicates={duplicates}, canonical_match={actual == canonical}, "
            f"forbidden_overlap={forbidden_overlap}"
        )
    )
    return SanityCheckItem(
        check_id=f"{check_prefix}_INTEGRITY",
        category="Feature Order",
        description=f"Feature order matches canonical {profile_name} with zero duplicates/leakage",
        status="PASS" if ok else "FAIL",
        data_origin=data_origin,
        details=details,
        metrics={
            "profile": profile_name,
            "n_features": len(actual),
            "feature_order": list(actual),
        },
    )


def evaluate_tensor_sanity(
    X: Any,
    y: Any = None,
    *,
    expected_spec: FeatureSpec,
    num_classes: Optional[int] = None,
    expected_batch_size: Optional[int] = None,
    allow_single_1d: bool = False,
    allow_sequence_3d: bool = False,
    expected_seq_len: Optional[int] = None,
    expected_x_dtype: np.dtype = np.dtype(np.float32),
    expected_y_dtype: np.dtype = np.dtype(np.int64),
    check_prefix: str = "TENSOR",
    data_origin: str = "MOCK DATA",
    require_non_constant: bool = False,
) -> List[SanityCheckItem]:
    """Run granular structural and value sanity checks against an output tensor pair."""
    results: List[SanityCheckItem] = []

    # 1. Existence & ndarray type + non-empty
    if not isinstance(X, np.ndarray):
        results.append(
            SanityCheckItem(
                check_id=f"{check_prefix}_EXIST_NONEMPTY",
                category="Tensor Structure",
                description="Feature tensor exists as non-empty numpy.ndarray",
                status="FAIL",
                data_origin=data_origin,
                details=f"Expected numpy.ndarray, got {type(X).__name__}.",
            )
        )
        return results

    if X.size == 0:
        results.append(
            SanityCheckItem(
                check_id=f"{check_prefix}_EXIST_NONEMPTY",
                category="Tensor Structure",
                description="Feature tensor exists as non-empty numpy.ndarray",
                status="FAIL",
                data_origin=data_origin,
                details=f"Feature tensor is empty with shape={X.shape}.",
            )
        )
        return results

    stats = compute_tensor_statistics(X)
    results.append(
        SanityCheckItem(
            check_id=f"{check_prefix}_EXIST_NONEMPTY",
            category="Tensor Structure",
            description="Feature tensor exists and is non-empty",
            status="PASS",
            data_origin=data_origin,
            details=f"shape={X.shape}, size={X.size}",
            metrics={"shape": list(X.shape), "size": int(X.size)},
        )
    )

    # 2. Dtype check
    dtype_ok = X.dtype == np.dtype(expected_x_dtype)
    results.append(
        SanityCheckItem(
            check_id=f"{check_prefix}_DTYPE",
            category="Tensor Dtype",
            description=f"Feature tensor dtype matches {expected_x_dtype}",
            status="PASS" if dtype_ok else "FAIL",
            data_origin=data_origin,
            details=f"actual dtype={X.dtype}",
            metrics={"expected": str(expected_x_dtype), "actual": str(X.dtype)},
        )
    )

    # 3. Shape, feature dimension, batch size & rank contract (zero-copy when finite)
    is_numeric = bool(np.issubdtype(X.dtype, np.number))
    finite_ok = bool(stats["finite_ok"])
    try:
        if not is_numeric:
            raise TensorValidationError(
                f"Feature tensor dtype must be numeric, got {X.dtype}."
            )
        structural_arr = (
            X
            if finite_ok
            else np.where(np.isfinite(X), X, np.float32(0.0)).astype(X.dtype, copy=False)
        )
        validate_feature_tensor(
            structural_arr,
            expected_n_features=expected_spec.n_features,
            expected_dtype=X.dtype,
            allow_single_1d=allow_single_1d,
            allow_sequence_3d=allow_sequence_3d,
            expected_seq_len=expected_seq_len,
        )
        batch_ok = True
        batch_msg = ""
        if expected_batch_size is not None:
            actual_b = 1 if X.ndim == 1 else int(X.shape[0])
            if actual_b != expected_batch_size:
                batch_ok = False
                batch_msg = (
                    f"Sample count mismatch after preprocessing: expected {expected_batch_size}, got {actual_b}."
                )
        results.append(
            SanityCheckItem(
                check_id=f"{check_prefix}_SHAPE_FEATURE_DIM",
                category="Tensor Shape",
                description="Rank, batch size, and feature dimension match FeatureSpec",
                status="PASS" if batch_ok else "FAIL",
                data_origin=data_origin,
                details=(
                    f"shape={X.shape} matches n_features={expected_spec.n_features}"
                    if batch_ok
                    else batch_msg
                ),
                metrics={
                    "shape": list(X.shape),
                    "expected_n_features": expected_spec.n_features,
                    "expected_batch_size": expected_batch_size,
                },
            )
        )
    except TensorValidationError as exc:
        results.append(
            SanityCheckItem(
                check_id=f"{check_prefix}_SHAPE_FEATURE_DIM",
                category="Tensor Shape",
                description="Rank, batch size, and feature dimension match FeatureSpec",
                status="FAIL",
                data_origin=data_origin,
                details=str(exc),
                metrics={"shape": list(X.shape), "expected_n_features": expected_spec.n_features},
            )
        )

    # 4. Finiteness (NaN, +Inf, -Inf)
    results.append(
        SanityCheckItem(
            check_id=f"{check_prefix}_FINITE",
            category="Tensor Values",
            description="No NaN, +Inf, or -Inf values in feature tensor",
            status="PASS" if finite_ok else "FAIL",
            data_origin=data_origin,
            details=(
                f"nan={stats['nan_count']}, +inf={stats['posinf_count']}, -inf={stats['neginf_count']}"
            ),
            metrics={
                "nan_count": stats["nan_count"],
                "posinf_count": stats["posinf_count"],
                "neginf_count": stats["neginf_count"],
            },
        )
    )

    # 5. Optional non-collapse check (ensures preprocessing did not zero out all columns)
    if (
        require_non_constant
        and finite_ok
        and bool(np.issubdtype(X.dtype, np.number))
        and X.ndim >= 2
        and X.shape[0] > 1
    ):
        spread = float(np.max(X) - np.min(X))
        non_collapsed = spread > 0.0
        results.append(
            SanityCheckItem(
                check_id=f"{check_prefix}_NON_COLLAPSED",
                category="Tensor Values",
                description="Preprocessed tensor retains non-trivial numeric variance",
                status="PASS" if non_collapsed else "FAIL",
                data_origin=data_origin,
                details=f"global value span={spread:.4f}",
                metrics={"span": spread},
            )
        )

    # 6. Label / pair contract check if y provided
    if y is not None:
        if num_classes is None:
            raise ValueError("num_classes must be provided when checking label tensor y.")
        try:
            if not isinstance(y, np.ndarray) or y.dtype != np.dtype(expected_y_dtype):
                raise TensorValidationError(
                    f"Label tensor dtype mismatch: expected {expected_y_dtype}, "
                    f"got {getattr(y, 'dtype', type(y).__name__)}."
                )
            validate_label_tensor(
                y,
                num_classes=num_classes,
                expected_batch_size=X.shape[0] if X.ndim >= 2 else 1,
                expected_dtype=expected_y_dtype,
            )
            if isinstance(X, np.ndarray) and X.ndim in (2, 3) and dtype_ok and finite_ok:
                validate_tensor_pair(
                    X,
                    y,
                    expected_n_features=expected_spec.n_features,
                    num_classes=num_classes,
                    allow_sequence_3d=allow_sequence_3d and X.ndim == 3,
                    expected_seq_len=expected_seq_len if X.ndim == 3 else None,
                )
            y_stats = compute_tensor_statistics(y)
            y_stats["unique_classes"] = [int(c) for c in np.unique(y)]
            results.append(
                SanityCheckItem(
                    check_id=f"{check_prefix}_LABEL_PAIR",
                    category="Target Tensor",
                    description="Label tensor shape, int64 dtype, and class bounds match X",
                    status="PASS",
                    data_origin=data_origin,
                    details=f"y.shape={y.shape}, dtype={y.dtype}, classes={y_stats['unique_classes']}",
                    metrics=y_stats,
                )
            )
        except TensorValidationError as exc:
            results.append(
                SanityCheckItem(
                    check_id=f"{check_prefix}_LABEL_PAIR",
                    category="Target Tensor",
                    description="Label tensor shape, int64 dtype, and class bounds match X",
                    status="FAIL",
                    data_origin=data_origin,
                    details=str(exc),
                )
            )

    return results


def _make_synthetic_b1_stream(n_per_source: int = 36) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    configs = [
        ("DoS_dataset.csv", "0000", "dos", 8),
        ("Fuzzy_dataset.csv", "00df", "fuzzy", 5),
        ("normal_run_data.txt", "0350", "normal", 2),
    ]
    for fname, atk_cid, atk_name, atk_dlc in configs:
        for i in range(n_per_source):
            is_atk = (n_per_source // 4) <= i < (n_per_source // 2) and atk_name != "normal"
            dlc = atk_dlc if is_atk else 6
            row: Dict[str, Any] = {
                "timestamp": f"{1478198000.0 + i * 0.005:.6f}",
                "can_id": atk_cid if is_atk else "0316",
                "dlc": str(dlc),
                "flag_raw": "T" if is_atk else ("R" if fname != "normal_run_data.txt" else ""),
                "label": "1" if is_atk else "0",
                "attack_type": atk_name if is_atk else "normal",
                "source_file": fname,
                "source_line": str(i + 1),
                "label_provenance": (
                    "inferred_from_source" if fname == "normal_run_data.txt" else "observed_flag"
                ),
                "segment_id": "0",
            }
            for b in range(8):
                if b < dlc:
                    row[f"data_{b}"] = "fe" if is_atk else f"{(i + b) % 16:02x}"
                else:
                    row[f"data_{b}"] = ""
            rows.append(row)
    return pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS_18))


def _check_negative_rejection_probes(
    base_pipe: IDSPreprocessingPipeline,
    base_X: np.ndarray,
    base_y: np.ndarray,
    base_df: pd.DataFrame,
) -> List[SanityCheckItem]:
    """Verify invalid tensors & inputs are actively flagged as FAIL / rejected."""
    items: List[SanityCheckItem] = []
    spec = base_pipe.spec

    def _expect_fail_flag(check_id: str, desc: str, X_bad: Any, y_bad: Any = None, **kwargs: Any) -> None:
        sub = evaluate_tensor_sanity(
            X_bad,
            y_bad,
            expected_spec=spec,
            check_prefix="NEG_PROBE",
            data_origin="MOCK DATA",
            **kwargs,
        )
        failed = [s for s in sub if s.status == "FAIL"]
        items.append(
            SanityCheckItem(
                check_id=check_id,
                category="Invalid Input Probe",
                description=desc,
                status="PASS" if failed else "FAIL",
                data_origin="MOCK DATA",
                details=(
                    f"Detected FAIL as expected: {failed[0].details}"
                    if failed
                    else "Unexpectedly passed sanity check!"
                ),
                metrics={"failed_subchecks": [f.check_id for f in failed]},
            )
        )

    X_nan = base_X.copy()
    X_nan[0, 0] = np.nan
    _expect_fail_flag("NEG_TENSOR_NAN", "Sanity check flags NaN in feature tensor as FAIL", X_nan, base_y, num_classes=6)

    X_inf = base_X.copy()
    X_inf[0, 1] = np.inf
    X_inf[1, 1] = -np.inf
    _expect_fail_flag("NEG_TENSOR_INF", "Sanity check flags +Inf/-Inf in feature tensor as FAIL", X_inf, base_y, num_classes=6)

    _expect_fail_flag(
        "NEG_TENSOR_EMPTY",
        "Sanity check flags empty (0, 10) feature tensor as FAIL",
        np.empty((0, spec.n_features), dtype=np.float32),
    )

    _expect_fail_flag(
        "NEG_TENSOR_SHAPE",
        "Sanity check flags wrong feature count (B, 9) tensor as FAIL",
        base_X[:, :9].copy(),
    )

    _expect_fail_flag(
        "NEG_TENSOR_DTYPE",
        "Sanity check flags float64 feature tensor instead of float32 as FAIL",
        base_X.astype(np.float64),
        base_y,
        num_classes=6,
    )

    _expect_fail_flag(
        "NEG_LABEL_OOB",
        "Sanity check flags out-of-bounds label index as FAIL",
        base_X,
        np.full_like(base_y, 99),
        num_classes=6,
    )

    def _expect_exc(check_id: str, desc: str, fn: Any, exc_types: Tuple[type, ...]) -> None:
        try:
            fn()
            items.append(
                SanityCheckItem(
                    check_id=check_id,
                    category="Invalid Input Probe",
                    description=desc,
                    status="FAIL",
                    data_origin="MOCK DATA",
                    details="Expected rejection exception, but call succeeded.",
                )
            )
        except exc_types as exc:
            items.append(
                SanityCheckItem(
                    check_id=check_id,
                    category="Invalid Input Probe",
                    description=desc,
                    status="PASS",
                    data_origin="MOCK DATA",
                    details=f"Rejected as expected ({type(exc).__name__}): {exc}",
                )
            )

    clean_inf = base_df.drop(columns=["label", "timestamp", "record_id", "source_node"]).dropna().head(5)
    _expect_exc(
        "NEG_INPUT_MISSING_COL",
        "Pipeline rejects inference batch missing required feature column",
        lambda: base_pipe.transform_batch(clean_inf.drop(columns=["data_3"])),
        (SchemaValidationError,),
    )
    extra_df = clean_inf.copy()
    extra_df["unexpected_col"] = 1.0
    _expect_exc(
        "NEG_INPUT_EXTRA_COL",
        "Pipeline rejects inference batch with unexpected extra column",
        lambda: base_pipe.transform_batch(extra_df),
        (SchemaValidationError,),
    )
    swapped_cols = list(reversed(list(clean_inf.columns)))
    _expect_exc(
        "NEG_INPUT_STRICT_ORDER",
        "Pipeline rejects swapped feature order when strict_order=True",
        lambda: base_pipe.transform_batch(clean_inf[swapped_cols], strict_order=True),
        (SchemaValidationError,),
    )
    _expect_exc(
        "NEG_INPUT_LEAKED_LABEL",
        "Pipeline blocks leaked target 'label' in inference input",
        lambda: base_pipe.transform_batch(base_df.dropna().head(5)),
        (DataLeakageError,),
    )

    return items


def run_full_sanity_check_suite(
    *,
    repo_root: Optional[Path] = None,
    real_data_dir: Optional[Path] = None,
    b1_fixture_dir: Optional[Path] = None,
    c1_c2_output_path: Optional[Path] = None,
    c1_c2_profile: Optional[FeatureProfile] = None,
    c1_c2_task_mode: Optional[Literal["binary", "multiclass"]] = None,
    c1_c2_num_classes: Optional[int] = None,
    c1_c2_payload_encoding: Literal["auto", "hex", "decimal"] = "auto",
    save_artifacts_dir: Optional[Path] = None,
    save_logs_dir: Optional[Path] = None,
    seed: int = 42,
) -> SanityCheckReport:
    """Execute full Input Tensor Sanity Check across existing pipelines, fixtures, and probes."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    items: List[SanityCheckItem] = []
    tensor_summaries: Dict[str, Any] = {}
    artifact_paths: Dict[str, str] = {}

    try:
        import pytest as _pytest  # optional dev/test dependency
        pytest_ver = _pytest.__version__
    except ImportError:
        pytest_ver = "not_installed"

    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "pytest": pytest_ver,
    }

    # ------------------------------------------------------------------
    # 1. Existing MOCK pipeline artifacts & 0.1.0-mock end-to-end pipeline
    # ------------------------------------------------------------------
    mock_spec = get_default_feature_spec()
    mc_art = root / "artifacts" / "mock_multiclass_pipeline.joblib"
    bin_art = root / "artifacts" / "mock_binary_pipeline.joblib"

    if mc_art.is_file() and bin_art.is_file():
        loaded_mc = IDSPreprocessingPipeline.load(mc_art, expected_spec=mock_spec)
        loaded_bin = IDSPreprocessingPipeline.load(bin_art, expected_spec=mock_spec)
        mc_meta = loaded_mc.get_artifact_metadata()
        items.append(
            SanityCheckItem(
                check_id="MOCK_ARTIFACT_VERSION_COMPAT",
                category="Artifact Integrity",
                description="Existing mock_multiclass and mock_binary artifacts match 0.1.0-mock spec",
                status="PASS",
                data_origin="MOCK DATA",
                details=(
                    f"schema_version={mc_meta['schema_version']}, n_features={mc_meta['n_features']}, "
                    f"mc_classes={loaded_mc.label_mapper.num_classes}, bin_classes={loaded_bin.label_mapper.num_classes}"
                ),
                metrics={"feature_order": list(mc_meta["feature_order"])},
            )
        )
    else:
        loaded_mc = None
        items.append(
            SanityCheckItem(
                check_id="MOCK_ARTIFACT_VERSION_COMPAT",
                category="Artifact Integrity",
                description="Existing mock artifacts load & version check",
                status="SKIP",
                data_origin="MOCK DATA",
                details="Prebuilt mock .joblib artifacts not found under artifacts/.",
            )
        )

    raw_mock = generate_mock_can_dataset(
        n_samples=600,
        seed=seed,
        include_leakage_columns=True,
        inject_missing_count=6,
    )
    pipe_mock = IDSPreprocessingPipeline(
        spec=mock_spec,
        task_mode="multiclass",
        scaler_type="standard",
        missing_strategy="drop",
        duplicate_strategy="keep",
        random_state=seed,
    )
    splits_mock = pipe_mock.fit_transform_split(raw_mock)
    expected_total = len(raw_mock) - splits_mock.rows_dropped_missing
    actual_total = (
        splits_mock.X_train.shape[0] + splits_mock.X_val.shape[0] + splits_mock.X_test.shape[0]
    )
    row_conservation_ok = (splits_mock.rows_dropped_missing == 6) and (actual_total == expected_total)
    items.append(
        SanityCheckItem(
            check_id="MOCK_PIPELINE_ROW_CONSERVATION",
            category="Pipeline Consistency",
            description="Preprocessing drops only intentional missing rows and preserves sample totals",
            status="PASS" if row_conservation_ok else "FAIL",
            data_origin="MOCK DATA",
            details=(
                f"raw={len(raw_mock)}, dropped_missing={splits_mock.rows_dropped_missing}, "
                f"train+val+test={actual_total}"
            ),
            metrics={
                "raw_rows": len(raw_mock),
                "dropped_missing": splits_mock.rows_dropped_missing,
                "train_rows": int(splits_mock.X_train.shape[0]),
                "val_rows": int(splits_mock.X_val.shape[0]),
                "test_rows": int(splits_mock.X_test.shape[0]),
            },
        )
    )

    # Verify train-only scaler fitting & feature order integrity for 0.1.0-mock
    items.append(
        verify_feature_order_integrity(
            mock_spec,
            profile_name="mock_10",
            check_prefix="MOCK_0_1_0_FEATURE_ORDER",
            data_origin="MOCK DATA",
        )
    )
    assert_no_label_or_leakage_in_features(mock_spec.feature_order, spec=mock_spec)
    scaler_seen = int(np.asarray(getattr(pipe_mock._scaler, "n_samples_seen_", -1)).min())
    scaler_train_only = scaler_seen == int(splits_mock.X_train.shape[0])
    items.append(
        SanityCheckItem(
            check_id="MOCK_SCALER_TRAIN_ONLY",
            category="Anti-Leakage & Split",
            description="0.1.0-mock StandardScaler fits strictly on X_train without val/test leakage",
            status="PASS" if scaler_train_only else "FAIL",
            data_origin="MOCK DATA",
            details=f"n_samples_seen={scaler_seen}, expected_train_rows={splits_mock.X_train.shape[0]}",
            metrics={"scaler_seen": scaler_seen, "X_train_rows": int(splits_mock.X_train.shape[0])},
        )
    )

    for split_name, X_sp, y_sp in (
        ("TRAIN", splits_mock.X_train, splits_mock.y_train),
        ("VAL", splits_mock.X_val, splits_mock.y_val),
        ("TEST", splits_mock.X_test, splits_mock.y_test),
    ):
        items.extend(
            evaluate_tensor_sanity(
                X_sp,
                y_sp,
                expected_spec=mock_spec,
                num_classes=6,
                expected_batch_size=len(y_sp),
                check_prefix=f"MOCK_0_1_0_{split_name}",
                data_origin="MOCK DATA",
                require_non_constant=True,
            )
        )
        tensor_summaries[f"mock_0_1_0_{split_name.lower()}"] = {
            "data_origin": "MOCK DATA",
            "schema_version": SCHEMA_VERSION,
            "feature_order": list(FEATURE_ORDER),
            "X": {**compute_tensor_statistics(X_sp), "sha256": compute_array_sha256(X_sp)},
            "y": {**compute_tensor_statistics(y_sp), "sha256": compute_array_sha256(y_sp)},
        }

    # Verify column-order invariance and single vs batch inference equivalence
    clean_inf_df = raw_mock.drop(columns=["label", "timestamp", "record_id", "source_node"]).dropna().head(8)
    reversed_df = clean_inf_df[list(reversed(list(clean_inf_df.columns)))]
    X_canon = pipe_mock.transform_batch(clean_inf_df, strict_order=True)
    X_reordered = pipe_mock.transform_batch(reversed_df, strict_order=False)
    X_single_1d = pipe_mock.transform_single(clean_inf_df.iloc[[0]], squeeze_1d=True)
    X_single_2d = pipe_mock.transform_single(clean_inf_df.iloc[0].to_dict(), squeeze_1d=False)
    invariance_ok = (
        np.allclose(X_canon, X_reordered, atol=1e-6)
        and np.allclose(X_single_1d, X_canon[0], atol=1e-6)
        and np.allclose(X_single_2d[0], X_canon[0], atol=1e-6)
    )
    items.append(
        SanityCheckItem(
            check_id="MOCK_ORDER_INVARIANCE_SINGLE_BATCH",
            category="Pipeline Consistency",
            description="Column-shuffled inference, single 1D/2D inference, and batch inference produce identical tensors",
            status="PASS" if invariance_ok else "FAIL",
            data_origin="MOCK DATA",
            details=f"batch_shape={X_canon.shape}, single_1d={X_single_1d.shape}, single_2d={X_single_2d.shape}",
        )
    )
    items.extend(
        evaluate_tensor_sanity(
            X_single_1d,
            expected_spec=mock_spec,
            expected_batch_size=1,
            allow_single_1d=True,
            check_prefix="MOCK_SINGLE_1D",
            data_origin="MOCK DATA",
        )
    )

    # ------------------------------------------------------------------
    # 2. Schema 1.0.0 Integrated Pipelines (18 / 22 / 23 features) + 3D optional
    # ------------------------------------------------------------------
    synth_stream = _make_synthetic_b1_stream(n_per_source=36)
    v1_results: Dict[str, Any] = {}
    for profile_name, tmode in (
        ("hcrl_frame_18", "multiclass"),
        ("b2_baseline_a_23", "binary"),
        ("b2_baseline_b_22", "binary"),
    ):
        res_v1 = run_integrated_v1_pipeline(
            synth_stream,
            feature_profile=profile_name,  # type: ignore[arg-type]
            task_mode=tmode,  # type: ignore[arg-type]
            split_policy="purged_temporal",
            shared_tail_policy="exclude",
            payload_encoding="hex",
            random_state=seed,
        )
        v1_results[profile_name] = res_v1
        prof_spec = res_v1.pipeline.spec
        n_cls = res_v1.pipeline.label_mapper.num_classes
        tag = f"V1_{profile_name.upper()}"
        items.append(
            verify_feature_order_integrity(
                prof_spec,
                profile_name=profile_name,  # type: ignore[arg-type]
                check_prefix=f"{tag}_FEATURE_ORDER",
                data_origin="SYNTHETIC_B1_B2",
            )
        )
        items.extend(
            evaluate_tensor_sanity(
                res_v1.X_train,
                res_v1.y_train,
                expected_spec=prof_spec,
                num_classes=n_cls,
                expected_batch_size=len(res_v1.y_train),
                check_prefix=f"{tag}_TRAIN",
                data_origin="SYNTHETIC_B1_B2",
                require_non_constant=True,
            )
        )
        items.extend(
            evaluate_tensor_sanity(
                res_v1.X_test,
                res_v1.y_test,
                expected_spec=prof_spec,
                num_classes=n_cls,
                expected_batch_size=len(res_v1.y_test),
                check_prefix=f"{tag}_TEST",
                data_origin="SYNTHETIC_B1_B2",
            )
        )
        la = res_v1.leakage_audit
        overlap_zero = all(v == 0 for v in la.observation_identity_overlap_pairs.values())
        reset_ok = (la.window_boundary_reset_ok is True) if "inter_arrival_time" in prof_spec.feature_order else True
        audit_ok = (
            la.overall_status in {"PASS", "PASS_WITH_WARNINGS"}
            and bool(la.scaler_train_only_ok)
            and overlap_zero
            and (la.shared_tail_violations == 0)
            and (len(la.temporal_inversion_sources) == 0)
            and reset_ok
        )
        items.append(
            SanityCheckItem(
                check_id=f"{tag}_LEAKAGE_SCALER_AUDIT",
                category="Anti-Leakage & Split",
                description="Schema 1.0.0 train-only scaler fit, zero overlap, temporal order & window reset pass",
                status="PASS" if audit_ok else "FAIL",
                data_origin="SYNTHETIC_B1_B2",
                details=(
                    f"audit_status={la.overall_status}, "
                    f"scaler_train_only={la.scaler_train_only_ok}, "
                    f"overlap_zero={overlap_zero}, window_reset={la.window_boundary_reset_ok}, "
                    f"splits={res_v1.split_counts}"
                ),
            )
        )
        tensor_summaries[f"schema_v1_{profile_name}_train"] = {
            "data_origin": "SYNTHETIC_B1_B2",
            "schema_version": INTEGRATION_SCHEMA_VERSION,
            "feature_profile": profile_name,
            "feature_order": list(prof_spec.feature_order),
            "X": {**compute_tensor_statistics(res_v1.X_train), "sha256": compute_array_sha256(res_v1.X_train)},
            "y": {**compute_tensor_statistics(res_v1.y_train), "sha256": compute_array_sha256(res_v1.y_train)},
        }

    # Optional 3D Sequence Tensor check (L=4) WITH strict source/split/segment/timestamp boundary metadata
    res_b2b = v1_results["b2_baseline_b_22"]
    X_seq_3d, y_seq_3d = build_causal_3d_sequences(
        res_b2b.X_train,
        res_b2b.y_train,
        seq_len=4,
        num_classes=2,
        metadata_df=res_b2b.train_meta,
        gap_seconds=1.0,
        require_boundary_metadata=True,
    )
    n_unguarded = len(res_b2b.X_train) - 4 + 1
    assert res_b2b.train_meta is not None
    src_counts = [
        int((res_b2b.train_meta["source_file"] == src_name).sum())
        for src_name in res_b2b.train_meta["source_file"].unique()
    ]
    expected_bounded = sum(max(0, n_rows_src - 4 + 1) for n_rows_src in src_counts)
    expected_blocked = (len(src_counts) - 1) * (4 - 1)
    blocked_cross_boundary = n_unguarded - len(X_seq_3d)
    seq_boundary_ok = (len(X_seq_3d) == expected_bounded) and (blocked_cross_boundary == expected_blocked)
    items.append(
        SanityCheckItem(
            check_id="V1_OPTIONAL_3D_BOUNDARY_AUDIT",
            category="Sequence 3D Integrity",
            description="Causal 3D sequence builder blocks cross-source/cross-boundary windows using train_meta",
            status="PASS" if seq_boundary_ok else "FAIL",
            data_origin="SYNTHETIC_B1_B2",
            details=(
                f"valid_sequences={len(X_seq_3d)} (unguarded={n_unguarded}, cross_boundary_blocked={blocked_cross_boundary})"
            ),
            metrics={
                "valid_sequences": int(len(X_seq_3d)),
                "unguarded_windows": int(n_unguarded),
                "blocked_cross_boundary": int(blocked_cross_boundary),
            },
        )
    )
    items.extend(
        evaluate_tensor_sanity(
            X_seq_3d,
            y_seq_3d,
            expected_spec=res_b2b.pipeline.spec,
            num_classes=2,
            expected_batch_size=len(y_seq_3d),
            allow_sequence_3d=True,
            expected_seq_len=4,
            check_prefix="V1_OPTIONAL_3D_SEQ",
            data_origin="SYNTHETIC_B1_B2",
        )
    )
    tensor_summaries["schema_v1_optional_3d_seq"] = {
        "data_origin": "SYNTHETIC_B1_B2",
        "schema_version": INTEGRATION_SCHEMA_VERSION,
        "feature_profile": "b2_baseline_b_22",
        "seq_len": 4,
        "feature_order": list(res_b2b.pipeline.spec.feature_order),
        "X": {**compute_tensor_statistics(X_seq_3d), "sha256": compute_array_sha256(X_seq_3d)},
        "y": {**compute_tensor_statistics(y_seq_3d), "sha256": compute_array_sha256(y_seq_3d)},
    }

    # ------------------------------------------------------------------
    # 3. B1 Real Normalized Fixture (12 rows across 5 files; sibling repo OR bundled fixture)
    # ------------------------------------------------------------------
    sibling_fix_dir = (
        root.parent
        / "SGOD-P1-W02-B1"
        / "SGOD-P1-W02-B1"
        / "outputs"
        / "preprocess_fixture"
    )
    bundled_fix_dir = root / "tests" / "fixtures" / "b1_preprocess_fixture"
    if b1_fixture_dir is not None:
        b1_fix_dir = Path(b1_fixture_dir)
    elif sibling_fix_dir.is_dir():
        b1_fix_dir = sibling_fix_dir
    else:
        b1_fix_dir = bundled_fix_dir

    if b1_fix_dir.is_dir():
        fix_paths = sorted(b1_fix_dir.glob("*.normalized.csv"))
        fix_df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=True) for p in fix_paths], ignore_index=True)
        infer_fix_df = fix_df.drop(columns=[c for c in ("label", "attack_type", "flag_raw") if c in fix_df.columns])
        res_frame18 = v1_results["hcrl_frame_18"]
        X_fix_18 = res_frame18.pipeline.transform_normalized_batch(
            infer_fix_df, payload_encoding="hex"
        )
        y_fix_bin = pd.to_numeric(fix_df["label"], errors="raise").to_numpy(dtype=np.int64)
        items.extend(
            evaluate_tensor_sanity(
                X_fix_18,
                y_fix_bin,
                expected_spec=res_frame18.pipeline.spec,
                num_classes=2,
                expected_batch_size=len(fix_df),
                check_prefix="B1_FIXTURE_12ROWS_FRAME18",
                data_origin="B1_FIXTURE_12_ROWS",
                require_non_constant=True,
            )
        )
        tensor_summaries["b1_fixture_12rows_frame18"] = {
            "data_origin": "B1_FIXTURE_12_ROWS",
            "schema_version": INTEGRATION_SCHEMA_VERSION,
            "feature_profile": "hcrl_frame_18",
            "feature_order": list(res_frame18.pipeline.spec.feature_order),
            "source_files": [p.name for p in fix_paths],
            "X": {**compute_tensor_statistics(X_fix_18), "sha256": compute_array_sha256(X_fix_18)},
            "y_binary": {**compute_tensor_statistics(y_fix_bin), "sha256": compute_array_sha256(y_fix_bin)},
        }
    else:
        X_fix_18 = None
        y_fix_bin = None
        items.append(
            SanityCheckItem(
                check_id="B1_FIXTURE_12ROWS_FRAME18",
                category="B1 Normalized Fixture",
                description="Sanity check tensor derived from B1 12-row normalized fixture",
                status="SKIP",
                data_origin="B1_FIXTURE_12_ROWS",
                details=f"B1 fixture directory not found at '{_rel_display(b1_fix_dir, root)}'.",
            )
        )

    # ------------------------------------------------------------------
    # 4. Negative / Invalid Tensor Probes
    # ------------------------------------------------------------------
    items.extend(
        _check_negative_rejection_probes(
            pipe_mock, splits_mock.X_train, splits_mock.y_train, raw_mock
        )
    )

    # ------------------------------------------------------------------
    # 5. INP-05 Purge Gap 1% Quantitative Coverage & Group C (C1 -> C2) Check
    # ------------------------------------------------------------------
    hcrl_scale_df = pd.DataFrame(
        {
            "timestamp": np.concatenate(
                [np.linspace(1478198000.0, 1478198200.0, 120), np.linspace(1478199000.0, 1478199200.0, 120)]
            ),
            "source_file": ["DoS_dataset.csv"] * 120 + ["Fuzzy_dataset.csv"] * 120,
        }
    )
    hcrl_scale_splits = purged_temporal_split(
        hcrl_scale_df, train_frac=0.70, val_frac=0.15, test_frac=0.15, gap_frac=0.01, shared_tail_policy="exclude"
    )
    items.append(
        verify_purge_gap_coverage(
            hcrl_scale_df,
            hcrl_scale_splits,
            gap_seconds=1.0,
            iat_window=10,
            seq_len=4,
            check_id="V1_INP05_PURGE_GAP_COVERAGE",
            data_origin="SYNTHETIC_B1_B2",
        )
    )

    if c1_c2_output_path is not None:
        ext_rep = verify_external_tensor_source(
            Path(c1_c2_output_path),
            expected_profile=c1_c2_profile,
            task_mode=c1_c2_task_mode,
            num_classes=c1_c2_num_classes,
            payload_encoding=c1_c2_payload_encoding,
            data_origin="GROUP_C_C1_C2",
        )
        items.extend(ext_rep.items)
        tensor_summaries["group_c_c1_c2_output"] = ext_rep.tensor_summaries
    else:
        items.append(
            SanityCheckItem(
                check_id="GROUP_C_PIPELINE_OUTPUT_VALIDATION",
                category="Group C Pipeline (C1->C2)",
                description="Sanity check locked Group C (C1 c1_cleaner -> C2 v0.3.0 / c2_week2) output & IR-07 72 NaN/Inf check",
                status="SKIP",
                data_origin="GROUP_C_C1_C2",
                details=(
                    "Skipped: no Group C (C1->C2) locked output file or directory supplied (--c1-c2-output). "
                    "Awaits Group C 04/12 lock (INP-08 / IR-07 verification)."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 6. Full Real Raw HCRL Check -> Explicitly SKIP if 5 raw files absent
    # ------------------------------------------------------------------
    probe_dir = Path(real_data_dir) if real_data_dir else (root / "data")
    dir_exists = probe_dir.is_dir()
    present_raw = [f for f in REAL_HCRL_RAW_FILENAMES if (probe_dir / f).is_file()] if dir_exists else []
    probe_display = _rel_display(probe_dir, root)
    if len(present_raw) == len(REAL_HCRL_RAW_FILENAMES):
        items.append(
            SanityCheckItem(
                check_id="REAL_RAW_HCRL_FULL_FILES_CHECK",
                category="Real Data Validation",
                description="Full raw HCRL 5-file dataset presence check (17,558,347 raw / 17,558,346 valid rows)",
                status="PASS",
                data_origin="REAL_RAW_HCRL",
                details=f"All 5 raw HCRL files found under '{probe_display}'. Run Group C (C1->C2) + full streaming pipeline.",
            )
        )
    else:
        missing_raw = [f for f in REAL_HCRL_RAW_FILENAMES if f not in present_raw]
        dir_note = "directory present, " if dir_exists else "directory does not exist, "
        items.append(
            SanityCheckItem(
                check_id="REAL_RAW_HCRL_FULL_VALIDATION",
                category="Real Data Validation",
                description="End-to-end tensor validation on full raw HCRL dataset (17,558,347 raw / 17,558,346 valid rows)",
                status="SKIP",
                data_origin="REAL_RAW_HCRL",
                details=(
                    f"Skipped ({dir_note}{len(missing_raw)}/{len(REAL_HCRL_RAW_FILENAMES)} raw HCRL files missing under "
                    f"'{probe_display}': {missing_raw}). Awaits Group B/C raw delivery & Mentor (D1, D2)."
                ),
                metrics={"probe_dir": probe_display, "dir_exists": dir_exists, "missing_files": missing_raw},
            )
        )

    # ------------------------------------------------------------------
    # 7. Save dedicated versioned tensor artifacts (never overwriting v1.0 / mock_*_pipeline)
    # ------------------------------------------------------------------
    def _save_tensor_bundle(
        npz_path: Path,
        arrays: Dict[str, np.ndarray],
        extra_meta: Dict[str, Any],
    ) -> Tuple[Path, Path]:
        meta_path = npz_path.with_suffix(".meta.json")
        np.savez(npz_path, **arrays)
        payload = {
            **extra_meta,
            "array_keys": list(arrays.keys()),
            "shapes": {k: list(arr.shape) for k, arr in arrays.items()},
            "dtypes": {k: str(arr.dtype) for k, arr in arrays.items()},
            "array_sha256": {k: compute_array_sha256(arr) for k, arr in arrays.items()},
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return npz_path, meta_path

    executed_at = datetime.now(timezone.utc).isoformat()
    if save_artifacts_dir is not None:
        art_dir = Path(save_artifacts_dir)
        art_dir.mkdir(parents=True, exist_ok=True)

        # (a) Mock 0.1.0-mock tensor bundle
        mock_npz, mock_meta = _save_tensor_bundle(
            art_dir / "mock_0_1_0_multiclass_tensors.npz",
            {
                "X_train": splits_mock.X_train,
                "y_train": splits_mock.y_train,
                "X_val": splits_mock.X_val,
                "y_val": splits_mock.y_val,
                "X_test": splits_mock.X_test,
                "y_test": splits_mock.y_test,
            },
            {
                "artifact_version": SANITY_CHECK_VERSION,
                "schema_version": SCHEMA_VERSION,
                "feature_profile": "mock_10",
                "data_origin": "MOCK DATA",
                "created_at_utc": executed_at,
                "seed": seed,
                "feature_order": list(FEATURE_ORDER),
                "n_features": mock_spec.n_features,
                "task_mode": "multiclass",
                "num_classes": 6,
                "reference_pipeline_artifact": "./artifacts/mock_multiclass_pipeline.joblib",
            },
        )
        artifact_paths["mock_tensors_npz"] = _rel_display(mock_npz, root)
        artifact_paths["mock_tensors_meta"] = _rel_display(mock_meta, root)

        # (b) Synthetic Schema 1.0.0 B2 Baseline-B 22-feature tensor bundle (66 clean within-source 3D sequences)
        synth_npz, synth_meta = _save_tensor_bundle(
            art_dir / "schema_v1_synthetic_b2_baseline_b_22_tensors.npz",
            {
                "X_train": res_b2b.X_train,
                "y_train": res_b2b.y_train,
                "X_val": res_b2b.X_val,
                "y_val": res_b2b.y_val,
                "X_test": res_b2b.X_test,
                "y_test": res_b2b.y_test,
                "X_seq_3d": X_seq_3d,
                "y_seq_3d": y_seq_3d,
            },
            {
                "artifact_version": SANITY_CHECK_VERSION,
                "schema_version": INTEGRATION_SCHEMA_VERSION,
                "feature_profile": "b2_baseline_b_22",
                "data_origin": "SYNTHETIC_B1_B2",
                "created_at_utc": executed_at,
                "seed": seed,
                "feature_order": list(res_b2b.pipeline.spec.feature_order),
                "n_features": res_b2b.pipeline.spec.n_features,
                "task_mode": "binary",
                "num_classes": 2,
                "pending_decisions": list(res_b2b.pending_decisions),
            },
        )
        artifact_paths["synthetic_v1_tensors_npz"] = _rel_display(synth_npz, root)
        artifact_paths["synthetic_v1_tensors_meta"] = _rel_display(synth_meta, root)

        # (c) B1 12-row fixture tensor bundle if present
        if X_fix_18 is not None and y_fix_bin is not None:
            fix_npz, fix_meta = _save_tensor_bundle(
                art_dir / "b1_fixture_12rows_hcrl_frame_18_tensors.npz",
                {"X_frame_18": X_fix_18, "y_binary": y_fix_bin},
                {
                    "artifact_version": SANITY_CHECK_VERSION,
                    "schema_version": INTEGRATION_SCHEMA_VERSION,
                    "feature_profile": "hcrl_frame_18",
                    "data_origin": "B1_FIXTURE_12_ROWS",
                    "created_at_utc": executed_at,
                    "seed": seed,
                    "feature_order": list(v1_results["hcrl_frame_18"].pipeline.spec.feature_order),
                    "n_features": 18,
                    "task_mode": "binary",
                    "num_classes": 2,
                    "row_count": int(X_fix_18.shape[0]),
                    "note": "Normalized 12-row B1 fixture ONLY; NOT full 17,558,347-row raw HCRL.",
                },
            )
            artifact_paths["b1_fixture_tensors_npz"] = _rel_display(fix_npz, root)
            artifact_paths["b1_fixture_tensors_meta"] = _rel_display(fix_meta, root)

    pass_count = sum(1 for it in items if it.status == "PASS")
    fail_count = sum(1 for it in items if it.status == "FAIL")
    skip_count = sum(1 for it in items if it.status == "SKIP")
    overall_status: Literal["PASS", "FAIL"] = "FAIL" if fail_count > 0 else "PASS"
    exit_code = 1 if fail_count > 0 else 0

    report = SanityCheckReport(
        sanity_check_version=SANITY_CHECK_VERSION,
        executed_at_utc=executed_at,
        environment=env_info,
        overall_status=overall_status,
        exit_code=exit_code,
        counts={
            "total": len(items),
            "PASS": pass_count,
            "FAIL": fail_count,
            "SKIP": skip_count,
        },
        items=items,
        tensor_summaries=tensor_summaries,
        artifact_paths=artifact_paths,
        limitations=[
            "Full raw HCRL dataset (17,558,347 raw rows = 17,558,346 valid + 1 malformed line 988,872 in normal_run_data.txt) is absent; real full-data check is SKIP.",
            "Group C (C1 c1_cleaner -> C2 v0.3.0 / c2_week2) locked pipeline output awaits 04/12 milestone (INP-08 / IR-07 72 NaN/Inf check).",
            "DEC-002 default exclude removes 4 x 891,068 = 3,564,272 shared-tail rows (13,994,074 valid remaining), with alternatives deduplicate (1x 891,068) and isolate.",
            "0.1.0-mock checks run on controlled synthetic CAN frames (`MOCK DATA`).",
            "Causal 3D sequences validated strictly within source_file/split/segment/gap boundaries (66 valid windows from SYNTHETIC_B1_B2).",
            "Pending Group/Mentor decisions (DEC-002..DEC-005, DEC-007..DEC-009 [DEC-006=N/A], D1..D7, REQ-01 thresholds) remain OPEN / PENDING REVIEW.",
        ],
    )

    if save_logs_dir is not None:
        log_dir = Path(save_logs_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        summary_path = log_dir / "sanity_check_summary.json"
        log_path = log_dir / "sanity_check_run.log"
        artifact_paths["summary_json"] = _rel_display(summary_path, root)
        artifact_paths["run_log"] = _rel_display(log_path, root)
        log_path.write_text(format_sanity_report_text(report), encoding="utf-8")
        summary_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report


def _fail_item(check_id: str, category: str, description: str, details: str) -> SanityCheckItem:
    return SanityCheckItem(
        check_id=check_id,
        category=category,
        description=description,
        status="FAIL",
        data_origin="ARTIFACT",
        details=details,
    )


def verify_saved_npz_artifact(
    npz_path: Path,
    expected_profile: str = "mock_10",
    *,
    require_metadata: bool = True,
    default_num_classes: Optional[int] = None,
) -> SanityCheckReport:
    """Independently load saved .npz + .meta.json and verify contract, schema, order, and SHA-256."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved tensor artifact not found: {path}")
    spec = get_feature_spec(expected_profile)  # type: ignore[arg-type]
    fallback_n_cls = _resolve_default_num_classes(
        expected_profile,  # type: ignore[arg-type]
        num_classes=default_num_classes,
    )
    items: List[SanityCheckItem] = []
    summaries: Dict[str, Any] = {}
    meta_path = path.with_suffix(".meta.json")
    artifact_paths: Dict[str, str] = {"verified_npz": str(path), "sidecar_meta": str(meta_path)}

    meta: Optional[Dict[str, Any]] = None
    if meta_path.is_file():
        try:
            loaded_json = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(loaded_json, dict):
                raise ValueError("Sidecar metadata JSON root must be an object.")
            meta = loaded_json
            items.append(
                SanityCheckItem(
                    check_id="NPZ_META_READABLE",
                    category="Artifact Metadata",
                    description="Sidecar .meta.json exists and parses cleanly",
                    status="PASS",
                    data_origin="ARTIFACT",
                    details=f"loaded keys={sorted(meta.keys())}",
                )
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            items.append(
                _fail_item(
                    "NPZ_META_READABLE",
                    "Artifact Metadata",
                    "Sidecar .meta.json exists and parses cleanly",
                    f"Corrupted or unreadable metadata JSON: {exc}",
                )
            )
    elif require_metadata:
        items.append(
            _fail_item(
                "NPZ_META_READABLE",
                "Artifact Metadata",
                "Sidecar .meta.json exists and parses cleanly",
                f"Required sidecar metadata not found: {meta_path}",
            )
        )

    if meta is not None:
        sv = meta.get("schema_version")
        items.append(
            SanityCheckItem(
                check_id="NPZ_META_SCHEMA_VERSION",
                category="Artifact Metadata",
                description="Metadata schema_version matches expected profile spec",
                status="PASS" if sv == spec.schema_version else "FAIL",
                data_origin="ARTIFACT",
                details=f"expected={spec.schema_version}, actual={sv!r}",
            )
        )
        origin = str(meta.get("data_origin", ""))
        items.append(
            SanityCheckItem(
                check_id="NPZ_META_DATA_ORIGIN",
                category="Artifact Metadata",
                description="Metadata declares valid data_origin",
                status="PASS" if origin in ALLOWED_DATA_ORIGINS else "FAIL",
                data_origin="ARTIFACT",
                details=f"data_origin={origin!r}",
            )
        )
        meta_fo = meta.get("feature_order")
        meta_nf = meta.get("n_features")
        fo_ok = (meta_fo == list(spec.feature_order)) and (meta_nf == spec.n_features)
        items.append(
            SanityCheckItem(
                check_id="NPZ_META_FEATURE_ORDER",
                category="Feature Order",
                description="Metadata feature_order & n_features exactly match profile FeatureSpec",
                status="PASS" if fo_ok else "FAIL",
                data_origin="ARTIFACT",
                details=(
                    f"expected_n={spec.n_features}, actual_n={meta_nf}, order_match={meta_fo == list(spec.feature_order)}"
                ),
            )
        )

    try:
        with np.load(path, allow_pickle=False) as data:
            file_keys = list(data.files)
            x_keys = [k for k in file_keys if k.startswith("X")]
            if not x_keys:
                items.append(
                    _fail_item(
                        "NPZ_KEYS_PRESENT",
                        "Artifact Structure",
                        "NPZ bundle contains non-empty feature arrays (X*)",
                        f"No 'X*' tensor keys found inside NPZ; actual keys={file_keys}",
                    )
                )
            else:
                items.append(
                    SanityCheckItem(
                        check_id="NPZ_KEYS_PRESENT",
                        category="Artifact Structure",
                        description="NPZ bundle contains feature tensor key(s)",
                        status="PASS",
                        data_origin="ARTIFACT",
                        details=f"keys={file_keys}",
                    )
                )

            expected_shapes = meta.get("shapes", {}) if isinstance(meta, dict) else {}
            expected_dtypes = meta.get("dtypes", {}) if isinstance(meta, dict) else {}
            expected_hashes = meta.get("array_sha256", {}) if isinstance(meta, dict) else {}
            expected_meta_keys: List[str] = []
            if isinstance(meta, dict):
                raw_keys = meta.get("array_keys")
                if isinstance(raw_keys, list):
                    expected_meta_keys.extend(str(k) for k in raw_keys)
                if isinstance(expected_shapes, dict):
                    for k in expected_shapes:
                        if str(k) not in expected_meta_keys:
                            expected_meta_keys.append(str(k))

            for mkey in expected_meta_keys:
                if mkey not in file_keys:
                    items.append(
                        _fail_item(
                            f"NPZ_META_MISSING_KEY_{mkey.upper()}",
                            "Artifact Metadata",
                            f"Expected key '{mkey}' declared in metadata exists in NPZ archive",
                            f"Missing key '{mkey}' declared by sidecar metadata; actual NPZ keys={file_keys}",
                        )
                    )

            for key in file_keys:
                arr = data[key]
                if isinstance(expected_shapes, dict) and key in expected_shapes:
                    sh_ok = list(arr.shape) == list(expected_shapes[key])
                    items.append(
                        SanityCheckItem(
                            check_id=f"NPZ_META_SHAPE_{key.upper()}",
                            category="Artifact Metadata",
                            description=f"Array '{key}' shape matches metadata",
                            status="PASS" if sh_ok else "FAIL",
                            data_origin="ARTIFACT",
                            details=f"expected={expected_shapes[key]}, actual={list(arr.shape)}",
                        )
                    )
                if isinstance(expected_dtypes, dict) and key in expected_dtypes:
                    dt_ok = str(arr.dtype) == str(expected_dtypes[key])
                    items.append(
                        SanityCheckItem(
                            check_id=f"NPZ_META_DTYPE_{key.upper()}",
                            category="Artifact Metadata",
                            description=f"Array '{key}' dtype matches metadata",
                            status="PASS" if dt_ok else "FAIL",
                            data_origin="ARTIFACT",
                            details=f"expected={expected_dtypes[key]}, actual={arr.dtype}",
                        )
                    )
                if isinstance(expected_hashes, dict) and key in expected_hashes:
                    actual_hash = compute_array_sha256(arr)
                    hash_ok = actual_hash == expected_hashes[key]
                    items.append(
                        SanityCheckItem(
                            check_id=f"NPZ_SHA256_{key.upper()}",
                            category="Artifact Integrity",
                            description=f"Array '{key}' SHA-256 matches metadata (tamper check)",
                            status="PASS" if hash_ok else "FAIL",
                            data_origin="ARTIFACT",
                            details=(
                                f"sha256={actual_hash[:16]}... match=True"
                                if hash_ok
                                else f"expected={str(expected_hashes[key])[:16]}..., actual={actual_hash[:16]}..."
                            ),
                        )
                    )

            for xk in x_keys:
                candidate_yk = "y" + xk[1:]
                if candidate_yk in file_keys:
                    yk: Optional[str] = candidate_yk
                elif len(x_keys) == 1:
                    y_candidates = [k for k in file_keys if k.startswith("y")]
                    yk = y_candidates[0] if len(y_candidates) == 1 else None
                else:
                    yk = None

                if yk is None and xk in ("X_train", "X_val", "X_test", "X_seq_3d"):
                    items.append(
                        _fail_item(
                            f"NPZ_PAIR_{xk.upper()}",
                            "Artifact Structure",
                            f"Paired label array '{candidate_yk}' exists for '{xk}'",
                            f"Missing required paired label key '{candidate_yk}' in NPZ keys={file_keys}",
                        )
                    )

                X_arr = data[xk]
                y_arr = data[yk] if yk else None
                n_cls: Optional[int] = None
                if y_arr is not None:
                    if isinstance(meta, dict) and "num_classes" in meta:
                        raw_n_cls = meta["num_classes"]
                        if isinstance(raw_n_cls, int) and not isinstance(raw_n_cls, bool) and raw_n_cls >= 2:
                            n_cls = raw_n_cls
                        else:
                            items.append(
                                _fail_item(
                                    f"NPZ_NUM_CLASSES_{xk.upper()}",
                                    "Artifact Metadata",
                                    "Metadata num_classes is a valid integer >= 2",
                                    f"Invalid metadata num_classes={raw_n_cls!r} for '{xk}'.",
                                )
                            )
                            n_cls = 2
                    elif isinstance(meta, dict) and meta.get("task_mode") == "binary":
                        n_cls = 2
                    elif isinstance(meta, dict) and meta.get("task_mode") == "multiclass":
                        n_cls = 6 if expected_profile == "mock_10" else 5
                    elif isinstance(meta, dict) and isinstance(meta.get("label_mapping"), dict):
                        n_cls = len(meta["label_mapping"])
                    elif (not require_metadata) or (default_num_classes is not None):
                        n_cls = fallback_n_cls
                    else:
                        items.append(
                            _fail_item(
                                f"NPZ_NUM_CLASSES_{xk.upper()}",
                                "Artifact Metadata",
                                "Metadata specifies explicit num_classes for label validation",
                                "Cannot verify label bounds without explicit num_classes in metadata.",
                            )
                        )
                        n_cls = fallback_n_cls

                is_3d = X_arr.ndim == 3
                items.extend(
                    evaluate_tensor_sanity(
                        X_arr,
                        y_arr,
                        expected_spec=spec,
                        num_classes=n_cls,
                        allow_sequence_3d=is_3d,
                        expected_seq_len=X_arr.shape[1] if is_3d else None,
                        check_prefix=f"NPZ_{xk.upper()}",
                        data_origin="ARTIFACT",
                    )
                )
                summaries[xk] = {**compute_tensor_statistics(X_arr), "sha256": compute_array_sha256(X_arr)}
    except (zipfile.BadZipFile, EOFError, OSError, ValueError, RuntimeError) as exc:
        items.append(
            _fail_item(
                "NPZ_FILE_READABLE",
                "Artifact Integrity",
                "NPZ archive opens and loads without corruption",
                f"Failed reading NPZ archive ({type(exc).__name__}): {exc}",
            )
        )

    fail_cnt = sum(1 for it in items if it.status == "FAIL")
    return SanityCheckReport(
        sanity_check_version=SANITY_CHECK_VERSION,
        executed_at_utc=datetime.now(timezone.utc).isoformat(),
        environment={"python": sys.version.split()[0], "numpy": np.__version__},
        overall_status="FAIL" if fail_cnt > 0 else "PASS",
        exit_code=1 if fail_cnt > 0 else 0,
        counts={
            "total": len(items),
            "PASS": sum(1 for it in items if it.status == "PASS"),
            "FAIL": fail_cnt,
            "SKIP": sum(1 for it in items if it.status == "SKIP"),
        },
        items=items,
        tensor_summaries=summaries,
        artifact_paths=artifact_paths,
    )


def run_reproducibility_check(
    *,
    repo_root: Optional[Path] = None,
    real_data_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Sanity Check twice with identical seed/config and verify deterministic reproducibility."""
    rep_a = run_full_sanity_check_suite(
        repo_root=repo_root,
        real_data_dir=real_data_dir,
        save_artifacts_dir=None,
        save_logs_dir=None,
        seed=seed,
    )
    rep_b = run_full_sanity_check_suite(
        repo_root=repo_root,
        real_data_dir=real_data_dir,
        save_artifacts_dir=None,
        save_logs_dir=None,
        seed=seed,
    )

    counts_match = rep_a.counts == rep_b.counts
    ids_match = [(i.check_id, i.status) for i in rep_a.items] == [
        (i.check_id, i.status) for i in rep_b.items
    ]
    summaries_match = rep_a.tensor_summaries == rep_b.tensor_summaries
    reproducible = counts_match and ids_match and summaries_match and (rep_a.exit_code == 0)

    diffs: List[str] = []
    if not counts_match:
        diffs.append(f"counts: {rep_a.counts} != {rep_b.counts}")
    if not ids_match:
        diffs.append("check item sequence or statuses differ")
    if not summaries_match:
        for key in sorted(set(rep_a.tensor_summaries) | set(rep_b.tensor_summaries)):
            if rep_a.tensor_summaries.get(key) != rep_b.tensor_summaries.get(key):
                diffs.append(f"tensor_summary mismatch at '{key}'")

    return {
        "sanity_check_version": SANITY_CHECK_VERSION,
        "seed": seed,
        "reproducible": reproducible,
        "run_a_executed_at_utc": rep_a.executed_at_utc,
        "run_b_executed_at_utc": rep_b.executed_at_utc,
        "counts_run_a": rep_a.counts,
        "counts_run_b": rep_b.counts,
        "counts_match": counts_match,
        "check_ids_and_statuses_match": ids_match,
        "tensor_summaries_and_sha256_match": summaries_match,
        "dynamic_metadata_excluded_from_byte_comparison": ["executed_at_utc", "created_at_utc"],
        "compared_tensor_keys": sorted(rep_a.tensor_summaries.keys()),
        "differences": diffs,
    }


def format_sanity_report_text(report: SanityCheckReport) -> str:
    """Format a SanityCheckReport into a clean terminal/log audit report."""
    lines = [
        "=======================================================================",
        f"SGOD A2 - INPUT TENSOR SANITY CHECK ({report.sanity_check_version})",
        f"Executed UTC : {report.executed_at_utc}",
        f"Environment  : Python {report.environment.get('python')} | "
        f"numpy {report.environment.get('numpy')} | pandas {report.environment.get('pandas')} | "
        f"sklearn {report.environment.get('scikit_learn')}",
        f"Summary      : PASS={report.counts['PASS']} | FAIL={report.counts['FAIL']} | "
        f"SKIP={report.counts['SKIP']} (Total={report.counts['total']})",
        f"Overall      : {report.overall_status} (exit_code={report.exit_code})",
        "-----------------------------------------------------------------------",
    ]
    for it in report.items:
        lines.append(f"[{it.status:<4}] {it.check_id} ({it.data_origin}) - {it.details}")
    lines.append("-----------------------------------------------------------------------")
    if report.artifact_paths:
        lines.append("Versioned Artifacts & Logs:")
        for k, v in report.artifact_paths.items():
            lines.append(f"  - {k}: {v}")
    lines.append("Limitations:")
    for lim in report.limitations:
        lines.append(f"  * {lim}")
    lines.append("=======================================================================")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    _rep = run_full_sanity_check_suite()
    print(format_sanity_report_text(_rep), end="")
    raise SystemExit(_rep.exit_code)
