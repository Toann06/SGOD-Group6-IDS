"""End-to-end, leakage-free IDS preprocessing pipeline with versioned artifacts.

Key anti-leakage guarantees:
1. Target label and leakage columns (timestamp, record_id, source_node) are
   explicitly blocked from entering the feature matrix.
2. Train / Validation / Test split occurs BEFORE fitting any scaler or imputer.
   (Correcting the pre-split normalization/upsampling risk noted in R01 Alg. 1 p.27-28.)
3. Training and inference enforce the exact canonical `FEATURE_ORDER` regardless of
   CSV column order or dictionary key order.
4. Saved artifacts record `schema_version` and `feature_order` and validate
   compatibility at load/inference time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.a2_input_spec.adapter import (
    AdaptedBatch,
    AdapterReport,
    PayloadEncodingMode,
    WithinDlcMissingPolicy,
    adapt_normalized_to_features,
    stream_normalized_csv,
)
from src.a2_input_spec.feature_config import (
    FEATURE_ORDER,
    HCRL_SHARED_TAIL_SOURCES,
    HCRL_SHARED_TAIL_TS_END,
    HCRL_SHARED_TAIL_TS_START,
    FeatureProfile,
    FeatureSpec,
    get_default_feature_spec,
    get_feature_spec,
)
from src.a2_input_spec.label_mapping import LabelMapper, TaskMode
from src.a2_input_spec.leakage_audit import LeakageAuditReport, audit_pipeline_leakage
from src.a2_input_spec.schema import (
    ValidationReport,
    align_dataframe_to_feature_order,
    assert_no_label_or_leakage_in_features,
    dict_samples_to_dataframe,
    validate_dataframe_schema,
    validate_normalized_input_dataframe,
)
from src.a2_input_spec.tensor_validation import validate_feature_tensor, validate_tensor_pair

ScalerType = Literal["standard", "minmax"]
MissingStrategy = Literal["drop", "median"]
DuplicateStrategy = Literal["keep", "drop"]


class ArtifactCompatibilityError(ValueError):
    """Raised when a loaded preprocessing artifact mismatches current schema/config."""


@dataclass
class SplitDatasets:
    """Container for split, preprocessed, and validated model-ready tensors."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    validation_report: ValidationReport
    rows_dropped_missing: int = 0
    rows_dropped_duplicates: int = 0


class IDSPreprocessingPipeline:
    """Reproducible, leak-free preprocessing pipeline for SGOD IDS."""

    def __init__(
        self,
        spec: Optional[FeatureSpec] = None,
        task_mode: TaskMode = "multiclass",
        label_mapper: Optional[LabelMapper] = None,
        scaler_type: ScalerType = "standard",
        missing_strategy: MissingStrategy = "drop",
        duplicate_strategy: DuplicateStrategy = "keep",
        random_state: int = 42,
    ) -> None:
        self.spec: FeatureSpec = spec or get_default_feature_spec()
        self.task_mode: TaskMode = task_mode
        self.label_mapper: LabelMapper = label_mapper or LabelMapper.create_default(
            mode=task_mode,
            known_attack_labels=tuple(
                lbl
                for lbl in self.spec.default_multiclass_labels
                if lbl not in self.spec.default_benign_labels
            ),
            benign_labels=self.spec.default_benign_labels,
        )
        if scaler_type not in ("standard", "minmax"):
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'.")
        if missing_strategy not in ("drop", "median"):
            raise ValueError(f"Unsupported missing_strategy '{missing_strategy}'.")
        if duplicate_strategy not in ("keep", "drop"):
            raise ValueError(f"Unsupported duplicate_strategy '{duplicate_strategy}'.")

        self.scaler_type: ScalerType = scaler_type
        self.missing_strategy: MissingStrategy = missing_strategy
        self.duplicate_strategy: DuplicateStrategy = duplicate_strategy
        self.random_state: int = random_state

        self._imputer: Optional[SimpleImputer] = None
        self._scaler: Union[StandardScaler, MinMaxScaler, None] = None
        self.is_fitted: bool = False
        self.fitted_at_utc: Optional[str] = None

    def _new_scaler(self) -> Union[StandardScaler, MinMaxScaler]:
        return StandardScaler() if self.scaler_type == "standard" else MinMaxScaler()

    def _clean_dataframe(
        self,
        df: pd.DataFrame,
        require_label: bool,
        strict_order: bool = False,
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], ValidationReport, int, int]:
        report = validate_dataframe_schema(
            df,
            spec=self.spec,
            require_label=require_label,
            strict_feature_order=strict_order,
            allow_extra_columns=False,
            allow_missing_values=True,
            check_ranges=True,
        )

        # Build working copy containing ONLY canonical feature order (+ label if training)
        feature_cols = list(self.spec.feature_order)
        assert_no_label_or_leakage_in_features(feature_cols, spec=self.spec)

        work = df[feature_cols].copy()
        for col in feature_cols:
            work[col] = pd.to_numeric(work[col], errors="raise")

        y_arr: Optional[np.ndarray] = None
        if require_label:
            y_arr = self.label_mapper.transform(df[self.spec.label_column].tolist())

        # Missing value handling
        rows_dropped_missing = 0
        if self.missing_strategy == "drop":
            valid_mask = ~work.isna().any(axis=1)
            rows_dropped_missing = int((~valid_mask).sum())
            if rows_dropped_missing > 0:
                work = work.loc[valid_mask].reset_index(drop=True)
                if y_arr is not None:
                    y_arr = y_arr[valid_mask.to_numpy()]

        if len(work) == 0:
            raise ValueError("All rows were dropped during missing-value cleaning.")

        # Duplicate handling (note: default 'keep' for CAN frames; configurable)
        rows_dropped_dup = 0
        if self.duplicate_strategy == "drop":
            dup_mask = work.duplicated(subset=feature_cols, keep="first")
            rows_dropped_dup = int(dup_mask.sum())
            if rows_dropped_dup > 0:
                keep_idx = (~dup_mask).to_numpy()
                work = work.loc[keep_idx].reset_index(drop=True)
                if y_arr is not None:
                    y_arr = y_arr[keep_idx]

        return work, y_arr, report, rows_dropped_missing, rows_dropped_dup

    def fit_transform_split(
        self,
        df: pd.DataFrame,
        val_size: float = 0.15,
        test_size: float = 0.15,
        strict_order: bool = False,
    ) -> SplitDatasets:
        """Validate, clean, stratified-split FIRST, then fit scaler ONLY on train."""
        if not (0.0 < val_size < 0.5) or not (0.0 < test_size < 0.5) or (val_size + test_size >= 1.0):
            raise ValueError("Invalid val_size/test_size split ratios.")

        work, y_arr, report, dropped_miss, dropped_dup = self._clean_dataframe(
            df, require_label=True, strict_order=strict_order
        )
        assert y_arr is not None

        X_raw = work.to_numpy(dtype=np.float64)

        # Stratified split BEFORE fitting any imputer/scaler (anti-leakage)
        X_train_val, X_test_raw, y_train_val, y_test = train_test_split(
            X_raw,
            y_arr,
            test_size=test_size,
            stratify=y_arr,
            random_state=self.random_state,
        )
        relative_val = val_size / (1.0 - test_size)
        X_train_raw, X_val_raw, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=relative_val,
            stratify=y_train_val,
            random_state=self.random_state,
        )

        # Fit preprocessing strictly on X_train_raw
        if self.missing_strategy == "median":
            self._imputer = SimpleImputer(strategy="median")
            X_train_imp = self._imputer.fit_transform(X_train_raw)
            X_val_imp = self._imputer.transform(X_val_raw)
            X_test_imp = self._imputer.transform(X_test_raw)
        else:
            self._imputer = None
            X_train_imp, X_val_imp, X_test_imp = X_train_raw, X_val_raw, X_test_raw

        self._scaler = self._new_scaler()
        X_train = self._scaler.fit_transform(X_train_imp).astype(np.float32)
        X_val = self._scaler.transform(X_val_imp).astype(np.float32)
        X_test = self._scaler.transform(X_test_imp).astype(np.float32)

        self.is_fitted = True
        self.fitted_at_utc = datetime.now(timezone.utc).isoformat()

        # Validate output tensors
        validate_tensor_pair(X_train, y_train, self.spec.n_features, self.label_mapper.num_classes)
        validate_tensor_pair(X_val, y_val, self.spec.n_features, self.label_mapper.num_classes)
        validate_tensor_pair(X_test, y_test, self.spec.n_features, self.label_mapper.num_classes)

        return SplitDatasets(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            validation_report=report,
            rows_dropped_missing=dropped_miss,
            rows_dropped_duplicates=dropped_dup,
        )

    def _require_fitted(self) -> None:
        if not self.is_fitted or self._scaler is None:
            raise RuntimeError("Pipeline must be fitted before calling transform/inference.")

    def transform_batch(
        self,
        df: pd.DataFrame,
        strict_order: bool = False,
        reject_missing: bool = True,
    ) -> np.ndarray:
        """Transform a batch DataFrame (inference) into validated (B, n_features) float32 tensor."""
        self._require_fitted()
        assert self._scaler is not None

        if reject_missing and self.missing_strategy == "drop":
            validate_dataframe_schema(
                df,
                spec=self.spec,
                require_label=False,
                strict_feature_order=strict_order,
                allow_extra_columns=False,
                allow_missing_values=False,
                check_ranges=True,
            )

        aligned = align_dataframe_to_feature_order(
            df, spec=self.spec, strict_order=strict_order
        )
        X_arr = aligned.to_numpy(dtype=np.float64)
        if self._imputer is not None:
            X_arr = self._imputer.transform(X_arr)
        elif np.isnan(X_arr).any():
            raise ValueError("Inference batch contains NaN values.")

        X_scaled = self._scaler.transform(X_arr).astype(np.float32)
        validate_feature_tensor(
            X_scaled,
            expected_n_features=self.spec.n_features,
            allow_single_1d=False,
        )
        return X_scaled

    def transform_normalized_batch(
        self,
        df: pd.DataFrame,
        strict_padding: bool = False,
        payload_encoding: PayloadEncodingMode = "auto",
        strict_encoding: bool = False,
        within_dlc_missing_policy: WithinDlcMissingPolicy = "reject",
        gap_seconds: float = 1.0,
    ) -> np.ndarray:
        """Transform a B1/B2 normalized inference DataFrame into a validated float32 tensor."""
        self._require_fitted()
        feature_cols = list(self.spec.feature_order)
        include_can_id = "can_id_int" in feature_cols
        include_temporal = "inter_arrival_time" in feature_cols

        validate_normalized_input_dataframe(
            df,
            require_label=False,
            require_timestamp=include_temporal,
        )
        adapted, _ = adapt_normalized_to_features(
            df,
            include_can_id=include_can_id,
            include_temporal=include_temporal,
            strict_padding=strict_padding,
            payload_encoding=payload_encoding,
            strict_encoding=strict_encoding,
            within_dlc_missing_policy=within_dlc_missing_policy,
            gap_seconds=gap_seconds,
        )
        assert_no_label_or_leakage_in_features(feature_cols, spec=self.spec)
        return self.transform_batch(
            adapted.features_df[feature_cols],
            strict_order=True,
            reject_missing=(self.missing_strategy == "drop"),
        )

    def transform_single(
        self,
        sample: Union[Dict[str, Any], pd.DataFrame],
        squeeze_1d: bool = False,
    ) -> np.ndarray:
        """Transform a single sample (dict or 1-row DataFrame) into model input tensor."""
        self._require_fitted()
        if isinstance(sample, dict):
            df_one = dict_samples_to_dataframe([sample], spec=self.spec)
        elif isinstance(sample, pd.DataFrame):
            if len(sample) != 1:
                raise ValueError(f"transform_single expects 1 row, got {len(sample)}.")
            df_one = sample
        else:
            raise TypeError(f"Unsupported single sample type: {type(sample).__name__}.")

        tensor_2d = self.transform_batch(df_one, strict_order=False, reject_missing=True)
        if squeeze_1d:
            tensor_1d = tensor_2d.squeeze(axis=0)
            validate_feature_tensor(
                tensor_1d, expected_n_features=self.spec.n_features, allow_single_1d=True
            )
            return tensor_1d
        return tensor_2d

    def get_artifact_metadata(self) -> Dict[str, Any]:
        """Return versioned metadata describing the fitted preprocessing artifact."""
        self._require_fitted()
        meta: Dict[str, Any] = {
            "spec_name": self.spec.spec_name,
            "schema_version": self.spec.schema_version,
            "data_status": self.spec.data_status,
            "feature_order": list(self.spec.feature_order),
            "n_features": self.spec.n_features,
            "task_mode": self.task_mode,
            "num_classes": self.label_mapper.num_classes,
            "label_mapping": dict(self.label_mapper.label_to_index),
            "scaler_type": self.scaler_type,
            "missing_strategy": self.missing_strategy,
            "duplicate_strategy": self.duplicate_strategy,
            "fitted_at_utc": self.fitted_at_utc,
            "tensor_dtype": "float32",
            "label_dtype": "int64",
        }
        if isinstance(self._scaler, StandardScaler) and self._scaler.mean_ is not None:
            meta["scaler_params"] = {
                "mean": [float(v) for v in self._scaler.mean_],
                "scale": [float(v) for v in self._scaler.scale_],
            }
        elif isinstance(self._scaler, MinMaxScaler) and self._scaler.data_min_ is not None:
            meta["scaler_params"] = {
                "data_min": [float(v) for v in self._scaler.data_min_],
                "data_max": [float(v) for v in self._scaler.data_max_],
            }
        return meta

    def save(self, artifact_path: Union[str, Path]) -> Tuple[Path, Path]:
        """Persist fitted pipeline (.joblib) and human-readable metadata (.meta.json)."""
        self._require_fitted()
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        meta_path = path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(self.get_artifact_metadata(), indent=2), encoding="utf-8"
        )
        return path, meta_path

    @classmethod
    def load(
        cls,
        artifact_path: Union[str, Path],
        expected_spec: Optional[FeatureSpec] = None,
    ) -> "IDSPreprocessingPipeline":
        """Load a saved preprocessing artifact and verify schema/version compatibility."""
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Preprocessing artifact not found: {path}")
        pipeline: IDSPreprocessingPipeline = joblib.load(path)
        if not isinstance(pipeline, cls) or not pipeline.is_fitted:
            raise ArtifactCompatibilityError("Loaded object is not a fitted IDSPreprocessingPipeline.")

        meta = pipeline.get_artifact_metadata()
        meta_path = path.with_suffix(".meta.json")
        if meta_path.is_file():
            try:
                disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                pipeline.spec.validate_compatibility_dict(disk_meta)
            except (ValueError, json.JSONDecodeError) as exc:
                raise ArtifactCompatibilityError(
                    f"Sidecar metadata mismatch or invalid JSON: {exc}"
                ) from exc

        known_specs = {
            spec_obj.spec_name: spec_obj
            for spec_obj in (
                get_feature_spec(profile)
                for profile in ("mock_10", "hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22")
            )
        }
        active_spec = (
            expected_spec
            or known_specs.get(str(meta.get("spec_name")))
            or pipeline.spec
            or get_default_feature_spec()
        )
        try:
            active_spec.validate_compatibility_dict(meta)
        except ValueError as exc:
            raise ArtifactCompatibilityError(str(exc)) from exc
        return pipeline


SplitPolicy = Literal["purged_temporal", "stratified_mock"]
SharedTailPolicy = Literal["exclude", "isolate", "keep"]


@dataclass
class IntegratedPipelineResult:
    """Model-ready tensors, metadata-free splits, and audit reports for Schema 1.0.0."""

    schema_version: str
    feature_profile: str
    task_mode: TaskMode
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    pipeline: IDSPreprocessingPipeline
    validation_report: ValidationReport
    adapter_report: AdapterReport
    leakage_audit: LeakageAuditReport
    split_counts: Dict[str, int]
    isolated_shared_tail_count: int = 0
    pending_decisions: Tuple[str, ...] = (
        "DEC-002 (shared_tail_policy: exclude vs isolate)",
        "DEC-003/D4 (task_mode: Binary vs Multiclass)",
        "DEC-005/D6 (Schema label_provenance & segment_id)",
        "DEC-007 (feature_profile: hcrl_frame_18 vs b2_baseline_a_23 vs b2_baseline_b_22)",
        "DEC-008 (split ratios 70/15/15 & purge gap 1%)",
    )
    train_meta: Optional[pd.DataFrame] = None
    val_meta: Optional[pd.DataFrame] = None
    test_meta: Optional[pd.DataFrame] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "feature_profile": self.feature_profile,
            "task_mode": self.task_mode,
            "feature_order": list(self.pipeline.spec.feature_order),
            "n_features": self.pipeline.spec.n_features,
            "shapes": {
                "X_train": list(self.X_train.shape),
                "X_val": list(self.X_val.shape),
                "X_test": list(self.X_test.shape),
            },
            "dtypes": {"X": str(self.X_train.dtype), "y": str(self.y_train.dtype)},
            "split_counts": self.split_counts,
            "isolated_shared_tail_count": self.isolated_shared_tail_count,
            "provenance_counts": self.adapter_report.provenance_counts,
            "payload_encoding_config": self.adapter_report.payload_encoding_config,
            "payload_encoding_detected": self.adapter_report.payload_encoding_detected,
            "encoding_ambiguous": self.adapter_report.encoding_ambiguous,
            "within_dlc_missing_policy": self.adapter_report.within_dlc_missing_policy,
            "within_dlc_missing_bytes": self.adapter_report.within_dlc_missing_bytes,
            "leakage_status": self.leakage_audit.overall_status,
            "leakage_warnings": self.leakage_audit.warnings,
            "pending_decisions": list(self.pending_decisions),
        }


def purged_temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    gap_frac: float = 0.01,
    shared_tail_policy: SharedTailPolicy = "exclude",
) -> pd.Series:
    """Assign chronological train/val/test/purged labels per source_file with purge gaps.

    Isolates the verified HCRL 891,068-row shared tail when `shared_tail_policy` is
    'exclude' or 'isolate' (DEC-002 PENDING_APPROVAL).
    """
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0.")
    if "timestamp" not in df.columns:
        raise ValueError("purged_temporal_split requires 'timestamp' column.")

    ts_num = pd.to_numeric(df["timestamp"], errors="raise").to_numpy(dtype=np.float64)
    split_labels = pd.Series("purged", index=df.index, dtype=object)

    if shared_tail_policy in ("exclude", "isolate") and "source_file" in df.columns:
        tail_mask = (
            df["source_file"].isin(HCRL_SHARED_TAIL_SOURCES)
            & (ts_num >= HCRL_SHARED_TAIL_TS_START)
            & (ts_num <= HCRL_SHARED_TAIL_TS_END)
        )
        split_labels.loc[tail_mask] = (
            "excluded_shared_tail" if shared_tail_policy == "exclude" else "shared_tail_eval"
        )
    else:
        tail_mask = pd.Series(False, index=df.index)

    active_df = df.loc[~tail_mask]
    if active_df.empty:
        return split_labels

    groups = (
        active_df.groupby("source_file", sort=False).groups
        if "source_file" in active_df.columns
        else {"<all>": active_df.index}
    )
    for _, group_idx in groups.items():
        sub_ts = pd.to_numeric(df.loc[group_idx, "timestamp"], errors="raise")
        ordered_idx = sub_ts.sort_values(kind="mergesort").index
        ts_vals = sub_ts.loc[ordered_idx].to_numpy(dtype=np.float64)
        min_ts, max_ts = float(ts_vals[0]), float(ts_vals[-1])
        span = max_ts - min_ts
        gap = span * gap_frac
        tv_cut = min_ts + span * train_frac
        vt_cut = min_ts + span * (train_frac + val_frac)

        for idx, t in zip(ordered_idx, ts_vals):
            if t < tv_cut - gap / 2.0:
                split_labels.loc[idx] = "train"
            elif (tv_cut + gap / 2.0) <= t <= (vt_cut - gap / 2.0):
                split_labels.loc[idx] = "val"
            elif t > vt_cut + gap / 2.0:
                split_labels.loc[idx] = "test"
            else:
                split_labels.loc[idx] = "purged"

    return split_labels


def run_integrated_v1_pipeline(
    df: pd.DataFrame,
    feature_profile: FeatureProfile = "hcrl_frame_18",
    task_mode: TaskMode = "binary",
    target_column: Optional[str] = None,
    split_policy: SplitPolicy = "purged_temporal",
    shared_tail_policy: SharedTailPolicy = "exclude",
    scaler_type: ScalerType = "standard",
    payload_encoding: PayloadEncodingMode = "auto",
    strict_encoding: bool = False,
    within_dlc_missing_policy: WithinDlcMissingPolicy = "reject",
    gap_seconds: float = 1.0,
    gap_frac: float = 0.01,
    random_state: int = 42,
) -> IntegratedPipelineResult:
    """Execute full Schema 1.0.0 B1/B2-compatible pipeline with strict leakage checks."""
    if feature_profile == "mock_10":
        raise ValueError("Use IDSPreprocessingPipeline.fit_transform_split for legacy mock_10.")

    resolved_target = target_column or ("label" if task_mode == "binary" else "attack_type")
    spec = get_feature_spec(feature_profile)
    # Rebind label_column cleanly if multiclass targets `attack_type`
    if spec.label_column != resolved_target:
        spec = FeatureSpec(
            spec_name=spec.spec_name,
            schema_version=spec.schema_version,
            data_status=spec.data_status,
            feature_definitions=spec.feature_definitions,
            label_column=resolved_target,
            leakage_columns=spec.leakage_columns,
            categorical_features=spec.categorical_features,
            default_benign_labels=spec.default_benign_labels,
            default_multiclass_labels=spec.default_multiclass_labels,
        )

    include_can_id = "can_id_int" in spec.feature_order
    include_temporal = feature_profile in ("b2_baseline_a_23", "b2_baseline_b_22")

    validation_report = validate_normalized_input_dataframe(
        df,
        require_label=True,
        target_column=resolved_target,
        require_timestamp=(split_policy == "purged_temporal" or include_temporal),
    )

    work_df = df.copy()
    if split_policy == "purged_temporal":
        work_df["_sort_ts"] = pd.to_numeric(work_df["timestamp"], errors="raise")
        if "source_file" in work_df.columns:
            work_df = work_df.sort_values(["source_file", "_sort_ts"], kind="mergesort")
        else:
            work_df = work_df.sort_values(["_sort_ts"], kind="mergesort")
        work_df = work_df.drop(columns=["_sort_ts"])
        split_series = purged_temporal_split(
            work_df,
            gap_frac=gap_frac,
            shared_tail_policy=shared_tail_policy,
        )
        work_df["split"] = split_series
    else:
        mapper_tmp = LabelMapper.for_hcrl(mode=task_mode)
        y_tmp = mapper_tmp.transform(work_df[resolved_target].tolist())
        idx_arr = np.arange(len(work_df))
        tr_val_idx, test_idx = train_test_split(
            idx_arr, test_size=0.15, stratify=y_tmp, random_state=random_state
        )
        tr_idx, val_idx = train_test_split(
            tr_val_idx,
            test_size=0.15 / 0.85,
            stratify=y_tmp[tr_val_idx],
            random_state=random_state,
        )
        split_labels = np.empty(len(work_df), dtype=object)
        split_labels[tr_idx] = "train"
        split_labels[val_idx] = "val"
        split_labels[test_idx] = "test"
        work_df["split"] = split_labels

    # Run adapter AFTER assigning split so causal temporal windows strictly reset at split boundaries
    adapted, _ = adapt_normalized_to_features(
        work_df,
        include_can_id=include_can_id,
        include_temporal=include_temporal,
        payload_encoding=payload_encoding,
        strict_encoding=strict_encoding,
        within_dlc_missing_policy=within_dlc_missing_policy,
        gap_seconds=gap_seconds,
    )

    # Assert canonical order & strict anti-leakage on feature columns
    feature_cols = list(spec.feature_order)
    assert_no_label_or_leakage_in_features(feature_cols, spec=spec)
    features_ordered = adapted.features_df[feature_cols].copy()

    mapper = LabelMapper.for_hcrl(mode=task_mode)
    y_all = mapper.transform(adapted.target_df[resolved_target].tolist())

    split_arr = work_df["split"].to_numpy()
    split_counts = {
        str(k): int((split_arr == k).sum()) for k in pd.unique(split_arr)
    }
    isolated_tail_count = int((split_arr == "shared_tail_eval").sum())

    train_mask = split_arr == "train"
    val_mask = split_arr == "val"
    test_mask = split_arr == "test"
    if not (train_mask.any() and val_mask.any() and test_mask.any()):
        raise ValueError(
            f"Split resulted in an empty train/val/test partition: {split_counts}"
        )

    X_train_raw = features_ordered.loc[train_mask].to_numpy(dtype=np.float64)
    X_val_raw = features_ordered.loc[val_mask].to_numpy(dtype=np.float64)
    X_test_raw = features_ordered.loc[test_mask].to_numpy(dtype=np.float64)
    y_train = y_all[train_mask]
    y_val = y_all[val_mask]
    y_test = y_all[test_mask]

    # Fit imputer & scaler STRICTLY on X_train_raw (handles causal first-frame IAT NaNs without leakage)
    pipe = IDSPreprocessingPipeline(
        spec=spec,
        task_mode=task_mode,
        label_mapper=mapper,
        scaler_type=scaler_type,
        missing_strategy="median",
        duplicate_strategy="keep",
        random_state=random_state,
    )
    pipe._imputer = SimpleImputer(strategy="median")
    X_train_imp = pipe._imputer.fit_transform(X_train_raw)
    X_val_imp = pipe._imputer.transform(X_val_raw)
    X_test_imp = pipe._imputer.transform(X_test_raw)

    pipe._scaler = pipe._new_scaler()
    X_train = pipe._scaler.fit_transform(X_train_imp).astype(np.float32)
    X_val = pipe._scaler.transform(X_val_imp).astype(np.float32)
    X_test = pipe._scaler.transform(X_test_imp).astype(np.float32)
    pipe.is_fitted = True
    pipe.fitted_at_utc = datetime.now(timezone.utc).isoformat()

    validate_tensor_pair(X_train, y_train, spec.n_features, mapper.num_classes)
    validate_tensor_pair(X_val, y_val, spec.n_features, mapper.num_classes)
    validate_tensor_pair(X_test, y_test, spec.n_features, mapper.num_classes)

    eval_mask = train_mask | val_mask | test_mask
    train_meta_df = adapted.metadata_df.loc[train_mask].reset_index(drop=True)
    val_meta_df = adapted.metadata_df.loc[val_mask].reset_index(drop=True)
    test_meta_df = adapted.metadata_df.loc[test_mask].reset_index(drop=True)

    leakage_audit = audit_pipeline_leakage(
        feature_columns=feature_cols,
        train_meta=train_meta_df,
        val_meta=val_meta_df,
        test_meta=test_meta_df,
        X_train=X_train,
        scaler=pipe._scaler,
        temporal_features_df=features_ordered.loc[eval_mask] if include_temporal else None,
        full_split_meta=adapted.metadata_df.loc[eval_mask] if include_temporal else None,
        gap_seconds=gap_seconds,
    )

    return IntegratedPipelineResult(
        schema_version=spec.schema_version,
        feature_profile=feature_profile,
        task_mode=task_mode,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        pipeline=pipe,
        validation_report=validation_report,
        adapter_report=adapted.report,
        leakage_audit=leakage_audit,
        split_counts=split_counts,
        isolated_shared_tail_count=isolated_tail_count,
        train_meta=train_meta_df,
        val_meta=val_meta_df,
        test_meta=test_meta_df,
    )


def stream_transform_normalized_csv(
    csv_path: Union[str, Path],
    fitted_pipeline: IDSPreprocessingPipeline,
    chunksize: int = 50_000,
    payload_encoding: PayloadEncodingMode = "auto",
    strict_encoding: bool = False,
    within_dlc_missing_policy: WithinDlcMissingPolicy = "reject",
    gap_seconds: float = 1.0,
) -> Any:
    """Yield (X_chunk float32, metadata_df, target_df) per chunk without loading full CSV into RAM."""
    if not fitted_pipeline.is_fitted or fitted_pipeline._scaler is None:
        raise RuntimeError("fitted_pipeline must be fitted before streaming transform.")
    feature_cols = list(fitted_pipeline.spec.feature_order)
    include_can_id = "can_id_int" in feature_cols
    include_temporal = "inter_arrival_time" in feature_cols
    assert_no_label_or_leakage_in_features(feature_cols, spec=fitted_pipeline.spec)

    for adapted in stream_normalized_csv(
        csv_path,
        chunksize=chunksize,
        include_can_id=include_can_id,
        include_temporal=include_temporal,
        payload_encoding=payload_encoding,
        strict_encoding=strict_encoding,
        within_dlc_missing_policy=within_dlc_missing_policy,
        gap_seconds=gap_seconds,
    ):
        X_raw = adapted.features_df[feature_cols].to_numpy(dtype=np.float64)
        if fitted_pipeline._imputer is not None:
            X_raw = fitted_pipeline._imputer.transform(X_raw)
        X_scaled = fitted_pipeline._scaler.transform(X_raw).astype(np.float32)
        validate_feature_tensor(
            X_scaled,
            expected_n_features=fitted_pipeline.spec.n_features,
            allow_single_1d=False,
        )
        yield X_scaled, adapted.metadata_df, adapted.target_df
