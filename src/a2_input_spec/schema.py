"""Schema, feature-order, data-type, range, and data-leakage validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.a2_input_spec.feature_config import (
    EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
    FORBIDDEN_TARGET_NAMES,
    INTEGRATION_SCHEMA_VERSION,
    FeatureSpec,
    get_default_feature_spec,
)


class SchemaValidationError(ValueError):
    """Base error for input schema and contract violations."""


class MissingFeaturesError(SchemaValidationError):
    """Raised when one or more required features are missing."""


class ExtraFeaturesError(SchemaValidationError):
    """Raised when unexpected extra columns are present."""


class FeatureOrderError(SchemaValidationError):
    """Raised when input columns are not in the exact expected FEATURE_ORDER."""


class InvalidDtypeError(SchemaValidationError):
    """Raised when feature columns cannot be parsed as the expected data type."""


class MissingValuesError(SchemaValidationError):
    """Raised when missing (NaN/None) or non-finite values are disallowed."""


class InvalidValueRangeError(SchemaValidationError):
    """Raised when values fall outside the valid domain bounds."""


class DataLeakageError(SchemaValidationError):
    """Raised when target labels or leakage-prone identifiers appear in model features."""


@dataclass
class ValidationReport:
    """Structured diagnostic summary returned by schema validation."""

    schema_version: str
    row_count: int
    feature_columns: Tuple[str, ...]
    missing_value_rows: int = 0
    duplicate_rows: int = 0
    dropped_leakage_columns: Tuple[str, ...] = ()
    warnings: List[str] = field(default_factory=list)


def assert_no_label_or_leakage_in_features(
    feature_columns: Sequence[str],
    spec: Optional[FeatureSpec] = None,
) -> None:
    """Ensure neither target labels nor leakage/metadata identifiers exist in features."""
    active_spec = spec or get_default_feature_spec()
    col_set = set(feature_columns)
    target_leaks = sorted(
        col_set.intersection({active_spec.label_column}.union(FORBIDDEN_TARGET_NAMES))
    )
    if target_leaks:
        raise DataLeakageError(
            f"Data leakage detected: target column(s) {target_leaks} "
            "are present in feature input."
        )
    leaked = sorted(
        col_set.intersection(
            set(active_spec.leakage_columns).union(EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS)
        )
    )
    if leaked:
        raise DataLeakageError(
            f"Data leakage detected: excluded identifier/metadata columns {leaked} "
            "are present in feature input."
        )


def validate_normalized_input_dataframe(
    df: pd.DataFrame,
    require_label: bool = True,
    target_column: str = "label",
    require_timestamp: bool = False,
) -> ValidationReport:
    """Validate raw/normalized B1/B2-compatible CAN input DataFrame against Schema 1.0.0."""
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(f"Expected pandas.DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise SchemaValidationError("Normalized input dataset is empty (0 rows).")

    cols = list(df.columns)
    if len(set(cols)) != len(cols):
        raise SchemaValidationError(f"Duplicate column names in normalized input: {cols}")

    required = ["can_id", "dlc"] + [f"data_{i}" for i in range(8)]
    if require_timestamp:
        required.insert(0, "timestamp")
    missing_req = [c for c in required if c not in cols]
    if missing_req:
        raise MissingFeaturesError(
            f"Missing required Schema 1.0.0 input columns: {missing_req}"
        )

    if require_label and target_column not in cols:
        raise MissingFeaturesError(
            f"Required target column '{target_column}' is missing from normalized dataset."
        )
    if not require_label:
        leaked_targets = [c for c in FORBIDDEN_TARGET_NAMES if c in cols]
        if leaked_targets:
            raise DataLeakageError(
                f"Target column(s) {leaked_targets} found in inference input."
            )

    if "timestamp" in cols:
        ts_num = pd.to_numeric(df["timestamp"], errors="coerce")
        if ts_num.isna().any() or not np.isfinite(ts_num.to_numpy(dtype=np.float64)).all():
            raise InvalidDtypeError("Column 'timestamp' contains invalid or non-finite values.")

    dlc_num = pd.to_numeric(df["dlc"], errors="coerce")
    if dlc_num.isna().any():
        raise InvalidDtypeError("Column 'dlc' contains non-numeric or missing values.")
    dlc_arr = dlc_num.to_numpy(dtype=np.float64)
    if (np.abs(dlc_arr % 1.0) > 1e-9).any():
        raise InvalidDtypeError("Column 'dlc' must contain integers.")
    if (dlc_arr < 0).any() or (dlc_arr > 8).any():
        raise InvalidValueRangeError(
            f"Column 'dlc' out of [0, 8]: min={dlc_arr.min()}, max={dlc_arr.max()}."
        )

    dropped_leakage = tuple(
        c for c in cols if c in EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS and c != target_column
    )
    missing_rows = int(df[required].isna().any(axis=1).sum())
    dup_count = int(df.duplicated(subset=["can_id", "dlc"] + [f"data_{i}" for i in range(8)]).sum())
    warnings: List[str] = []
    if dropped_leakage:
        warnings.append(
            f"Metadata/leakage columns detected and isolated from model X: {list(dropped_leakage)}"
        )
    if dup_count > 0:
        warnings.append(
            f"Detected {dup_count} rows with repeated CAN frame content (normal periodic ECU traffic or DoS flood)."
        )

    return ValidationReport(
        schema_version=INTEGRATION_SCHEMA_VERSION,
        row_count=len(df),
        feature_columns=tuple(required),
        missing_value_rows=missing_rows,
        duplicate_rows=dup_count,
        dropped_leakage_columns=dropped_leakage,
        warnings=warnings,
    )


def validate_feature_order(
    columns: Sequence[str],
    expected_order: Optional[Sequence[str]] = None,
    strict_order: bool = True,
    allow_extra: bool = False,
) -> None:
    """Validate feature count, feature names, and (optionally) exact feature order."""
    expected = tuple(expected_order) if expected_order is not None else get_default_feature_spec().feature_order
    actual = tuple(columns)

    if len(set(actual)) != len(actual):
        raise SchemaValidationError(f"Duplicate columns detected in input: {actual}")

    missing = [col for col in expected if col not in actual]
    if missing:
        raise MissingFeaturesError(
            f"Missing required features ({len(missing)}): {missing}. Expected order: {list(expected)}"
        )

    extra = [col for col in actual if col not in expected]
    if extra and not allow_extra:
        raise ExtraFeaturesError(
            f"Unexpected extra features ({len(extra)}): {extra}. Expected only: {list(expected)}"
        )

    if strict_order:
        if len(actual) != len(expected):
            raise FeatureOrderError(
                f"Feature count mismatch: expected {len(expected)}, got {len(actual)}."
            )
        if actual != expected:
            mismatches = [
                (idx, exp, act)
                for idx, (exp, act) in enumerate(zip(expected, actual))
                if exp != act
            ]
            raise FeatureOrderError(
                f"Feature order mismatch at positions {mismatches}. "
                f"Expected {list(expected)}, got {list(actual)}."
            )


def validate_dataframe_schema(
    df: pd.DataFrame,
    spec: Optional[FeatureSpec] = None,
    require_label: bool = True,
    strict_feature_order: bool = False,
    allow_extra_columns: bool = False,
    allow_missing_values: bool = True,
    check_ranges: bool = True,
) -> ValidationReport:
    """Validate an input DataFrame against the versioned FeatureSpec.

    Parameters
    ----------
    df : pd.DataFrame
        Input tabular dataset (raw or inference batch).
    spec : FeatureSpec, optional
        Schema specification. Defaults to active FeatureSpec.
    require_label : bool
        If True, requires `spec.label_column` to exist (training/eval).
        If False, forbids `spec.label_column` from sneaking into inference features.
    strict_feature_order : bool
        If True, verifies that feature columns appear in the exact `FEATURE_ORDER`.
        If False, verifies presence/absence without requiring CSV columns to be pre-sorted.
    allow_extra_columns : bool
        Whether unknown columns outside `FEATURE_ORDER + {label} + leakage_columns` are allowed.
    allow_missing_values : bool
        If False, raises `MissingValuesError` whenever any NaN/None/Inf exists.
    check_ranges : bool
        If True, validates min/max constraints for non-null values.
    """
    active_spec = spec or get_default_feature_spec()

    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(f"Expected pandas.DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise SchemaValidationError("Input dataset is empty (0 rows).")

    cols = list(df.columns)
    if len(set(cols)) != len(cols):
        raise SchemaValidationError(f"Duplicate column names in DataFrame: {cols}")

    if not require_label and active_spec.label_column in cols:
        raise DataLeakageError(
            f"Target column '{active_spec.label_column}' found in inference input."
        )
    if require_label and active_spec.label_column not in cols:
        raise MissingFeaturesError(
            f"Required target column '{active_spec.label_column}' is missing."
        )

    # Separate known metadata/leakage & label columns before checking feature columns
    known_non_features = set(active_spec.leakage_columns)
    if require_label:
        known_non_features.add(active_spec.label_column)

    dropped_leakage = tuple(c for c in cols if c in active_spec.leakage_columns)
    feature_cols_present = [c for c in cols if c not in known_non_features]

    validate_feature_order(
        columns=feature_cols_present,
        expected_order=active_spec.feature_order,
        strict_order=strict_feature_order,
        allow_extra=allow_extra_columns,
    )

    # Validate dtypes & value ranges on canonical feature columns
    missing_mask = pd.Series(False, index=df.index)
    for fname in active_spec.feature_order:
        fdef = active_spec.feature_map[fname]
        series = df[fname]

        if fdef.dtype in ("int", "float"):
            if pd.api.types.is_bool_dtype(series):
                raise InvalidDtypeError(
                    f"Feature '{fname}' has boolean dtype, expected numeric ({fdef.dtype})."
                )
            if not pd.api.types.is_numeric_dtype(series):
                # Allow numeric strings ONLY if they parse cleanly; otherwise reject
                non_null = series.dropna()
                converted = pd.to_numeric(non_null, errors="coerce")
                bad_mask = converted.isna()
                if bad_mask.any():
                    bad_examples = non_null[bad_mask].head(3).tolist()
                    raise InvalidDtypeError(
                        f"Feature '{fname}' contains non-numeric values: {bad_examples}"
                    )
                numeric_series = pd.to_numeric(series, errors="coerce")
            else:
                numeric_series = series

            # Detect Inf as invalid/missing
            arr = numeric_series.to_numpy(dtype=np.float64, copy=False)
            if np.isinf(arr).any():
                raise InvalidValueRangeError(
                    f"Feature '{fname}' contains +/-inf values."
                )

            col_missing = numeric_series.isna()
            missing_mask = missing_mask | col_missing

            valid_vals = numeric_series[~col_missing]
            if fdef.dtype == "int" and len(valid_vals) > 0:
                fractional = np.abs(valid_vals.to_numpy(dtype=np.float64) % 1.0) > 1e-9
                if fractional.any():
                    raise InvalidDtypeError(
                        f"Feature '{fname}' expects integer values, found fractional values."
                    )

            if check_ranges and len(valid_vals) > 0:
                if fdef.min_value is not None and (valid_vals < fdef.min_value).any():
                    min_found = float(valid_vals.min())
                    raise InvalidValueRangeError(
                        f"Feature '{fname}' has value {min_found} < min {fdef.min_value}."
                    )
                if fdef.max_value is not None and (valid_vals > fdef.max_value).any():
                    max_found = float(valid_vals.max())
                    raise InvalidValueRangeError(
                        f"Feature '{fname}' has value {max_found} > max {fdef.max_value}."
                    )

    if require_label:
        label_missing = df[active_spec.label_column].isna()
        missing_mask = missing_mask | label_missing

    missing_rows = int(missing_mask.sum())
    if not allow_missing_values and missing_rows > 0:
        raise MissingValuesError(
            f"Found {missing_rows} row(s) with missing values while allow_missing_values=False."
        )

    dup_count = int(df.duplicated(subset=list(active_spec.feature_order)).sum())
    warnings: List[str] = []
    if dropped_leakage:
        warnings.append(
            f"Excluded leakage/metadata columns from model input: {list(dropped_leakage)}"
        )
    if missing_rows > 0:
        warnings.append(f"Detected {missing_rows} row(s) with missing values.")
    if dup_count > 0:
        warnings.append(
            f"Detected {dup_count} duplicate feature vector(s) (CAN periodic frames or artifacts)."
        )

    return ValidationReport(
        schema_version=active_spec.schema_version,
        row_count=len(df),
        feature_columns=active_spec.feature_order,
        missing_value_rows=missing_rows,
        duplicate_rows=dup_count,
        dropped_leakage_columns=dropped_leakage,
        warnings=warnings,
    )


def align_dataframe_to_feature_order(
    df: pd.DataFrame,
    spec: Optional[FeatureSpec] = None,
    strict_order: bool = False,
) -> pd.DataFrame:
    """Select and order feature columns strictly according to `spec.feature_order`.

    This guarantees model input order NEVER depends on CSV column order or dict key order.
    """
    active_spec = spec or get_default_feature_spec()
    validate_dataframe_schema(
        df,
        spec=active_spec,
        require_label=False,
        strict_feature_order=strict_order,
        allow_extra_columns=False,
        allow_missing_values=True,
        check_ranges=True,
    )
    aligned = df[list(active_spec.feature_order)].copy()
    assert_no_label_or_leakage_in_features(list(aligned.columns), spec=active_spec)
    return aligned


def dict_samples_to_dataframe(
    samples: Iterable[dict],
    spec: Optional[FeatureSpec] = None,
) -> pd.DataFrame:
    """Convert single or batch dict samples into a DataFrame aligned to `FEATURE_ORDER`."""
    active_spec = spec or get_default_feature_spec()
    rows = list(samples)
    if not rows:
        raise SchemaValidationError("Input sample list is empty.")
    df = pd.DataFrame(rows)
    return align_dataframe_to_feature_order(df, spec=active_spec, strict_order=False)
