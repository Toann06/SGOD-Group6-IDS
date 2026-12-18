"""Single source of truth for SGOD A2 IDS Schema Specification & Feature Configuration.

Supports both:
1. Legacy MOCK contract (`0.1.0-mock`, 10 raw tabular CAN features) for backward compatibility.
2. Integrated Schema `1.0.0` (`INTEGRATION_SCHEMA_VERSION = "1.0.0"`), aligned with:
   - B1 (`SGOD-P1-W02-B1/scripts/preprocess.py`): 18 normalized columns from HCRL Car-Hacking
     (16 W01-B2 base columns + 2 proposed B1 columns `label_provenance`, `segment_id` [D6 PENDING]).
   - B2 (`SGOD-Group6-IDS-feature-P1-W2-B2/scripts/w02_b2/feature_extraction.py`):
     Frame-level features (`hcrl_frame_18`) and causal temporal baselines
     (`b2_baseline_a_23` [PENDING DEC-007], `b2_baseline_b_22` [PENDING DEC-007]).

CRITICAL HONESTY NOTE:
- Pending decisions from B1 (D1-D7) and B2 (DEC-002..DEC-009) are explicitly labeled
  `PENDING_APPROVAL` and remain configurable rather than hardcoded as team-confirmed truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Literal, Optional, Tuple


INTEGRATION_SCHEMA_VERSION: str = "1.0.0"

# B1/B2 base columns ("15 cols" in prose, 16 actual columns in SCHEMA_COLS_W01_B2 / can_parser.py)
NORMALIZED_BASE_COLUMNS_16: Tuple[str, ...] = (
    "timestamp",
    "can_id",
    "dlc",
    "data_0",
    "data_1",
    "data_2",
    "data_3",
    "data_4",
    "data_5",
    "data_6",
    "data_7",
    "flag_raw",
    "label",
    "attack_type",
    "source_file",
    "source_line",
)

# B1 preprocess.py full output (16 base + 2 B1-proposed columns D6/DEC-005 = 18 columns)
NORMALIZED_COLUMNS_18: Tuple[str, ...] = NORMALIZED_BASE_COLUMNS_16 + (
    "label_provenance",
    "segment_id",
)

# Comprehensive blocklist of columns that must NEVER appear inside model feature matrices X
EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS: Tuple[str, ...] = (
    "timestamp",
    "flag_raw",
    "label",
    "attack_type",
    "source_file",
    "source_line",
    "label_provenance",
    "segment_id",
    "record_id",
    "source_node",
    "extra_field",
    "split",
)

FORBIDDEN_TARGET_NAMES: Tuple[str, ...] = ("label", "flag_raw", "attack_type")

HCRL_SHARED_TAIL_TS_START: float = 1_478_200_727.419470
HCRL_SHARED_TAIL_TS_END: float = 1_478_201_209.058944
HCRL_SHARED_TAIL_SOURCES: Tuple[str, ...] = (
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
)

FeatureProfile = Literal["mock_10", "hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22"]


@dataclass(frozen=True)
class NormalizedFieldSpec:
    """Contract definition for a field in A2 Schema 1.0.0 (raw/normalized input table)."""

    name: str
    dtype: str  # "str_decimal", "str_hex_or_int", "int", "hex_byte_or_int_nullable", "str", "int_0_1"
    role: str  # "feature_source", "metadata_excluded", "target_label"
    required_in_training: bool
    required_in_inference: bool
    nullable: bool
    domain_description: str
    approval_status: str  # "VERIFIED", "PROPOSED", "PENDING_APPROVAL"
    source_reference: str


RAW_NORMALIZED_SCHEMA_V1_0_0: Tuple[NormalizedFieldSpec, ...] = (
    NormalizedFieldSpec(
        "timestamp",
        "str_decimal_or_float",
        "metadata_excluded",
        required_in_training=False,
        required_in_inference=False,
        nullable=False,
        domain_description="Finite Unix epoch seconds (>=0); kept as precise decimal/float64 for split/IAT; EXCLUDED from X.",
        approval_status="VERIFIED",
        source_reference="B1 preprocess.py; B2 split_strategy.py",
    ),
    NormalizedFieldSpec(
        "can_id",
        "str_hex_or_int",
        "feature_source",
        required_in_training=True,
        required_in_inference=True,
        nullable=False,
        domain_description="Hex CAN ID string (B1/B2 lowercase hex) or decimal int [0, 0x1FFFFFFF].",
        approval_status="VERIFIED (shortcut risk PENDING DEC-007)",
        source_reference="B1 can_parser.py; B2 feature_extraction.py",
    ),
    NormalizedFieldSpec(
        "dlc",
        "int",
        "feature_source",
        required_in_training=True,
        required_in_inference=True,
        nullable=False,
        domain_description="Data Length Code integer in [0, 8]. Observed in HCRL: {2, 5, 6, 8}.",
        approval_status="VERIFIED",
        source_reference="B1 data_specification_v0.2.md; B2 feature_extraction_spec_v1.md",
    ),
    *(
        NormalizedFieldSpec(
            f"data_{i}",
            "hex_byte_or_int_nullable",
            "feature_source",
            required_in_training=True,
            required_in_inference=True,
            nullable=True,
            domain_description=f"Payload byte {i}: 2-char hex or int [0,255] if i < dlc; null/empty/0 padding if i >= dlc.",
            approval_status="VERIFIED",
            source_reference="B1 preprocess.py; B2 can_parser.py & feature_extraction.py",
        )
        for i in range(8)
    ),
    NormalizedFieldSpec(
        "flag_raw",
        "str",
        "target_label",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="Raw HCRL CSV flag {'R','T'} or empty/null for normal_run_data.txt; FORBIDDEN in X.",
        approval_status="VERIFIED",
        source_reference="B1 data_specification_v0.2.md; B2 EXCLUDED_FIELDS",
    ),
    NormalizedFieldSpec(
        "label",
        "int_or_str_label",
        "target_label",
        required_in_training=True,
        required_in_inference=False,
        nullable=False,
        domain_description="Binary label {0,1} in B1/B2 or class string in mock; FORBIDDEN in inference & X.",
        approval_status="VERIFIED (task Binary vs Multiclass PENDING DEC-003/D4)",
        source_reference="B1 §5; B2 preprocessing_spec_v1.md §3",
    ),
    NormalizedFieldSpec(
        "attack_type",
        "str",
        "target_label",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="HCRL source class {'normal','dos','fuzzy','gear','rpm'}; FORBIDDEN in X.",
        approval_status="PENDING_APPROVAL (DEC-003/D4)",
        source_reference="B1 §5; B2 can_parser.py",
    ),
    NormalizedFieldSpec(
        "source_file",
        "str",
        "metadata_excluded",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="Source filename; used for split/segment boundary & FL analysis; EXCLUDED from X.",
        approval_status="VERIFIED",
        source_reference="B1 §3; B2 split_strategy.py & feature_extraction.py",
    ),
    NormalizedFieldSpec(
        "source_line",
        "int",
        "metadata_excluded",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="1-based or 0-based line index in source file; used for identity audit; EXCLUDED from X.",
        approval_status="VERIFIED",
        source_reference="B1 §3; B2 validate_leakage.py",
    ),
    NormalizedFieldSpec(
        "label_provenance",
        "str",
        "metadata_excluded",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="B1 ('observed_flag'|'inferred_from_source') vs B2 ('observed'|'inferred'); EXCLUDED from X.",
        approval_status="PENDING_APPROVAL (B1 D6 / B2 DEC-005)",
        source_reference="B1 §3; B2 schema_alignment_v1.md",
    ),
    NormalizedFieldSpec(
        "segment_id",
        "int",
        "metadata_excluded",
        required_in_training=False,
        required_in_inference=False,
        nullable=True,
        domain_description="Non-negative temporal gap segment index (gap > 1.0s); EXCLUDED from X.",
        approval_status="PENDING_APPROVAL (B1 D6 / B2 DEC-005)",
        source_reference="B1 §3; B2 b1_gap_addendum.md",
    ),
)


@dataclass(frozen=True)
class FeatureDefinition:
    """Metadata and constraints for a single model-ready IDS input feature."""

    name: str
    dtype: str  # "int" or "float" or "category"
    unit: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    required: bool = True
    use_in_training: bool = True
    use_in_inference: bool = True
    status: str = "PROPOSED/MOCK"
    description: str = ""


@dataclass(frozen=True)
class FeatureSpec:
    """Versioned IDS input specification (Single Source of Truth)."""

    spec_name: str
    schema_version: str
    data_status: str  # e.g., "MOCK", "PROPOSED_REAL_ADAPTER", "CONFIRMED"
    feature_definitions: Tuple[FeatureDefinition, ...]
    label_column: str = "label"
    leakage_columns: Tuple[str, ...] = EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS
    categorical_features: Tuple[str, ...] = ()
    default_benign_labels: Tuple[str, ...] = ("Benign", "Normal", "normal")
    default_multiclass_labels: Tuple[str, ...] = (
        "Benign",
        "DoS",
        "Spoofing-GAS",
        "Spoofing-RPM",
        "Spoofing-SPEED",
        "Spoofing-STEERING_WHEEL",
    )
    feature_map: Dict[str, FeatureDefinition] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = [fd.name for fd in self.feature_definitions]
        if len(names) == 0:
            raise ValueError("FeatureSpec must define at least one feature.")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate feature names in FeatureSpec: {names}")
        if self.label_column in names:
            raise ValueError(
                f"Label column '{self.label_column}' must NOT appear in FEATURE_ORDER."
            )
        forbidden_names = set(self.leakage_columns).union(FORBIDDEN_TARGET_NAMES)
        leakage_overlap = set(names).intersection(forbidden_names)
        if leakage_overlap:
            raise ValueError(
                f"Leakage columns {sorted(leakage_overlap)} must NOT appear in FEATURE_ORDER."
            )
        missing_cats = set(self.categorical_features) - set(names)
        if missing_cats:
            raise ValueError(
                f"Categorical features {sorted(missing_cats)} are not in feature_definitions."
            )
        object.__setattr__(
            self, "feature_map", {fd.name: fd for fd in self.feature_definitions}
        )

    @property
    def feature_order(self) -> Tuple[str, ...]:
        """Fixed, ordered tuple of model input feature names."""
        return tuple(fd.name for fd in self.feature_definitions)

    @property
    def n_features(self) -> int:
        """Number of model input features."""
        return len(self.feature_definitions)

    @property
    def numerical_features(self) -> Tuple[str, ...]:
        """Ordered tuple of numerical features."""
        cat_set = set(self.categorical_features)
        return tuple(fd.name for fd in self.feature_definitions if fd.name not in cat_set)

    def validate_compatibility_dict(self, meta: Dict[str, object]) -> None:
        """Raise ValueError if serialized metadata does not match this FeatureSpec."""
        if meta.get("schema_version") != self.schema_version:
            raise ValueError(
                f"Schema version mismatch: expected '{self.schema_version}', "
                f"got '{meta.get('schema_version')}'."
            )
        if tuple(meta.get("feature_order", ())) != self.feature_order:
            raise ValueError(
                f"Feature order mismatch: expected {self.feature_order}, "
                f"got {tuple(meta.get('feature_order', ()))}."
            )

    @classmethod
    def from_custom_numeric_columns(
        cls,
        spec_name: str,
        schema_version: str,
        feature_names: Iterable[str],
        label_column: str = "label",
        leakage_columns: Tuple[str, ...] = EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
        data_status: str = "PROPOSED",
    ) -> "FeatureSpec":
        """Factory helper to plug in a real schema without rewriting the pipeline."""
        defs = tuple(
            FeatureDefinition(
                name=name,
                dtype="float",
                unit="unknown",
                required=True,
                status=data_status,
                description=f"Custom feature '{name}'",
            )
            for name in feature_names
        )
        return cls(
            spec_name=spec_name,
            schema_version=schema_version,
            data_status=data_status,
            feature_definitions=defs,
            label_column=label_column,
            leakage_columns=leakage_columns,
        )


def _build_mock_can_spec() -> FeatureSpec:
    """Create backward-compatible MOCK / PROPOSED CAN Bus specification (0.1.0-mock)."""
    payload_defs = tuple(
        FeatureDefinition(
            name=f"data_{i}",
            dtype="int",
            unit="byte",
            min_value=0.0,
            max_value=255.0,
            required=True,
            status="PROPOSED/MOCK",
            description=f"CAN Data Payload Byte {i} (0..255) [R01 Sec 3.2 p.20].",
        )
        for i in range(8)
    )
    definitions = (
        FeatureDefinition(
            name="can_id",
            dtype="int",
            unit="id_int",
            min_value=0.0,
            max_value=536870911.0,
            required=True,
            status="PROPOSED/MOCK",
            description="CAN Arbitration Identifier in decimal integer form [R01 Sec 2.1 p.7, 20].",
        ),
        FeatureDefinition(
            name="dlc",
            dtype="int",
            unit="bytes",
            min_value=0.0,
            max_value=8.0,
            required=True,
            status="PROPOSED/MOCK",
            description="CAN Data Length Code (0..8 bytes) [R01 Sec 2.1 p.7].",
        ),
        *payload_defs,
    )
    return FeatureSpec(
        spec_name="SGOD_CAN_BUS_IDS_INPUT",
        schema_version="0.1.0-mock",
        data_status="MOCK",
        feature_definitions=definitions,
        label_column="label",
        leakage_columns=("timestamp", "record_id", "source_node"),
        categorical_features=(),
    )


def _build_hcrl_frame_definitions(include_can_id: bool) -> Tuple[FeatureDefinition, ...]:
    defs = []
    if include_can_id:
        defs.append(
            FeatureDefinition(
                name="can_id_int",
                dtype="int",
                unit="id_int",
                min_value=0.0,
                max_value=536870911.0,
                required=True,
                status="PENDING_APPROVAL (DEC-007 / ID shortcut risk)",
                description="CAN Arbitration ID parsed from hex/int; DoS shortcut risk in HCRL.",
            )
        )
    defs.append(
        FeatureDefinition(
            name="dlc",
            dtype="int",
            unit="bytes",
            min_value=0.0,
            max_value=8.0,
            required=True,
            status="VERIFIED",
            description="CAN Data Length Code (0..8).",
        )
    )
    for i in range(8):
        defs.append(
            FeatureDefinition(
                name=f"data_{i}",
                dtype="float",
                unit="byte",
                min_value=0.0,
                max_value=255.0,
                required=True,
                status="VERIFIED",
                description=f"Payload byte {i} (0..255; 0.0 when i >= dlc or missing within dlc).",
            )
        )
    for i in range(8):
        defs.append(
            FeatureDefinition(
                name=f"payload_mask_{i}",
                dtype="int",
                unit="flag_0_1",
                min_value=0.0,
                max_value=1.0,
                required=True,
                status="PROPOSED (B2)",
                description=f"1 if byte {i} < dlc else 0 (separates real 0x00 from DLC padding).",
            )
        )
    return tuple(defs)


def _build_b2_temporal_definitions() -> Tuple[FeatureDefinition, ...]:
    return (
        FeatureDefinition(
            name="inter_arrival_time",
            dtype="float",
            unit="seconds",
            min_value=0.0,
            max_value=None,
            required=True,
            status="PENDING_APPROVAL (DEC-007/DEC-009)",
            description="Causal diff since previous frame of same CAN ID within split/segment.",
        ),
        FeatureDefinition(
            name="global_iat",
            dtype="float",
            unit="seconds",
            min_value=0.0,
            max_value=None,
            required=True,
            status="PENDING_APPROVAL (DEC-007/DEC-009)",
            description="Causal diff since previous frame of any CAN ID within split/segment.",
        ),
        FeatureDefinition(
            name="can_id_freq_1s",
            dtype="float",
            unit="frames_per_1s",
            min_value=1.0,
            max_value=None,
            required=True,
            status="PENDING_APPROVAL (DEC-009 1s window)",
            description="Causal count of same CAN ID in past 1.0s within split/segment.",
        ),
        FeatureDefinition(
            name="rolling_mean_iat",
            dtype="float",
            unit="seconds",
            min_value=0.0,
            max_value=None,
            required=True,
            status="PENDING_APPROVAL (DEC-009 10-frame window)",
            description="Causal rolling mean of inter_arrival_time over last 10 same-ID frames.",
        ),
        FeatureDefinition(
            name="rolling_std_iat",
            dtype="float",
            unit="seconds",
            min_value=0.0,
            max_value=None,
            required=True,
            status="PENDING_APPROVAL (DEC-009 10-frame window)",
            description="Causal rolling std of inter_arrival_time over last 10 same-ID frames.",
        ),
    )


def build_v1_feature_spec(
    profile: Literal["hcrl_frame_18", "b2_baseline_a_23", "b2_baseline_b_22"] = "hcrl_frame_18",
    label_column: str = "label",
    schema_version: str = INTEGRATION_SCHEMA_VERSION,
) -> FeatureSpec:
    """Build an integrated A2 Schema 1.0.0 FeatureSpec compatible with B1/B2 contracts."""
    if profile == "hcrl_frame_18":
        defs = _build_hcrl_frame_definitions(include_can_id=True)
        status = "PROPOSED_INTEGRATED_FRAME_ONLY"
    elif profile == "b2_baseline_a_23":
        defs = _build_hcrl_frame_definitions(include_can_id=True) + _build_b2_temporal_definitions()
        status = "PENDING_APPROVAL_B2_BASELINE_A"
    elif profile == "b2_baseline_b_22":
        defs = _build_hcrl_frame_definitions(include_can_id=False) + _build_b2_temporal_definitions()
        status = "PENDING_APPROVAL_B2_BASELINE_B"
    else:
        raise ValueError(
            f"Unsupported v1.0.0 profile '{profile}'. "
            "Use 'hcrl_frame_18', 'b2_baseline_a_23', or 'b2_baseline_b_22'."
        )

    return FeatureSpec(
        spec_name=f"SGOD_CAN_IDS_{profile.upper()}",
        schema_version=schema_version,
        data_status=status,
        feature_definitions=defs,
        label_column=label_column,
        leakage_columns=EXCLUDED_LEAKAGE_AND_METADATA_COLUMNS,
        categorical_features=(),
        default_benign_labels=("normal", "Benign", "Normal"),
        default_multiclass_labels=("normal", "dos", "fuzzy", "gear", "rpm"),
    )


MOCK_CAN_FEATURE_SPEC: FeatureSpec = _build_mock_can_spec()
SCHEMA_VERSION: str = MOCK_CAN_FEATURE_SPEC.schema_version
FEATURE_ORDER: Tuple[str, ...] = MOCK_CAN_FEATURE_SPEC.feature_order

CAN_SCHEMA_V1_0_0_FRAME: FeatureSpec = build_v1_feature_spec("hcrl_frame_18")
CAN_SCHEMA_V1_0_0_BASELINE_A: FeatureSpec = build_v1_feature_spec("b2_baseline_a_23")
CAN_SCHEMA_V1_0_0_BASELINE_B: FeatureSpec = build_v1_feature_spec("b2_baseline_b_22")


def get_feature_spec(profile: FeatureProfile = "mock_10") -> FeatureSpec:
    """Return a FeatureSpec for either backward-compatible mock_10 or integrated v1.0.0 profiles."""
    mapping: Dict[str, FeatureSpec] = {
        "mock_10": MOCK_CAN_FEATURE_SPEC,
        "hcrl_frame_18": CAN_SCHEMA_V1_0_0_FRAME,
        "b2_baseline_a_23": CAN_SCHEMA_V1_0_0_BASELINE_A,
        "b2_baseline_b_22": CAN_SCHEMA_V1_0_0_BASELINE_B,
    }
    if profile not in mapping:
        raise ValueError(f"Unknown feature profile '{profile}'. Valid: {sorted(mapping.keys())}")
    return mapping[profile]


def get_default_feature_spec() -> FeatureSpec:
    """Return the active default FeatureSpec (preserved as 0.1.0-mock until real HCRL approval)."""
    return MOCK_CAN_FEATURE_SPEC


def get_feature_order(spec: Optional[FeatureSpec] = None) -> Tuple[str, ...]:
    """Return the canonical FEATURE_ORDER tuple from the single source of truth."""
    active_spec = spec or MOCK_CAN_FEATURE_SPEC
    return active_spec.feature_order
