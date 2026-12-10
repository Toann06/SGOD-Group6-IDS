"""Data contracts, validation statuses, and adapters for FL partition validation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

ObservationId = Tuple[str, int]


class ValidationStatus(str, Enum):
    """Standardized validation status codes for SGOD-P2-W04-B2."""

    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    NOT_VERIFIABLE = "NOT_VERIFIABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


STATUS_DEFINITIONS: Dict[str, str] = {
    ValidationStatus.PASS.value: (
        "Check passed with complete, verified supporting evidence."
    ),
    ValidationStatus.FAIL.value: (
        "Check failed due to detected leakage, structural error, or contract violation."
    ),
    ValidationStatus.WARNING.value: (
        "Non-fatal anomaly or soft concern detected (e.g., partial train coverage "
        "when allowed, or severe class imbalance)."
    ),
    ValidationStatus.NOT_VERIFIABLE.value: (
        "Required membership or metadata evidence is missing or incomplete; "
        "cannot conclude PASS."
    ),
    ValidationStatus.NOT_APPLICABLE.value: (
        "Check does not apply under the configured PartitionContract."
    ),
}


@dataclass(frozen=True)
class PartitionContract:
    """Configurable contract governing FL partition validation rules."""

    expected_dataset_version: str = "v1"
    expected_schema_version: str = "v1"
    expected_dataset_identity_hash: Optional[str] = None
    allow_cross_client_overlap: bool = False
    require_full_train_coverage: bool = True
    allow_empty_client: bool = False
    min_clients: int = 1
    allowed_labels: FrozenSet[int] = frozenset({0, 1})
    allowed_attack_types: FrozenSet[str] = frozenset(
        {"normal", "dos", "fuzzy", "gear", "rpm"}
    )
    data_source_type: str = "MOCK"  # "MOCK" or "REAL"
    partition_strategy: str = "unspecified"


@dataclass
class MembershipEvidence:
    """Explicit canonical observation IDs for each global split and exclusion set."""

    train_ids: Set[ObservationId] = field(default_factory=set)
    val_ids: Set[ObservationId] = field(default_factory=set)
    test_ids: Set[ObservationId] = field(default_factory=set)
    purged_ids: Set[ObservationId] = field(default_factory=set)
    excluded_ids: Set[ObservationId] = field(default_factory=set)
    label_map: Optional[Dict[ObservationId, int]] = None
    attack_type_map: Optional[Dict[ObservationId, str]] = None
    dataset_version: Optional[str] = None
    schema_version: Optional[str] = None
    dataset_identity_hash: Optional[str] = None
    is_complete: bool = True
    evidence_source: str = "unknown"
    notes: str = ""
    malformed_entries: List[str] = field(default_factory=list)

    def all_known_ids(self) -> Set[ObservationId]:
        """Return union of all known observation IDs across all sets."""
        return (
            self.train_ids
            | self.val_ids
            | self.test_ids
            | self.purged_ids
            | self.excluded_ids
        )


@dataclass
class PartitionBundle:
    """Normalized container for FL client partitions and metadata."""

    dataset_version: Optional[str] = None
    schema_version: Optional[str] = None
    dataset_identity_hash: Optional[str] = None
    partition_strategy: str = "unspecified"
    data_source_type: str = "MOCK"
    seed: Optional[int] = None
    clients: Any = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)


def parse_observation_id(record: Any) -> Tuple[Optional[ObservationId], Optional[str]]:
    """Parse canonical (source_file, source_line) observation identity from a record.

    Never uses local row index or payload hash as a substitute for observation identity.
    """
    if not isinstance(record, dict):
        return None, "record_not_dict"

    source_file = record.get("source_file")
    source_line = record.get("source_line")

    if not isinstance(source_file, str) or not source_file.strip():
        return None, "missing_or_invalid_source_file"

    if isinstance(source_line, bool) or not isinstance(source_line, int):
        # Also allow integer-valued strings if cleanly convertible? Better strict int,
        # or handle string ints in CSV adapter. Here require int >= 1.
        return None, "missing_or_invalid_source_line"

    if source_line < 0:
        return None, "source_line_must_be_non_negative"

    return (source_file.strip(), source_line), None


class DataAdapter:
    """Decoupled adapter for loading partition bundles and membership evidence."""

    @staticmethod
    def load_partition_bundle(source: Union[str, Path, Dict[str, Any]]) -> PartitionBundle:
        """Load a PartitionBundle from a JSON file path or an in-memory dict."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        elif isinstance(source, dict):
            data = source
        else:
            raise TypeError(f"Unsupported partition source type: {type(source).__name__}")

        if not isinstance(data, dict):
            raise ValueError("Partition JSON root must be an object.")

        return PartitionBundle(
            dataset_version=data.get("dataset_version"),
            schema_version=data.get("schema_version"),
            dataset_identity_hash=data.get("dataset_identity_hash"),
            partition_strategy=data.get("partition_strategy", "unspecified"),
            data_source_type=data.get("data_source_type", "REAL"),
            seed=data.get("seed"),
            clients=data.get("clients"),
            provenance=data.get("provenance", {}),
        )

    @staticmethod
    def _parse_id_list(
        raw_list: Any, field_name: str, malformed_entries: List[str]
    ) -> Set[ObservationId]:
        result: Set[ObservationId] = set()
        if raw_list is None:
            return result
        if not isinstance(raw_list, list):
            malformed_entries.append(f"{field_name} must be a list, got {type(raw_list).__name__}")
            return result
        for idx, item in enumerate(raw_list):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                sf, sl = item[0], item[1]
                if (
                    isinstance(sf, str)
                    and sf.strip()
                    and isinstance(sl, int)
                    and not isinstance(sl, bool)
                    and sl >= 0
                ):
                    result.add((sf.strip(), sl))
                else:
                    malformed_entries.append(f"{field_name}[{idx}] invalid tuple identity")
            elif isinstance(item, dict):
                obs_id, err = parse_observation_id(item)
                if obs_id is not None and err is None:
                    result.add(obs_id)
                else:
                    malformed_entries.append(f"{field_name}[{idx}]: {err}")
            else:
                malformed_entries.append(f"{field_name}[{idx}] unsupported item type")
        return result

    @classmethod
    def load_membership_evidence(
        cls, source: Union[str, Path, Dict[str, Any], MembershipEvidence]
    ) -> MembershipEvidence:
        """Load MembershipEvidence from a JSON file, CSV file, dict, or object."""
        if isinstance(source, MembershipEvidence):
            return source

        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() == ".csv":
                return cls._load_membership_from_csv(path)
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            evidence_src = str(path)
        elif isinstance(source, dict):
            data = source
            evidence_src = data.get("evidence_source", "in_memory_dict")
        else:
            raise TypeError(
                f"Unsupported membership evidence type: {type(source).__name__}"
            )

        if not isinstance(data, dict):
            raise ValueError("Membership evidence JSON root must be an object.")

        # Detect aggregate-hash-only split_manifest.json (Stage 1 W03-B2 format)
        if "membership_hashes" in data and "train_ids" not in data:
            return MembershipEvidence(
                dataset_version=data.get("dataset_version"),
                schema_version=data.get("schema_version"),
                dataset_identity_hash=data.get("dataset_identity_hash"),
                is_complete=False,
                evidence_source=evidence_src,
                notes=(
                    "Manifest contains only aggregate membership_hashes without "
                    "explicit per-row (source_file, source_line) IDs."
                ),
            )

        malformed_entries: List[str] = []

        label_map: Optional[Dict[ObservationId, int]] = None
        if "label_map" in data and data["label_map"] is not None:
            if not isinstance(data["label_map"], list):
                malformed_entries.append("label_map must be a list")
            else:
                label_map = {}
                for idx, entry in enumerate(data["label_map"]):
                    obs_id, err = parse_observation_id(entry)
                    if obs_id is not None and err is None and "label" in entry:
                        label_map[obs_id] = entry["label"]
                    else:
                        malformed_entries.append(f"label_map[{idx}] invalid")

        attack_type_map: Optional[Dict[ObservationId, str]] = None
        if "attack_type_map" in data and data["attack_type_map"] is not None:
            if not isinstance(data["attack_type_map"], list):
                malformed_entries.append("attack_type_map must be a list")
            else:
                attack_type_map = {}
                for idx, entry in enumerate(data["attack_type_map"]):
                    obs_id, err = parse_observation_id(entry)
                    if obs_id is not None and err is None and "attack_type" in entry:
                        attack_type_map[obs_id] = entry["attack_type"]
                    else:
                        malformed_entries.append(f"attack_type_map[{idx}] invalid")

        return MembershipEvidence(
            train_ids=cls._parse_id_list(data.get("train_ids"), "train_ids", malformed_entries),
            val_ids=cls._parse_id_list(data.get("val_ids"), "val_ids", malformed_entries),
            test_ids=cls._parse_id_list(data.get("test_ids"), "test_ids", malformed_entries),
            purged_ids=cls._parse_id_list(data.get("purged_ids"), "purged_ids", malformed_entries),
            excluded_ids=cls._parse_id_list(data.get("excluded_ids"), "excluded_ids", malformed_entries),
            label_map=label_map,
            attack_type_map=attack_type_map,
            dataset_version=data.get("dataset_version"),
            schema_version=data.get("schema_version"),
            dataset_identity_hash=data.get("dataset_identity_hash"),
            is_complete=bool(data.get("is_complete", True)),
            evidence_source=evidence_src,
            notes=data.get("notes", ""),
            malformed_entries=malformed_entries,
        )

    @staticmethod
    def _load_membership_from_csv(path: Path) -> MembershipEvidence:
        """Stream-read membership CSV with columns: source_file, source_line, split[, label, attack_type]."""
        train_ids: Set[ObservationId] = set()
        val_ids: Set[ObservationId] = set()
        test_ids: Set[ObservationId] = set()
        purged_ids: Set[ObservationId] = set()
        excluded_ids: Set[ObservationId] = set()
        label_map: Dict[ObservationId, int] = {}
        attack_type_map: Dict[ObservationId, str] = {}
        malformed_entries: List[str] = []

        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            required_cols = {"source_file", "source_line", "split"}
            if not required_cols.issubset(fieldnames):
                missing = sorted(required_cols - fieldnames)
                return MembershipEvidence(
                    is_complete=False,
                    evidence_source=str(path),
                    malformed_entries=[f"CSV missing required columns: {missing}"],
                )

            for line_num, row in enumerate(reader, start=2):
                sf = (row.get("source_file") or "").strip()
                sl_raw = row.get("source_line")
                split = (row.get("split") or "").strip().lower()
                if not sf or sl_raw is None:
                    malformed_entries.append(f"csv_row_{line_num}: missing source_file or source_line")
                    continue
                try:
                    sl = int(sl_raw)
                except ValueError:
                    malformed_entries.append(f"csv_row_{line_num}: invalid source_line '{sl_raw}'")
                    continue
                if sl < 0:
                    malformed_entries.append(f"csv_row_{line_num}: source_line < 0")
                    continue

                obs_id = (sf, sl)
                if split == "train":
                    train_ids.add(obs_id)
                elif split in ("val", "validation"):
                    val_ids.add(obs_id)
                elif split == "test":
                    test_ids.add(obs_id)
                elif split == "purged":
                    purged_ids.add(obs_id)
                elif split in ("excluded", "excluded_shared_tail"):
                    excluded_ids.add(obs_id)
                else:
                    malformed_entries.append(f"csv_row_{line_num}: unknown split '{split}'")
                    continue

                if row.get("label") not in (None, ""):
                    try:
                        label_map[obs_id] = int(row["label"])
                    except ValueError:
                        malformed_entries.append(f"csv_row_{line_num}: invalid label")
                if row.get("attack_type") not in (None, ""):
                    attack_type_map[obs_id] = row["attack_type"].strip()

        return MembershipEvidence(
            train_ids=train_ids,
            val_ids=val_ids,
            test_ids=test_ids,
            purged_ids=purged_ids,
            excluded_ids=excluded_ids,
            label_map=label_map or None,
            attack_type_map=attack_type_map or None,
            is_complete=True,
            evidence_source=str(path),
            malformed_entries=malformed_entries,
        )

    @staticmethod
    def load_b1_partition_dir(
        scenario_dir: Union[str, Path],
        index_npz_path: Optional[Union[str, Path]] = None,
    ) -> PartitionBundle:
        """Load W04-B1 partition_map.json + client_*.npy packed int64 keys.

        Fail-closed: raises FileNotFoundError if partition_map.json or any
        referenced client_*.npy file is missing.
        """
        import numpy as np

        sdir = Path(scenario_dir)
        pm_path = sdir / "partition_map.json"
        if not pm_path.is_file():
            raise FileNotFoundError(f"B1 partition_map.json not found: {pm_path}")

        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        sources = pm.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError("B1 partition_map.json missing 'sources' list.")

        # Optional label lookup from B1 index.npz if provided
        label_lookup: Dict[ObservationId, int] = {}
        attack_lookup: Dict[ObservationId, str] = {}
        classes = pm.get("classes", ["normal", "dos", "fuzzy", "gear", "rpm"])
        if index_npz_path is not None:
            idx_path = Path(index_npz_path)
            if not idx_path.is_file():
                raise FileNotFoundError(f"B1 index.npz not found: {idx_path}")
            with np.load(idx_path, allow_pickle=False) as npz:
                src_arr = npz["src"]
                line_arr = npz["line"]
                lbl_arr = npz["label"]
                cls_arr = npz["cls"]
                if not (len(src_arr) == len(line_arr) == len(lbl_arr) == len(cls_arr)):
                    raise ValueError("B1 index.npz arrays have unequal lengths.")
                for s_id, ln, lb, cl in zip(src_arr, line_arr, lbl_arr, cls_arr):
                    s_int, ln_int = int(s_id), int(ln)
                    if not (0 <= s_int < len(sources)) or ln_int < 0:
                        raise ValueError(f"Invalid B1 index entry: src={s_int}, line={ln_int}")
                    obs_id = (sources[s_int], ln_int)
                    label_lookup[obs_id] = int(lb)
                    attack_lookup[obs_id] = classes[int(cl)]

        clients_out: List[Dict[str, Any]] = []
        for c_meta in pm.get("clients", []):
            cid = c_meta.get("client_id")
            c_file = c_meta.get("file")
            if not c_file:
                raise ValueError(f"B1 client '{cid}' missing 'file' reference.")
            npy_path = sdir / c_file
            if not npy_path.is_file():
                raise FileNotFoundError(
                    f"B1 client key file missing (cannot verify without .npy): {npy_path}"
                )
            raw_keys = np.load(npy_path, allow_pickle=False)
            if raw_keys.ndim != 1 or raw_keys.dtype != np.int64:
                raise ValueError(
                    f"B1 client key file {npy_path.name} must be 1-D int64, "
                    f"got shape={raw_keys.shape}, dtype={raw_keys.dtype}"
                )
            keys = raw_keys
            s_ids = (keys >> 32).astype(np.int64)
            lines = (keys & 0xFFFFFFFF).astype(np.int64)
            samples: List[Dict[str, Any]] = []
            for s_id, ln in zip(s_ids.tolist(), lines.tolist()):
                if not 0 <= s_id < len(sources):
                    raise ValueError(f"B1 source_id {s_id} out of range for sources.")
                obs_id = (sources[s_id], ln)
                rec: Dict[str, Any] = {
                    "source_file": obs_id[0],
                    "source_line": obs_id[1],
                }
                if obs_id in label_lookup:
                    rec["label"] = label_lookup[obs_id]
                    rec["attack_type"] = attack_lookup[obs_id]
                samples.append(rec)
            clients_out.append({"client_id": cid, "samples": samples})

        return PartitionBundle(
            dataset_version=pm.get("dataset_version"),
            schema_version=pm.get("schema_version"),
            dataset_identity_hash=pm.get("input_index_fingerprint_sha256"),
            partition_strategy=pm.get("scenario", pm.get("mode", "unspecified")),
            data_source_type="REAL",
            seed=pm.get("seed"),
            clients=clients_out,
            provenance={
                "b1_tool": pm.get("tool"),
                "b1_tool_version": pm.get("tool_version"),
                "partition_map_path": str(pm_path),
            },
        )

    @staticmethod
    def load_b1_index_npz(
        index_npz_path: Union[str, Path],
        sources: Optional[List[str]] = None,
        classes: Optional[List[str]] = None,
    ) -> MembershipEvidence:
        """Load MembershipEvidence from B1's index.npz (src, line, split, label, cls)."""
        import numpy as np

        idx_path = Path(index_npz_path)
        if not idx_path.is_file():
            raise FileNotFoundError(f"B1 index.npz not found: {idx_path}")

        src_names = sources or [
            "DoS_dataset.csv",
            "Fuzzy_dataset.csv",
            "gear_dataset.csv",
            "RPM_dataset.csv",
            "normal_run_data.txt",
        ]
        cls_names = classes or ["normal", "dos", "fuzzy", "gear", "rpm"]
        splits_order = ["train", "val", "test", "purged", "excluded_shared_tail"]

        train_ids: Set[ObservationId] = set()
        val_ids: Set[ObservationId] = set()
        test_ids: Set[ObservationId] = set()
        purged_ids: Set[ObservationId] = set()
        excluded_ids: Set[ObservationId] = set()
        label_map: Dict[ObservationId, int] = {}
        attack_type_map: Dict[ObservationId, str] = {}

        with np.load(idx_path, allow_pickle=False) as npz:
            src_a, line_a, split_a, lbl_a, cls_a = (
                npz["src"],
                npz["line"],
                npz["split"],
                npz["label"],
                npz["cls"],
            )
            if not (len(src_a) == len(line_a) == len(split_a) == len(lbl_a) == len(cls_a)):
                raise ValueError("B1 index.npz arrays have unequal lengths.")
            for s_id, ln, sp, lb, cl in zip(
                src_a.tolist(),
                line_a.tolist(),
                split_a.tolist(),
                lbl_a.tolist(),
                cls_a.tolist(),
            ):
                obs_id = (src_names[s_id], int(ln))
                sp_name = splits_order[sp]
                if sp_name == "train":
                    train_ids.add(obs_id)
                elif sp_name == "val":
                    val_ids.add(obs_id)
                elif sp_name == "test":
                    test_ids.add(obs_id)
                elif sp_name == "purged":
                    purged_ids.add(obs_id)
                elif sp_name == "excluded_shared_tail":
                    excluded_ids.add(obs_id)
                label_map[obs_id] = int(lb)
                attack_type_map[obs_id] = cls_names[cl]

        return MembershipEvidence(
            train_ids=train_ids,
            val_ids=val_ids,
            test_ids=test_ids,
            purged_ids=purged_ids,
            excluded_ids=excluded_ids,
            label_map=label_map,
            attack_type_map=attack_type_map,
            is_complete=True,
            evidence_source=str(idx_path),
        )
