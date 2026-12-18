"""Memory-scalable packed int64 validation engine for W04-B1 real data (SGOD-P2-W04-B2).

Designed to validate 17.55M+ index rows and 9.77M+ partitioned train rows using
vectorized NumPy operations on packed int64 keys: (source_id << 32) | source_line,
without materializing Python per-row dicts or sets.
"""

from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.federated.client_distribution import export_distribution_artifacts
from src.federated.contracts import PartitionContract, ValidationStatus
from src.federated.partition_leakage_audit import (
    build_leakage_audit_payload,
    render_validation_markdown,
)
from src.federated.partition_validator import (
    CheckResult,
    PartitionValidationReport,
    _derive_overall_status,
)

DEFAULT_SOURCES: Tuple[str, ...] = (
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
    "normal_run_data.txt",
)
DEFAULT_CLASSES: Tuple[str, ...] = ("normal", "dos", "fuzzy", "gear", "rpm")
DEFAULT_SPLITS: Tuple[str, ...] = (
    "train",
    "val",
    "test",
    "purged",
    "excluded_shared_tail",
)


def _get_peak_rss_mb() -> Optional[float]:
    """Return peak working set (RSS) in MB on Windows, or None if unavailable."""
    try:
        import ctypes.wintypes as wt

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def compute_index_fingerprint_sha256(
    src: np.ndarray,
    line: np.ndarray,
    split: np.ndarray,
    cls: np.ndarray,
) -> str:
    """Compute B1 input_index_fingerprint_sha256 over (src, line, split, cls) in index order."""
    h = hashlib.sha256()
    for arr in (src, line, split, cls):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def compute_membership_hash_sha256(keys: np.ndarray) -> str:
    """Compute B1 membership_hash_sha256 from sorted little-endian int64 keys."""
    if len(keys) == 0:
        return hashlib.sha256(b"").hexdigest()
    sorted_keys = np.sort(np.asarray(keys, dtype=np.int64)).astype("<i8", copy=False)
    return hashlib.sha256(sorted_keys.tobytes()).hexdigest()


def _shannon_entropy_binary(normal_count: int, attack_count: int) -> float:
    total = normal_count + attack_count
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in (normal_count, attack_count):
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return round(entropy, 6)


@dataclass
class PackedIndex:
    """Sorted packed-key index for memory-efficient O(log N) lookup."""

    sorted_keys: np.ndarray
    sorted_src: np.ndarray
    sorted_split: np.ndarray
    sorted_label: np.ndarray
    sorted_cls: np.ndarray
    input_index_fingerprint_sha256: str
    train_membership_hash_sha256: str
    total_rows: int
    split_counts: Dict[str, int]
    train_count: int
    duplicate_count: int
    invalid_entries: List[str] = field(default_factory=list)
    sources: Tuple[str, ...] = DEFAULT_SOURCES
    classes: Tuple[str, ...] = DEFAULT_CLASSES
    evidence_source: str = ""
    index_meta: Optional[Dict[str, Any]] = None


def load_packed_b1_index(
    index_npz_path: Union[str, Path],
    sources: Optional[Sequence[str]] = None,
    classes: Optional[Sequence[str]] = None,
    index_meta_path: Optional[Union[str, Path]] = None,
) -> PackedIndex:
    """Load and validate B1 index.npz into sorted packed int64 arrays.

    Strictly validates array presence, 1-D shapes, equal lengths, integer dtypes,
    value ranges, label/class consistency, and absence of duplicate keys.
    """
    idx_path = Path(index_npz_path)
    if not idx_path.is_file():
        raise FileNotFoundError(f"B1 index.npz not found: {idx_path}")

    src_names = tuple(sources) if sources else DEFAULT_SOURCES
    cls_names = tuple(classes) if classes else DEFAULT_CLASSES

    meta_obj: Optional[Dict[str, Any]] = None
    meta_candidate = Path(index_meta_path) if index_meta_path else idx_path.with_name("index.meta.json")
    if meta_candidate.is_file():
        meta_obj = json.loads(meta_candidate.read_text(encoding="utf-8"))

    invalid_entries: List[str] = []
    with np.load(idx_path, allow_pickle=False) as npz:
        required_keys = ("src", "line", "split", "label", "cls")
        missing_keys = [k for k in required_keys if k not in npz.files]
        if missing_keys:
            raise ValueError(f"index.npz missing required arrays: {missing_keys}")

        src = npz["src"]
        line = npz["line"]
        split = npz["split"]
        label = npz["label"]
        cls = npz["cls"]

    for name, arr in (("src", src), ("line", line), ("split", split), ("label", label), ("cls", cls)):
        if arr.ndim != 1:
            raise ValueError(f"index.npz array '{name}' must be 1-D, got shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
            raise ValueError(f"index.npz array '{name}' must have integer dtype, got {arr.dtype}")

    lengths = {name: len(arr) for name, arr in (("src", src), ("line", line), ("split", split), ("label", label), ("cls", cls))}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"index.npz arrays have unequal lengths: {lengths}")

    total_rows = len(src)
    if total_rows == 0:
        raise ValueError("index.npz is empty (0 rows).")

    # Vectorized domain validation
    neg_line = int(np.sum(line < 0))
    if neg_line > 0:
        invalid_entries.append(f"negative_source_line_count={neg_line}")

    bad_src = int(np.sum((src < 0) | (src >= len(src_names))))
    if bad_src > 0:
        invalid_entries.append(f"invalid_source_id_count={bad_src}")

    bad_split = int(np.sum((split < 0) | (split >= len(DEFAULT_SPLITS))))
    if bad_split > 0:
        invalid_entries.append(f"invalid_split_id_count={bad_split}")

    bad_cls = int(np.sum((cls < 0) | (cls >= len(cls_names))))
    if bad_cls > 0:
        invalid_entries.append(f"invalid_class_id_count={bad_cls}")

    bad_lbl = int(np.sum((label < 0) | (label > 1)))
    if bad_lbl > 0:
        invalid_entries.append(f"invalid_binary_label_count={bad_lbl}")

    # Binary label vs 5-class consistency: cls==0 <-> label==0
    lbl_cls_mismatch = int(np.sum((cls == 0) != (label == 0)))
    if lbl_cls_mismatch > 0:
        invalid_entries.append(f"label_cls_mismatch_count={lbl_cls_mismatch}")

    fingerprint = compute_index_fingerprint_sha256(src, line, split, cls)
    keys = (src.astype(np.int64) << 32) | line.astype(np.int64)

    train_mask = split == 0
    train_count = int(np.sum(train_mask))
    train_hash = compute_membership_hash_sha256(keys[train_mask])

    sp_bins = np.bincount(np.clip(split, 0, len(DEFAULT_SPLITS) - 1), minlength=len(DEFAULT_SPLITS))
    split_counts = {name: int(sp_bins[i]) for i, name in enumerate(DEFAULT_SPLITS)}

    if meta_obj is not None:
        meta_sources = meta_obj.get("sources_order")
        if isinstance(meta_sources, list) and tuple(meta_sources) != src_names:
            invalid_entries.append("index.meta.json sources_order mismatch")
        meta_classes = meta_obj.get("classes")
        if isinstance(meta_classes, list) and tuple(meta_classes) != cls_names:
            invalid_entries.append("index.meta.json classes mismatch")
        if isinstance(meta_obj.get("sources"), dict):
            meta_total = sum(int(v.get("rows", 0)) for v in meta_obj["sources"].values())
            if meta_total != total_rows:
                invalid_entries.append(f"index.meta.json total rows {meta_total} != index.npz {total_rows}")

    # Sort once for O(log N) searchsorted lookup
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_src = src[order].astype(np.uint8, copy=False)
    sorted_split = split[order].astype(np.uint8, copy=False)
    sorted_label = label[order].astype(np.uint8, copy=False)
    sorted_cls = cls[order].astype(np.uint8, copy=False)
    del order, keys, src, line, split, label, cls

    dup_count = int(np.sum(np.diff(sorted_keys) == 0)) if total_rows > 1 else 0
    if dup_count > 0:
        invalid_entries.append(f"duplicate_index_keys_count={dup_count}")

    return PackedIndex(
        sorted_keys=sorted_keys,
        sorted_src=sorted_src,
        sorted_split=sorted_split,
        sorted_label=sorted_label,
        sorted_cls=sorted_cls,
        input_index_fingerprint_sha256=fingerprint,
        train_membership_hash_sha256=train_hash,
        total_rows=total_rows,
        split_counts=split_counts,
        train_count=train_count,
        duplicate_count=dup_count,
        invalid_entries=invalid_entries,
        sources=src_names,
        classes=cls_names,
        evidence_source=str(idx_path),
        index_meta=meta_obj,
    )


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _safe_resolve_under_dir(base_dir: Path, rel_path_str: str) -> Optional[Path]:
    """Resolve rel_path_str strictly inside base_dir, rejecting absolute or escaping paths."""
    if not rel_path_str or "\\" in rel_path_str and Path(rel_path_str).is_absolute():
        return None
    p = Path(rel_path_str)
    if p.is_absolute() or p.drive or ".." in p.parts:
        return None
    base_resolved = base_dir.resolve()
    try:
        candidate = (base_resolved / p).resolve()
        candidate.relative_to(base_resolved)
    except Exception:
        return None
    return candidate


def _verify_checksums(sdir: Path, client_files: Sequence[str], require_checksums: bool) -> Dict[str, Any]:
    """Verify checksums.sha256 against actual files strictly inside scenario_dir."""
    csum_path = sdir / "checksums.sha256"
    if not csum_path.is_file():
        return {
            "checksum_file_present": False,
            "verified": not require_checksums,
            "missing_reason": "checksums.sha256 not found",
            "files_checked": 0,
            "files_matched": 0,
            "mismatches": [],
            "missing_files": [],
            "missing_from_manifest": list(client_files),
            "malformed_lines": [],
            "invalid_paths": [],
            "duplicate_entries": [],
            "invalid_digests": [],
        }

    entries: Dict[str, str] = {}
    resolved_paths: Dict[str, Path] = {}
    malformed_lines: List[str] = []
    invalid_paths: List[str] = []
    duplicate_entries: List[str] = []
    invalid_digests: List[str] = []

    for lineno, raw in enumerate(csum_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            malformed_lines.append(f"line_{lineno}: {line}")
            continue
        digest = parts[0].lower()
        fname = parts[1].strip().lstrip("*")
        if not _SHA256_RE.fullmatch(digest):
            invalid_digests.append(f"line_{lineno}: invalid sha256 '{parts[0]}'")
            continue
        safe_path = _safe_resolve_under_dir(sdir, fname)
        if safe_path is None:
            invalid_paths.append(f"line_{lineno}: unsafe path '{fname}'")
            continue
        norm_name = Path(fname).as_posix()
        if norm_name in entries:
            duplicate_entries.append(norm_name)
            continue
        entries[norm_name] = digest
        resolved_paths[norm_name] = safe_path

    mismatches: List[Dict[str, str]] = []
    missing_files: List[str] = []
    matched = 0
    for fname, expected_digest in entries.items():
        fpath = resolved_paths[fname]
        if not fpath.is_file():
            missing_files.append(fname)
            continue
        h = hashlib.sha256()
        with fpath.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        actual_digest = h.hexdigest().lower()
        if actual_digest == expected_digest:
            matched += 1
        else:
            mismatches.append({"file": fname, "expected": expected_digest, "actual": actual_digest})

    norm_client_files = [Path(cf).as_posix() for cf in client_files]
    missing_from_manifest = [cf for cf in norm_client_files if cf not in entries]
    verified = (
        len(entries) > 0
        and len(malformed_lines) == 0
        and len(invalid_paths) == 0
        and len(duplicate_entries) == 0
        and len(invalid_digests) == 0
        and len(mismatches) == 0
        and len(missing_files) == 0
        and len(missing_from_manifest) == 0
    )
    return {
        "checksum_file_present": True,
        "checksum_file": str(csum_path),
        "verified": verified,
        "files_checked": len(entries),
        "files_matched": matched,
        "mismatches": mismatches,
        "missing_files": missing_files,
        "missing_from_manifest": missing_from_manifest,
        "malformed_lines": malformed_lines,
        "invalid_paths": invalid_paths,
        "duplicate_entries": duplicate_entries,
        "invalid_digests": invalid_digests,
    }


def _verify_partition_stats_csv(
    sdir: Path,
    scenario_name: str,
    computed_clients: Sequence[Dict[str, Any]],
    classes: Sequence[str],
    require_stats_csv: bool = True,
) -> List[str]:
    """Compare partition_stats.csv against independently computed per-client stats."""
    csv_path = sdir / "partition_stats.csv"
    if not csv_path.is_file():
        return ["partition_stats.csv missing"] if require_stats_csv else []
    mismatches: List[str] = []
    by_cid = {c["client_id"]: c for c in computed_clients}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        csv_rows = list(reader)

    if len(csv_rows) != len(computed_clients):
        mismatches.append(f"partition_stats.csv row count {len(csv_rows)} != {len(computed_clients)}")
        return mismatches

    for row in csv_rows:
        cid = row.get("client_id", "")
        if row.get("scenario") and row["scenario"] != scenario_name:
            mismatches.append(f"{cid}: scenario '{row['scenario']}' != '{scenario_name}'")
        comp = by_cid.get(cid)
        if comp is None:
            mismatches.append(f"partition_stats.csv unknown client_id '{cid}'")
            continue
        try:
            if int(row.get("rows", -1)) != comp["total_samples"]:
                mismatches.append(f"{cid}: csv rows {row.get('rows')} != {comp['total_samples']}")
            if int(row.get("attack_rows", -1)) != comp["attack_count"]:
                mismatches.append(f"{cid}: csv attack_rows {row.get('attack_rows')} != {comp['attack_count']}")
            for cls_name in classes:
                if cls_name in row:
                    expected_cnt = comp["attack_type_distribution"].get(cls_name, 0)
                    if int(row[cls_name]) != expected_cnt:
                        mismatches.append(f"{cid}: csv {cls_name}={row[cls_name]} != {expected_cnt}")
        except (TypeError, ValueError) as exc:
            mismatches.append(f"{cid}: malformed integer in partition_stats.csv ({exc})")
    return mismatches


def validate_b1_packed_scenario(
    scenario_dir: Union[str, Path],
    index_npz_path: Optional[Union[str, Path]] = None,
    packed_index: Optional[PackedIndex] = None,
    contract: Optional[PartitionContract] = None,
    output_dir: Optional[Union[str, Path]] = None,
    require_checksums: bool = True,
) -> Dict[str, Any]:
    """Validate a W04-B1 scenario directory using memory-scalable packed int64 arrays."""
    t_start = time.perf_counter()
    sdir = Path(scenario_dir)
    pm_path = sdir / "partition_map.json"
    if not pm_path.is_file():
        raise FileNotFoundError(f"B1 partition_map.json not found: {pm_path}")

    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    if not isinstance(pm, dict):
        raise ValueError("partition_map.json root must be a JSON object.")

    sources = pm.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("B1 partition_map.json missing 'sources' list.")
    classes = pm.get("classes") or list(DEFAULT_CLASSES)

    scenario_name = pm.get("scenario", pm.get("mode", "unspecified"))
    cfg = contract or PartitionContract(
        data_source_type="REAL",
        partition_strategy=scenario_name,
    )
    if cfg.partition_strategy == "unspecified":
        cfg = PartitionContract(
            expected_dataset_version=cfg.expected_dataset_version,
            expected_schema_version=cfg.expected_schema_version,
            expected_dataset_identity_hash=cfg.expected_dataset_identity_hash,
            allow_cross_client_overlap=cfg.allow_cross_client_overlap,
            require_full_train_coverage=cfg.require_full_train_coverage,
            allow_empty_client=cfg.allow_empty_client,
            min_clients=cfg.min_clients,
            allowed_labels=cfg.allowed_labels,
            allowed_attack_types=cfg.allowed_attack_types,
            data_source_type=cfg.data_source_type,
            partition_strategy=scenario_name,
        )

    # Load packed index if path provided and not preloaded
    if packed_index is None and index_npz_path is not None:
        packed_index = load_packed_b1_index(index_npz_path, sources=sources, classes=classes)

    checks: List[CheckResult] = []
    malformed_errors: List[str] = []
    invalid_client_ids: List[Any] = []
    client_ids_seen: List[str] = []
    empty_clients: List[str] = []

    clients_meta = pm.get("clients")
    if not isinstance(clients_meta, list):
        malformed_errors.append("partition_map.json 'clients' must be a list")
        clients_meta = []

    if len(clients_meta) < cfg.min_clients:
        malformed_errors.append(f"client count {len(clients_meta)} < min_clients {cfg.min_clients}")

    if pm.get("num_clients") is not None and pm.get("num_clients") != len(clients_meta):
        malformed_errors.append(f"num_clients={pm.get('num_clients')} != len(clients)={len(clients_meta)}")

    client_files_declared = [str(c.get("file", "")) for c in clients_meta if isinstance(c, dict) and c.get("file")]
    checksum_audit = _verify_checksums(sdir, client_files_declared, require_checksums=require_checksums)
    is_legacy_v10 = str(pm.get("tool_version", "")).startswith("1.0") and not require_checksums

    # Track global index coverage & overlap using a single uint8 array (17.5MB for 17.5M rows)
    assigned_counts: Optional[np.ndarray] = None
    if packed_index is not None:
        assigned_counts = np.zeros(len(packed_index.sorted_keys), dtype=np.uint8)

    total_rows = 0
    total_unique_in_clients = 0
    intra_client_dups: Dict[str, int] = {}
    unknown_obs_count = 0
    val_leak_count = 0
    test_leak_count = 0
    purged_leak_count = 0
    excluded_leak_count = 0
    missing_labels = 0
    unknown_labels_count = 0
    unknown_attack_types_count = 0

    b1_consistency_errors: List[str] = []
    computed_clients: List[Dict[str, Any]] = []
    raw_class_matrix: List[np.ndarray] = []

    for idx, c_meta in enumerate(clients_meta):
        if not isinstance(c_meta, dict):
            malformed_errors.append(f"clients[{idx}] is not a dict")
            continue

        cid = c_meta.get("client_id")
        if not isinstance(cid, str) or not cid.strip():
            invalid_client_ids.append({"index": idx, "client_id": cid})
            cid_str = f"<invalid_{idx}>"
        else:
            cid_str = cid.strip()
            client_ids_seen.append(cid_str)

        c_file = c_meta.get("file")
        if not isinstance(c_file, str) or not c_file.strip():
            malformed_errors.append(f"client '{cid_str}' missing 'file' reference")
            continue

        npy_path = _safe_resolve_under_dir(sdir, c_file)
        if npy_path is None:
            malformed_errors.append(f"client '{cid_str}' has unsafe file path '{c_file}'")
            continue
        if not npy_path.is_file():
            raise FileNotFoundError(f"B1 client key file missing (cannot verify without .npy): {npy_path}")

        keys = np.load(npy_path, allow_pickle=False)
        if keys.ndim != 1:
            malformed_errors.append(f"client '{cid_str}' array must be 1-D, got {keys.shape}")
            continue
        if keys.dtype != np.int64:
            malformed_errors.append(f"client '{cid_str}' array dtype must be int64, got {keys.dtype}")
            continue

        c_len = int(len(keys))
        total_rows += c_len
        if c_len == 0:
            empty_clients.append(cid_str)

        # Validate key decoding & domain
        s_ids = keys >> 32
        lines = keys & 0xFFFFFFFF
        bad_s = int(np.sum((s_ids < 0) | (s_ids >= len(sources))))
        bad_l = int(np.sum(lines < 0))
        if bad_s > 0:
            malformed_errors.append(f"client '{cid_str}' has {bad_s} invalid source_ids")
        if bad_l > 0:
            malformed_errors.append(f"client '{cid_str}' has {bad_l} negative source_lines")

        sorted_c = np.sort(keys)
        dup_cnt = int(np.sum(np.diff(sorted_c) == 0)) if c_len > 1 else 0
        if dup_cnt > 0:
            intra_client_dups[cid_str] = dup_cnt

        computed_hash = compute_membership_hash_sha256(sorted_c)
        declared_hash = c_meta.get("membership_hash_sha256")
        if declared_hash is None:
            if not is_legacy_v10:
                b1_consistency_errors.append(f"{cid_str}: missing membership_hash_sha256")
        elif not isinstance(declared_hash, str) or not _SHA256_RE.fullmatch(declared_hash.lower()):
            b1_consistency_errors.append(f"{cid_str}: malformed membership_hash_sha256 '{declared_hash}'")
        elif declared_hash.lower() != computed_hash:
            b1_consistency_errors.append(
                f"{cid_str}: membership_hash_sha256 mismatch (declared={declared_hash[:12]}..., actual={computed_hash[:12]}...)"
            )

        decl_rows = c_meta.get("rows")
        if decl_rows is None:
            if not is_legacy_v10:
                b1_consistency_errors.append(f"{cid_str}: missing rows")
        elif isinstance(decl_rows, bool) or not isinstance(decl_rows, int):
            b1_consistency_errors.append(f"{cid_str}: malformed rows '{decl_rows}'")
        elif decl_rows != c_len:
            b1_consistency_errors.append(f"{cid_str}: declared rows={decl_rows} != actual={c_len}")

        cls_bins = np.zeros(len(classes), dtype=np.int64)
        src_bins = np.zeros(len(sources), dtype=np.int64)
        normal_cnt = 0
        attack_cnt = 0
        c_unknown_labels = 0
        unk = 0

        if packed_index is not None and c_len > 0:
            pos = np.searchsorted(packed_index.sorted_keys, sorted_c)
            in_bounds = pos < len(packed_index.sorted_keys)
            matched = np.zeros(c_len, dtype=bool)
            matched[in_bounds] = packed_index.sorted_keys[pos[in_bounds]] == sorted_c[in_bounds]

            unk = int(np.sum(~matched))
            unknown_obs_count += unk

            matched_pos = pos[matched]
            if len(matched_pos) > 0:
                u_pos = matched_pos if dup_cnt == 0 else np.unique(matched_pos)
                assert assigned_counts is not None
                assigned_counts[u_pos] = np.minimum(assigned_counts[u_pos], 254) + 1

                c_splits = packed_index.sorted_split[matched_pos]
                sp_counts = np.bincount(c_splits, minlength=5)
                val_leak_count += int(sp_counts[1])
                test_leak_count += int(sp_counts[2])
                purged_leak_count += int(sp_counts[3])
                excluded_leak_count += int(sp_counts[4])

                c_labels = packed_index.sorted_label[matched_pos]
                lbl_bins = np.bincount(c_labels, minlength=2)
                normal_cnt = int(lbl_bins[0])
                attack_cnt = int(lbl_bins[1])
                if len(lbl_bins) > 2:
                    c_unknown_labels = int(np.sum(lbl_bins[2:]))
                    unknown_labels_count += c_unknown_labels

                c_cls = packed_index.sorted_cls[matched_pos]
                cls_bins = np.bincount(c_cls, minlength=len(classes)).astype(np.int64)
                c_src = packed_index.sorted_src[matched_pos]
                src_bins = np.bincount(c_src, minlength=len(sources)).astype(np.int64)

            missing_labels += unk
        else:
            missing_labels += c_len

        raw_class_matrix.append(cls_bins)
        atk_dist = {cls_names_i: int(cls_bins[i]) for i, cls_names_i in enumerate(classes) if cls_bins[i] > 0}
        src_dist = {sources[i]: int(src_bins[i]) for i in range(len(sources)) if src_bins[i] > 0}

        if c_meta.get("attack_rows") is not None and packed_index is not None:
            if int(c_meta["attack_rows"]) != attack_cnt:
                b1_consistency_errors.append(f"{cid_str}: declared attack_rows={c_meta['attack_rows']} != actual={attack_cnt}")
        if isinstance(c_meta.get("rows_by_class"), dict) and packed_index is not None:
            for i, cname in enumerate(classes):
                if cname in c_meta["rows_by_class"] and int(c_meta["rows_by_class"][cname]) != int(cls_bins[i]):
                    b1_consistency_errors.append(f"{cid_str}: declared rows_by_class[{cname}]={c_meta['rows_by_class'][cname]} != {int(cls_bins[i])}")
        if isinstance(c_meta.get("rows_by_source_id"), dict) and packed_index is not None:
            for i in range(len(sources)):
                if str(i) in c_meta["rows_by_source_id"] and int(c_meta["rows_by_source_id"][str(i)]) != int(src_bins[i]):
                    b1_consistency_errors.append(f"{cid_str}: declared rows_by_source_id[{i}]={c_meta['rows_by_source_id'][str(i)]} != {int(src_bins[i])}")

        missing_classes: List[int] = []
        if normal_cnt == 0:
            missing_classes.append(0)
        if attack_cnt == 0:
            missing_classes.append(1)

        valid_labeled = normal_cnt + attack_cnt
        if normal_cnt > 0 and attack_cnt > 0:
            imbalance_ratio: Any = round(max(normal_cnt, attack_cnt) / min(normal_cnt, attack_cnt), 6)
        elif valid_labeled > 0:
            imbalance_ratio = "SINGLE_CLASS_ONLY"
        else:
            imbalance_ratio = "NO_VALID_LABELS"

        computed_clients.append(
            {
                "client_id": cid_str,
                "file": c_file,
                "total_samples": c_len,
                "normal_count": normal_cnt,
                "attack_count": attack_cnt,
                "normal_ratio": round(normal_cnt / c_len, 6) if c_len > 0 else 0.0,
                "attack_ratio": round(attack_cnt / c_len, 6) if c_len > 0 else 0.0,
                "attack_type_distribution": atk_dist,
                "source_distribution": src_dist,
                "unknown_label_count": c_unknown_labels,
                "missing_label_count": unk if packed_index is not None else c_len,
                "missing_classes": missing_classes,
                "class_imbalance_ratio": imbalance_ratio,
                "binary_entropy_bits": _shannon_entropy_binary(normal_cnt, attack_cnt),
                "membership_hash_sha256": computed_hash,
            }
        )
        del keys, sorted_c

    # Compute TV distance to global independently
    if raw_class_matrix and packed_index is not None:
        cls_mat = np.vstack(raw_class_matrix)
        mat_sum = cls_mat.sum()
        if mat_sum > 0:
            g_dist = cls_mat.sum(axis=0) / mat_sum
            tv_vals: List[float] = []
            for i, crow in enumerate(computed_clients):
                row_sum = cls_mat[i].sum()
                p_dist = cls_mat[i] / row_sum if row_sum > 0 else g_dist
                tv = round(float(0.5 * np.abs(p_dist - g_dist).sum()), 6)
                crow["tv_distance_to_global"] = tv
                tv_vals.append(tv)
                decl_tv = clients_meta[i].get("tv_distance_to_global")
                if decl_tv is not None and abs(float(decl_tv) - tv) > 2e-6:
                    b1_consistency_errors.append(f"{crow['client_id']}: declared tv={decl_tv} != actual={tv}")
            mean_tv = round(float(np.mean(tv_vals)), 6)
        else:
            mean_tv = 0.0
    else:
        mean_tv = 0.0

    # Check partition_stats.csv consistency
    if packed_index is not None:
        b1_consistency_errors.extend(
            _verify_partition_stats_csv(
                sdir,
                scenario_name,
                computed_clients,
                classes,
                require_stats_csv=not is_legacy_v10,
            )
        )

    # PV01..PV03, PV18, PV16
    checks.append(
        CheckResult(
            check_id="PV01",
            name="valid_client_id",
            status=ValidationStatus.PASS.value if not invalid_client_ids and len(clients_meta) > 0 else ValidationStatus.FAIL.value,
            detail="All client IDs are valid non-empty strings." if not invalid_client_ids and len(clients_meta) > 0 else f"Invalid or missing client IDs: {invalid_client_ids[:5]}",
            evidence={"invalid_client_ids": invalid_client_ids[:20]},
        )
    )
    cid_counts = Counter(client_ids_seen)
    dup_cids = [c for c, cnt in cid_counts.items() if cnt > 1]
    checks.append(
        CheckResult(
            check_id="PV02",
            name="unique_client_ids",
            status=ValidationStatus.PASS.value if not dup_cids else ValidationStatus.FAIL.value,
            detail="All client IDs are unique." if not dup_cids else f"Duplicate client IDs detected: {dup_cids}",
            evidence={"duplicate_client_ids": dup_cids},
        )
    )
    struct_ok = len(malformed_errors) == 0 and len(clients_meta) > 0
    checks.append(
        CheckResult(
            check_id="PV03",
            name="valid_partition_structure",
            status=ValidationStatus.PASS.value if struct_ok else ValidationStatus.FAIL.value,
            detail=f"Partition structure valid for {len(computed_clients)} clients." if struct_ok else f"Partition structure errors ({len(malformed_errors)}): {malformed_errors[:5]}",
            evidence={"error_count": len(malformed_errors), "sample_errors": malformed_errors[:10]},
        )
    )
    checks.append(
        CheckResult(
            check_id="PV18",
            name="malformed_partition_data",
            status=ValidationStatus.PASS.value if not malformed_errors else ValidationStatus.FAIL.value,
            detail="No malformed partition records detected." if not malformed_errors else f"Malformed partition data ({len(malformed_errors)} issues).",
            evidence={"malformed_count": len(malformed_errors), "examples": malformed_errors[:10]},
        )
    )
    if not empty_clients:
        pv16_status, pv16_detail = ValidationStatus.PASS.value, "No empty client partitions."
    elif cfg.allow_empty_client:
        pv16_status, pv16_detail = ValidationStatus.WARNING.value, f"Empty client partitions allowed by contract: {empty_clients}"
    else:
        pv16_status, pv16_detail = ValidationStatus.FAIL.value, f"Empty client partitions not allowed: {empty_clients}"
    checks.append(CheckResult(check_id="PV16", name="non_empty_partitions", status=pv16_status, detail=pv16_detail, evidence={"empty_clients": empty_clients}))

    # PV14 & PV15: Dataset & Schema version + distinct dataset_identity_hash
    ds_block = pm.get("dataset") if isinstance(pm.get("dataset"), dict) else {}
    ds_ver = pm.get("dataset_version")
    sc_ver = pm.get("schema_version")
    ds_id_hash = ds_block.get("dataset_identity_hash") or pm.get("dataset_identity_hash")
    ds_block_ver = ds_block.get("dataset_version")
    sc_block_ver = ds_block.get("schema_version")

    ds_ok = (ds_ver == cfg.expected_dataset_version) and (ds_block_ver is None or ds_block_ver == cfg.expected_dataset_version)
    if cfg.expected_dataset_identity_hash is not None:
        ds_ok = ds_ok and (ds_id_hash == cfg.expected_dataset_identity_hash)
    elif ds_block and not ds_id_hash:
        ds_ok = False
    # For B1 v1.1.0+, dataset_identity_hash is required
    if str(pm.get("tool_version", "")).startswith("1.1") and not ds_id_hash:
        ds_ok = False

    checks.append(
        CheckResult(
            check_id="PV14",
            name="dataset_version_match",
            status=ValidationStatus.PASS.value if ds_ok else ValidationStatus.FAIL.value,
            detail=f"Dataset version '{ds_ver}' and identity hash verified." if ds_ok else f"Dataset version/identity mismatch: version='{ds_ver}', expected='{cfg.expected_dataset_version}', identity_hash='{ds_id_hash}'.",
            evidence={
                "actual_dataset_version": ds_ver,
                "expected_dataset_version": cfg.expected_dataset_version,
                "dataset_identity_hash": ds_id_hash,
                "expected_dataset_identity_hash": cfg.expected_dataset_identity_hash,
                "input_index_fingerprint_sha256": pm.get("input_index_fingerprint_sha256"),
            },
        )
    )

    schema_ok = (sc_ver == cfg.expected_schema_version) and (sc_block_ver is None or sc_block_ver == cfg.expected_schema_version)
    checks.append(
        CheckResult(
            check_id="PV15",
            name="schema_version_match",
            status=ValidationStatus.PASS.value if schema_ok else ValidationStatus.FAIL.value,
            detail=f"Schema version '{sc_ver}' matches expected '{cfg.expected_schema_version}'." if schema_ok else f"Schema version mismatch: actual='{sc_ver}', expected='{cfg.expected_schema_version}'.",
            evidence={"actual_schema_version": sc_ver, "expected_schema_version": cfg.expected_schema_version, "schema_hash": ds_block.get("schema_hash")},
        )
    )

    # PV09: Intra-client duplicates
    checks.append(
        CheckResult(
            check_id="PV09",
            name="no_intra_client_duplicates",
            status=ValidationStatus.PASS.value if not intra_client_dups else ValidationStatus.FAIL.value,
            detail="No duplicate observation identities within any client." if not intra_client_dups else f"Duplicate observation identities within clients: {intra_client_dups}",
            evidence={"intra_client_duplicate_counts": intra_client_dups},
        )
    )

    # PV10: Cross-client overlap
    if len(computed_clients) < 2:
        pv10_status, pv10_detail, overlap_obs_count = ValidationStatus.NOT_APPLICABLE.value, "Fewer than 2 clients; cross-client overlap not applicable.", 0
    elif assigned_counts is None:
        pv10_status, pv10_detail, overlap_obs_count = ValidationStatus.NOT_VERIFIABLE.value, "Membership index not provided; cannot verify cross-client overlap.", 0
    else:
        overlap_obs_count = int(np.sum(assigned_counts > 1))
        if overlap_obs_count == 0:
            pv10_status, pv10_detail = ValidationStatus.PASS.value, "Zero cross-client observation overlap."
        elif cfg.allow_cross_client_overlap:
            pv10_status, pv10_detail = ValidationStatus.PASS.value, f"Cross-client overlap ({overlap_obs_count} observations) permitted by PartitionContract."
        else:
            pv10_status, pv10_detail = ValidationStatus.FAIL.value, f"Forbidden cross-client overlap detected for {overlap_obs_count} observations."
    checks.append(
        CheckResult(
            check_id="PV10",
            name="cross_client_overlap",
            status=pv10_status,
            detail=pv10_detail,
            evidence={"overlap_observation_count": overlap_obs_count, "allow_cross_client_overlap": cfg.allow_cross_client_overlap},
        )
    )

    # PV13: Label integrity
    pv13_ok = (packed_index is not None) and (missing_labels == 0) and (unknown_labels_count == 0) and (unknown_attack_types_count == 0) and (len(packed_index.invalid_entries) == 0)
    pv13_status = ValidationStatus.NOT_VERIFIABLE.value if packed_index is None else (ValidationStatus.PASS.value if pv13_ok else ValidationStatus.FAIL.value)
    checks.append(
        CheckResult(
            check_id="PV13",
            name="label_integrity_and_consistency",
            status=pv13_status,
            detail="All labels and attack types are valid and consistent with index." if pv13_status == ValidationStatus.PASS.value else f"Label check status={pv13_status} (missing={missing_labels}, unknown_labels={unknown_labels_count}).",
            evidence={"missing_labels": missing_labels, "unknown_label_count": unknown_labels_count},
        )
    )

    # PV17 & PV19
    has_complete_evidence = packed_index is not None and packed_index.train_count > 0
    checks.append(
        CheckResult(
            check_id="PV17",
            name="membership_evidence_completeness",
            status=ValidationStatus.PASS.value if has_complete_evidence else ValidationStatus.NOT_VERIFIABLE.value,
            detail=f"Complete membership evidence provided ({packed_index.evidence_source})." if has_complete_evidence else "Missing or incomplete split membership evidence (index.npz).",
            evidence={"evidence_present": packed_index is not None, "train_id_count": packed_index.train_count if packed_index else 0},
        )
    )
    if packed_index is None:
        checks.append(CheckResult(check_id="PV19", name="membership_evidence_consistency", status=ValidationStatus.NOT_VERIFIABLE.value, detail="Membership evidence not provided.", evidence={}))
    else:
        ev_ok = len(packed_index.invalid_entries) == 0 and packed_index.duplicate_count == 0
        checks.append(
            CheckResult(
                check_id="PV19",
                name="membership_evidence_consistency",
                status=ValidationStatus.PASS.value if ev_ok else ValidationStatus.FAIL.value,
                detail="Membership evidence index is well-formed and free of duplicate keys." if ev_ok else f"Membership evidence issues: {packed_index.invalid_entries}",
                evidence={"duplicate_index_keys": packed_index.duplicate_count, "invalid_entries": packed_index.invalid_entries[:10]},
            )
        )

    # PV04..PV08, PV11, PV12
    if not has_complete_evidence or packed_index is None or assigned_counts is None:
        for cid_chk, cname in [
            ("PV04", "observations_in_train"),
            ("PV05", "no_validation_leakage"),
            ("PV06", "no_test_leakage"),
            ("PV07", "no_purged_or_excluded_leakage"),
            ("PV08", "no_unknown_observation_identity"),
            ("PV11", "train_coverage"),
        ]:
            checks.append(CheckResult(check_id=cid_chk, name=cname, status=ValidationStatus.NOT_VERIFIABLE.value, detail="Membership evidence is missing or incomplete.", evidence={}))
        unique_assigned = 0
        train_missing = 0
    else:
        unique_assigned = int(np.sum(assigned_counts > 0))
        non_train_assigned = int(np.sum((packed_index.sorted_split != 0) & (assigned_counts > 0)))
        non_train_total = non_train_assigned + unknown_obs_count

        checks.append(
            CheckResult(
                check_id="PV04",
                name="observations_in_train",
                status=ValidationStatus.PASS.value if non_train_total == 0 and unique_assigned > 0 else ValidationStatus.FAIL.value,
                detail=f"All {unique_assigned} unique partitioned observations belong to train." if non_train_total == 0 and unique_assigned > 0 else f"{non_train_total} observations do not belong to train set.",
                evidence={"non_train_count": non_train_total},
            )
        )
        checks.append(
            CheckResult(
                check_id="PV05",
                name="no_validation_leakage",
                status=ValidationStatus.PASS.value if val_leak_count == 0 else ValidationStatus.FAIL.value,
                detail="Zero validation observations in client partitions." if val_leak_count == 0 else f"LEAKAGE: {val_leak_count} validation observations found.",
                evidence={"val_leakage_count": val_leak_count},
            )
        )
        checks.append(
            CheckResult(
                check_id="PV06",
                name="no_test_leakage",
                status=ValidationStatus.PASS.value if test_leak_count == 0 else ValidationStatus.FAIL.value,
                detail="Zero test observations in client partitions." if test_leak_count == 0 else f"LEAKAGE: {test_leak_count} test observations found.",
                evidence={"test_leakage_count": test_leak_count},
            )
        )
        purged_excl_total = purged_leak_count + excluded_leak_count
        checks.append(
            CheckResult(
                check_id="PV07",
                name="no_purged_or_excluded_leakage",
                status=ValidationStatus.PASS.value if purged_excl_total == 0 else ValidationStatus.FAIL.value,
                detail="Zero purged or excluded observations in client partitions." if purged_excl_total == 0 else f"LEAKAGE: {purged_leak_count} purged and {excluded_leak_count} excluded observations found.",
                evidence={"purged_leakage_count": purged_leak_count, "excluded_leakage_count": excluded_leak_count},
            )
        )
        checks.append(
            CheckResult(
                check_id="PV08",
                name="no_unknown_observation_identity",
                status=ValidationStatus.PASS.value if unknown_obs_count == 0 else ValidationStatus.FAIL.value,
                detail="All observation identities are known in membership evidence." if unknown_obs_count == 0 else f"{unknown_obs_count} unknown observation identities not in split evidence.",
                evidence={"unknown_identity_count": unknown_obs_count},
            )
        )

        train_mask = packed_index.sorted_split == 0
        train_covered = int(np.sum(train_mask & (assigned_counts > 0)))
        train_missing = packed_index.train_count - train_covered
        cov_ratio = train_covered / packed_index.train_count if packed_index.train_count > 0 else 0.0
        if train_missing == 0:
            pv11_status, pv11_detail = ValidationStatus.PASS.value, "100% of train observations are covered by client partitions."
        elif cfg.require_full_train_coverage:
            pv11_status, pv11_detail = ValidationStatus.FAIL.value, f"Incomplete train coverage: {train_missing} train observations missing (coverage={cov_ratio:.4f})."
        else:
            pv11_status, pv11_detail = ValidationStatus.WARNING.value, f"Partial train coverage allowed by contract: {train_missing} train observations omitted (coverage={cov_ratio:.4f})."
        checks.append(
            CheckResult(
                check_id="PV11",
                name="train_coverage",
                status=pv11_status,
                detail=pv11_detail,
                evidence={"train_total": packed_index.train_count, "train_covered": train_covered, "train_missing": train_missing, "coverage_ratio": round(cov_ratio, 6)},
            )
        )

    # PV12: Data accounting
    sum_client_rows = sum(c["total_samples"] for c in computed_clients)
    accounting_ok = (sum_client_rows == total_rows)
    if has_complete_evidence and packed_index is not None:
        if unknown_obs_count > 0:
            accounting_ok = False
        if cfg.require_full_train_coverage and unique_assigned != packed_index.train_count:
            accounting_ok = False
    checks.append(
        CheckResult(
            check_id="PV12",
            name="data_accounting",
            status=ValidationStatus.PASS.value if accounting_ok else ValidationStatus.FAIL.value,
            detail=f"Data accounting reconciled: total_rows={total_rows}, unique_ids={unique_assigned}." if accounting_ok else f"Data accounting mismatch: total_rows={total_rows}, parsed_rows={sum_client_rows}, unique_ids={unique_assigned}.",
            evidence={"total_rows": total_rows, "parsed_rows": sum_client_rows, "unique_observation_count": unique_assigned, "expected_train_count": packed_index.train_count if packed_index else None},
        )
    )

    # PV20: File checksum integrity
    checks.append(
        CheckResult(
            check_id="PV20",
            name="file_checksum_integrity",
            status=ValidationStatus.PASS.value if checksum_audit["verified"] else ValidationStatus.FAIL.value,
            detail=f"All {checksum_audit['files_matched']}/{checksum_audit['files_checked']} files matched SHA-256." if checksum_audit["verified"] else f"Checksum verification failed: {checksum_audit.get('missing_reason') or checksum_audit.get('mismatches') or checksum_audit.get('missing_from_manifest')}",
            evidence=checksum_audit,
        )
    )

    # PV21: B1 Hash & Stats Consistency
    if packed_index is None:
        pv21_status = ValidationStatus.NOT_VERIFIABLE.value
        pv21_detail = "Index not provided; cannot verify B1 index fingerprint and train membership hash."
    else:
        decl_fp = pm.get("input_index_fingerprint_sha256")
        if decl_fp is None:
            if not is_legacy_v10:
                b1_consistency_errors.append("missing input_index_fingerprint_sha256")
        elif not isinstance(decl_fp, str) or not _SHA256_RE.fullmatch(decl_fp.lower()):
            b1_consistency_errors.append(f"malformed input_index_fingerprint_sha256: {decl_fp!r}")
        elif decl_fp.lower() != packed_index.input_index_fingerprint_sha256:
            b1_consistency_errors.append(
                f"input_index_fingerprint_sha256 mismatch: declared={decl_fp[:12]}..., actual={packed_index.input_index_fingerprint_sha256[:12]}..."
            )

        decl_tmh = pm.get("train_membership_hash_sha256")
        if decl_tmh is None:
            if not is_legacy_v10:
                b1_consistency_errors.append("missing train_membership_hash_sha256")
        elif not isinstance(decl_tmh, str) or not _SHA256_RE.fullmatch(decl_tmh.lower()):
            b1_consistency_errors.append(f"malformed train_membership_hash_sha256: {decl_tmh!r}")
        elif decl_tmh.lower() != packed_index.train_membership_hash_sha256:
            b1_consistency_errors.append(
                f"train_membership_hash_sha256 mismatch: declared={decl_tmh[:12]}..., actual={packed_index.train_membership_hash_sha256[:12]}..."
            )

        decl_tr = pm.get("train_rows")
        if decl_tr is None:
            if not is_legacy_v10:
                b1_consistency_errors.append("missing train_rows")
        elif isinstance(decl_tr, bool) or not isinstance(decl_tr, int):
            b1_consistency_errors.append(f"malformed train_rows: {decl_tr!r}")
        elif decl_tr != packed_index.train_count:
            b1_consistency_errors.append(f"train_rows mismatch: declared={decl_tr} != actual={packed_index.train_count}")

        pv21_status = ValidationStatus.PASS.value if not b1_consistency_errors else ValidationStatus.FAIL.value
        pv21_detail = (
            "Recomputed index fingerprint, train membership hash, per-client hashes, and stats match B1 metadata."
            if not b1_consistency_errors
            else f"B1 metadata/hash discrepancies ({len(b1_consistency_errors)}): {b1_consistency_errors[:5]}"
        )
    checks.append(
        CheckResult(
            check_id="PV21",
            name="b1_hash_and_stats_consistency",
            status=pv21_status,
            detail=pv21_detail,
            evidence={
                "error_count": len(b1_consistency_errors),
                "errors": b1_consistency_errors[:10],
                "computed_input_index_fingerprint_sha256": packed_index.input_index_fingerprint_sha256 if packed_index else None,
                "computed_train_membership_hash_sha256": packed_index.train_membership_hash_sha256 if packed_index else None,
            },
        )
    )

    overall_status = _derive_overall_status(checks)
    val_report = PartitionValidationReport(
        task_id="SGOD-P2-W04-B2",
        data_source_type=cfg.data_source_type,
        partition_strategy=cfg.partition_strategy,
        overall_status=overall_status,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        dataset_version=ds_ver,
        schema_version=sc_ver,
        client_count=len(computed_clients),
        total_partition_rows=total_rows,
        unique_observation_count=unique_assigned,
        checks=checks,
        provenance={
            "b1_tool": pm.get("tool"),
            "b1_tool_version": pm.get("tool_version"),
            "dataset_identity_hash": ds_id_hash,
            "input_index_fingerprint_sha256": packed_index.input_index_fingerprint_sha256 if packed_index else None,
            "train_membership_hash_sha256": packed_index.train_membership_hash_sha256 if packed_index else None,
            "evidence_source": packed_index.evidence_source if packed_index else None,
            "seed": pm.get("seed"),
            "engine": "packed_int64_vectorized",
        },
    )
    leakage_payload = build_leakage_audit_payload(val_report)

    # Build client distribution report compatible with export_distribution_artifacts
    total_samples_all = sum(c["total_samples"] for c in computed_clients)
    total_normal_all = sum(c["normal_count"] for c in computed_clients)
    total_attack_all = sum(c["attack_count"] for c in computed_clients)
    global_atk_types: Counter[str] = Counter()
    global_src_dist: Counter[str] = Counter()
    for c in computed_clients:
        c["contribution_ratio"] = round(c["total_samples"] / total_samples_all, 6) if total_samples_all > 0 else 0.0
        for k, v in c["attack_type_distribution"].items():
            global_atk_types[k] += v
        for k, v in c["source_distribution"].items():
            global_src_dist[k] += v

    counts = [c["total_samples"] for c in computed_clients]
    mean_cnt = sum(counts) / len(counts) if counts else 0.0
    std_cnt = math.sqrt(sum((x - mean_cnt) ** 2 for x in counts) / len(counts)) if counts else 0.0

    dist_report: Dict[str, Any] = {
        "task_id": "SGOD-P2-W04-B2",
        "data_source_type": cfg.data_source_type,
        "partition_strategy": cfg.partition_strategy,
        "dataset_version": ds_ver,
        "schema_version": sc_ver,
        "timestamp_utc": val_report.timestamp_utc,
        "note": (
            "Descriptive statistics only. No official class-imbalance threshold "
            "or IID/Non-IID verdict is declared without B1/mentor confirmation."
        ),
        "aggregate": {
            "total_clients": len(computed_clients),
            "total_samples": total_samples_all,
            "total_normal": total_normal_all,
            "total_attack": total_attack_all,
            "global_normal_ratio": round(total_normal_all / total_samples_all, 6) if total_samples_all > 0 else 0.0,
            "global_attack_ratio": round(total_attack_all / total_samples_all, 6) if total_samples_all > 0 else 0.0,
            "global_attack_type_distribution": dict(sorted(global_atk_types.items())),
            "global_source_distribution": dict(sorted(global_src_dist.items())),
            "total_unknown_labels": unknown_labels_count,
            "total_missing_labels": missing_labels,
            "min_client_samples": min(counts) if counts else 0,
            "max_client_samples": max(counts) if counts else 0,
            "mean_client_samples": round(mean_cnt, 4),
            "std_client_samples": round(std_cnt, 4),
            "mean_tv_distance_to_global": mean_tv,
        },
        "clients": computed_clients,
    }

    runtime_sec = round(time.perf_counter() - t_start, 3)
    peak_rss_mb = _get_peak_rss_mb()

    exported: Dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pa_path = out / "partition_audit.json"
        la_path = out / "leakage_audit.json"
        md_path = out / "partition_validation_report.md"
        ia_path = out / "input_integrity_audit.json"
        es_path = out / "execution_summary.json"
        pr_path = out / "provenance.json"
        rm_path = out / "runtime_metrics.json"

        pa_path.write_text(json.dumps(val_report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        la_path.write_text(json.dumps(leakage_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md_path.write_text(render_validation_markdown(val_report, leakage_payload), encoding="utf-8")
        ia_path.write_text(json.dumps(checksum_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pr_path.write_text(json.dumps(val_report.provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        runtime_metrics = {
            "scenario": scenario_name,
            "runtime_seconds": runtime_sec,
            "peak_rss_mb": peak_rss_mb,
            "total_index_rows": packed_index.total_rows if packed_index else None,
            "total_partition_rows": total_rows,
            "engine": "packed_int64_vectorized",
        }
        rm_path.write_text(json.dumps(runtime_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        exec_summary = {
            "task_id": "SGOD-P2-W04-B2",
            "scenario": scenario_name,
            "data_source_type": cfg.data_source_type,
            "overall_status": overall_status,
            "leakage_audit_status": leakage_payload["leakage_audit_status"],
            "client_count": len(computed_clients),
            "total_partition_rows": total_rows,
            "unique_observation_count": unique_assigned,
            "runtime_seconds": runtime_sec,
            "peak_rss_mb": peak_rss_mb,
            "timestamp_utc": val_report.timestamp_utc,
        }
        es_path.write_text(json.dumps(exec_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        exported = {
            "partition_audit_json": str(pa_path),
            "leakage_audit_json": str(la_path),
            "partition_validation_report_md": str(md_path),
            "input_integrity_audit_json": str(ia_path),
            "execution_summary_json": str(es_path),
            "provenance_json": str(pr_path),
            "runtime_metrics_json": str(rm_path),
        }
        exported.update(export_distribution_artifacts(dist_report, out))

    return {
        "validation_report": val_report,
        "leakage_audit": leakage_payload,
        "client_distribution": dist_report,
        "input_integrity": checksum_audit,
        "runtime_seconds": runtime_sec,
        "peak_rss_mb": peak_rss_mb,
        "exported_files": exported,
    }
