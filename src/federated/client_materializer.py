"""Memory-bounded real-data client materializer for SGOD-P2-W05-B2 (REQ-05).

Maps B1 0-based packed int64 client keys ((source_id << 32) | source_line)
to canonical hcrl_frame_18 float32 feature shards and int64 labels via a
single-pass streaming scan of raw HCRL files, using numpy memmap output files
to keep resident RAM bounded.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.federated.packed_validator import (
    DEFAULT_CLASSES,
    DEFAULT_SOURCES,
    DEFAULT_SPLITS,
    _get_peak_rss_mb,
    compute_index_fingerprint_sha256,
    compute_membership_hash_sha256,
)
from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID

CSV_ATTACK_TYPES: Dict[str, str] = {
    "DoS_dataset.csv": "dos",
    "Fuzzy_dataset.csv": "fuzzy",
    "gear_dataset.csv": "gear",
    "RPM_dataset.csv": "rpm",
}
NORMAL_SOURCE = "normal_run_data.txt"
HEX_ID_RE = re.compile(r"^[0-9a-fA-F]+$")
HEX_BYTE_RE = re.compile(r"^[0-9a-fA-F]{1,2}$")
NORMAL_LINE_RE = re.compile(
    r"^\s*Timestamp:\s*([0-9]+(?:\.[0-9]+)?)\s+ID:\s*([0-9a-fA-F]+)\s+\S+\s+DLC:\s*([0-9]+)(?:\s+(.*?))?\s*$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def convert_c1_line_to_b1(line_1based: int) -> int:
    """Convert C1/C2 1-based source_line to canonical B1/B2 0-based source_line."""
    if isinstance(line_1based, bool) or not isinstance(line_1based, int) or line_1based < 1:
        raise ValueError(f"1-based source_line must be an int >= 1, got {line_1based!r}")
    return line_1based - 1


def _close_memmap(arr: np.ndarray) -> None:
    """Flush and close underlying mmap handle on Windows before directory rename."""
    if isinstance(arr, np.memmap):
        arr.flush()
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_raw_hcrl_line(
    raw_line: str,
    source_name: str,
    line_number: int,
) -> Tuple[np.ndarray, int, int]:
    """Parse one physical HCRL line (0-based) into (hcrl_frame_18 float32, binary_y, cls_y).

    Raises ValueError on any malformed or ambiguous field (fail-closed).
    """
    text = raw_line.strip()
    if not text:
        raise ValueError(f"{source_name}:{line_number}: empty line")

    if source_name == NORMAL_SOURCE:
        m = NORMAL_LINE_RE.fullmatch(text)
        if not m:
            raise ValueError(f"{source_name}:{line_number}: invalid normal TXT format")
        ts_str, can_id_str, dlc_str, payload_text = m.groups()
        payload_tokens = (payload_text or "").split()
        flag = "R"
        binary_y = 0
        cls_y = 0
    elif source_name in CSV_ATTACK_TYPES:
        try:
            fields = next(csv.reader([text], strict=True))
        except csv.Error as exc:
            raise ValueError(f"{source_name}:{line_number}: invalid CSV ({exc})") from exc
        if len(fields) < 4:
            raise ValueError(f"{source_name}:{line_number}: missing CSV fields")
        ts_str, can_id_str, dlc_str = fields[0].strip(), fields[1].strip(), fields[2].strip()
        try:
            dlc_probe = int(dlc_str)
        except ValueError as exc:
            raise ValueError(f"{source_name}:{line_number}: invalid DLC {dlc_str!r}") from exc
        flag_idx = 3 + dlc_probe
        if flag_idx >= len(fields):
            raise ValueError(f"{source_name}:{line_number}: missing flag at index {flag_idx}")
        payload_tokens = [f.strip() for f in fields[3:flag_idx]]
        flag = fields[flag_idx].strip().upper()
        if flag not in {"R", "T"}:
            raise ValueError(f"{source_name}:{line_number}: invalid flag {flag!r}")
        binary_y = 1 if flag == "T" else 0
        cls_y = DEFAULT_CLASSES.index(CSV_ATTACK_TYPES[source_name]) if binary_y == 1 else 0
    else:
        raise ValueError(f"Unknown source file: {source_name!r}")

    try:
        ts = float(ts_str)
    except ValueError as exc:
        raise ValueError(f"{source_name}:{line_number}: invalid timestamp {ts_str!r}") from exc
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"{source_name}:{line_number}: non-finite or negative timestamp {ts}")

    if not HEX_ID_RE.fullmatch(can_id_str):
        raise ValueError(f"{source_name}:{line_number}: invalid hex CAN ID {can_id_str!r}")
    can_id_int = int(can_id_str, 16)
    if can_id_int < 0 or can_id_int > 0x1FFFFFFF:
        raise ValueError(f"{source_name}:{line_number}: CAN ID out of 29-bit range: {can_id_int}")

    try:
        dlc = int(dlc_str)
    except ValueError as exc:
        raise ValueError(f"{source_name}:{line_number}: invalid DLC {dlc_str!r}") from exc
    if dlc < 0 or dlc > 8:
        raise ValueError(f"{source_name}:{line_number}: DLC out of [0, 8]: {dlc}")
    if len(payload_tokens) != dlc:
        raise ValueError(
            f"{source_name}:{line_number}: payload count {len(payload_tokens)} != DLC {dlc}"
        )

    feat = np.zeros(len(FRAME_FEATURES_WITH_ID), dtype=np.float32)
    feat[0] = np.float32(can_id_int)
    feat[1] = np.float32(dlc)
    for i, tok in enumerate(payload_tokens):
        if not HEX_BYTE_RE.fullmatch(tok):
            raise ValueError(f"{source_name}:{line_number}: invalid hex byte {tok!r} at data_{i}")
        feat[2 + i] = np.float32(int(tok, 16))
        feat[10 + i] = np.float32(1.0)

    return feat, binary_y, cls_y


@dataclass(frozen=True)
class LoadedIndex:
    """Sorted packed index.npz arrays for O(log N) membership & label lookup."""

    sorted_keys: np.ndarray
    sorted_split: np.ndarray
    sorted_label: np.ndarray
    sorted_cls: np.ndarray
    fingerprint_sha256: str
    total_rows: int
    train_rows: int


def load_validated_index(
    index_npz_path: Path,
    *,
    expected_fingerprint: Optional[str] = None,
) -> LoadedIndex:
    """Load index.npz and return sorted packed arrays after strict schema validation."""
    if not index_npz_path.is_file():
        raise FileNotFoundError(f"Index file not found: {index_npz_path}")

    with np.load(index_npz_path, allow_pickle=False) as z:
        required = ("src", "line", "label", "cls", "split")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f"index.npz missing required arrays: {missing}")
        src = np.asarray(z["src"], dtype=np.uint8)
        line = np.asarray(z["line"], dtype=np.int32)
        label = np.asarray(z["label"], dtype=np.uint8)
        cls = np.asarray(z["cls"], dtype=np.uint8)
        split = np.asarray(z["split"], dtype=np.uint8)

    n = len(src)
    if any(arr.ndim != 1 or len(arr) != n for arr in (src, line, label, cls, split)):
        raise ValueError("index.npz arrays must be 1-D with identical lengths")
    if n == 0:
        raise ValueError("index.npz is empty")
    if int(src.max()) >= len(DEFAULT_SOURCES) or int(line.min()) < 0:
        raise ValueError("index.npz contains out-of-range src or negative 0-based line")
    if int(split.max()) >= len(DEFAULT_SPLITS) or int(label.max()) > 1 or int(cls.max()) >= len(DEFAULT_CLASSES):
        raise ValueError("index.npz contains invalid split, label, or cls code")

    fingerprint = compute_index_fingerprint_sha256(src, line, split, cls)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint.lower():
        raise ValueError(
            f"index.npz fingerprint mismatch: expected {expected_fingerprint}, got {fingerprint}"
        )

    packed = (src.astype(np.int64) << 32) | line.astype(np.int64)
    order = np.argsort(packed, kind="mergesort")
    sorted_keys = packed[order]
    if n > 1 and bool(np.any(np.diff(sorted_keys) == 0)):
        raise ValueError("index.npz contains duplicate (src, line) observation keys")

    train_rows = int(np.sum(split == 0))
    return LoadedIndex(
        sorted_keys=sorted_keys,
        sorted_split=split[order],
        sorted_label=label[order],
        sorted_cls=cls[order],
        fingerprint_sha256=fingerprint,
        total_rows=n,
        train_rows=train_rows,
    )


def _verify_b1_checksums(scenario_dir: Path) -> None:
    cs_path = scenario_dir / "checksums.sha256"
    if not cs_path.is_file():
        return
    for raw_line in cs_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed checksums.sha256 line: {line!r}")
        expected_hash, rel_name = parts[0].lower(), parts[-1].lstrip("*")
        if not _SHA256_RE.fullmatch(expected_hash):
            raise ValueError(f"Invalid SHA-256 digest in checksums.sha256: {expected_hash!r}")
        target = (scenario_dir / rel_name).resolve()
        if scenario_dir.resolve() not in target.parents or not target.is_file():
            raise ValueError(f"Invalid or missing file in checksums.sha256: {rel_name!r}")
        actual = _sha256_file(target)
        if actual != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_name}: expected {expected_hash}, got {actual}")


def _deterministic_sample_keys(keys: np.ndarray, max_rows: int) -> np.ndarray:
    """Select up to max_rows keys deterministically across the sorted array."""
    if len(keys) <= max_rows:
        return keys
    idx = np.linspace(0, len(keys) - 1, num=max_rows, dtype=np.int64)
    idx = np.unique(idx)
    return keys[idx]


def _validate_and_collect_clients(
    scenario_dir: Path,
    loaded_index: LoadedIndex,
    *,
    allow_empty_client: bool = False,
    expected_dataset_hash: Optional[str] = None,
    client_ids_filter: Optional[Sequence[str]] = None,
    sample_per_client: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Tuple[str, np.ndarray, np.ndarray]]]:
    """Validate B1 partition_map + client_*.npy against index.npz (fail-closed)."""
    pm_path = scenario_dir / "partition_map.json"
    if not pm_path.is_file():
        raise FileNotFoundError(f"partition_map.json not found: {pm_path}")
    pm = json.loads(pm_path.read_text(encoding="utf-8"))

    if expected_dataset_hash is not None:
        actual_dh = (pm.get("dataset") or {}).get("dataset_identity_hash")
        if actual_dh != expected_dataset_hash:
            raise ValueError(f"dataset_identity_hash mismatch: expected {expected_dataset_hash}, got {actual_dh}")

    pm_fp = pm.get("input_index_fingerprint_sha256")
    if pm_fp is not None and pm_fp.lower() != loaded_index.fingerprint_sha256:
        raise ValueError(
            f"partition_map fingerprint {pm_fp} != index.npz fingerprint {loaded_index.fingerprint_sha256}"
        )

    _verify_b1_checksums(scenario_dir)

    clients_meta = pm.get("clients")
    if not isinstance(clients_meta, list) or not clients_meta:
        raise ValueError("partition_map.json has no clients")

    all_seen_keys: List[np.ndarray] = []
    selected: List[Tuple[str, np.ndarray, np.ndarray]] = []
    filter_set = set(client_ids_filter) if client_ids_filter is not None else None

    for c_meta in clients_meta:
        cid = str(c_meta.get("client_id", "")).strip()
        if not cid:
            raise ValueError("partition_map.json contains empty client_id")
        c_file = c_meta.get("file")
        if not isinstance(c_file, str) or not c_file.strip():
            raise ValueError(f"Client {cid!r} missing 'file' field")
        npy_path = (scenario_dir / c_file).resolve()
        if scenario_dir.resolve() not in npy_path.parents or not npy_path.is_file():
            raise FileNotFoundError(f"Missing client key file for {cid}: {npy_path}")

        keys = np.load(npy_path, allow_pickle=False)
        if keys.ndim != 1 or keys.dtype != np.int64:
            raise ValueError(f"Client {cid} keys must be 1-D int64, got {keys.shape} {keys.dtype}")
        if len(keys) == 0:
            if not allow_empty_client:
                raise ValueError(f"Empty client partition rejected: {cid}")
        elif len(keys) > 1 and bool(np.any(np.diff(keys) <= 0)):
            if bool(np.any(np.diff(np.sort(keys)) == 0)):
                raise ValueError(f"Intra-client duplicate keys detected in {cid}")
            raise ValueError(f"Client {cid} keys are not strictly sorted ascending")

        decl_rows = c_meta.get("rows")
        if decl_rows is not None and int(decl_rows) != len(keys):
            raise ValueError(f"Client {cid} declared rows={decl_rows} != actual={len(keys)}")
        decl_hash = c_meta.get("membership_hash_sha256")
        if decl_hash is not None and compute_membership_hash_sha256(keys) != decl_hash.lower():
            raise ValueError(f"Client {cid} membership_hash_sha256 mismatch")

        if len(keys) > 0:
            pos = np.searchsorted(loaded_index.sorted_keys, keys)
            in_bounds = pos < len(loaded_index.sorted_keys)
            matched = np.zeros(len(keys), dtype=bool)
            matched[in_bounds] = loaded_index.sorted_keys[pos[in_bounds]] == keys[in_bounds]
            if not bool(np.all(matched)):
                unk = int(np.sum(~matched))
                raise ValueError(f"Client {cid} contains {unk} unknown observation keys not in index.npz")

            splits = loaded_index.sorted_split[pos]
            if bool(np.any(splits != 0)):
                bad_counts = {
                    DEFAULT_SPLITS[s]: int(np.sum(splits == s))
                    for s in range(1, len(DEFAULT_SPLITS))
                    if np.any(splits == s)
                }
                raise ValueError(f"Split leakage detected in client {cid}: {bad_counts}")

        all_seen_keys.append(keys)

        if filter_set is None or cid in filter_set:
            eff_keys = _deterministic_sample_keys(keys, sample_per_client) if sample_per_client else keys
            if len(eff_keys) > 0:
                eff_pos = np.searchsorted(loaded_index.sorted_keys, eff_keys)
                eff_cls = loaded_index.sorted_cls[eff_pos].astype(np.int64)
            else:
                eff_cls = np.zeros((0,), dtype=np.int64)
            selected.append((cid, eff_keys, eff_cls))

    # Cross-client overlap check across all clients in partition_map
    non_empty = [k for k in all_seen_keys if len(k) > 0]
    if len(non_empty) > 1:
        combined = np.sort(np.concatenate(non_empty))
        if bool(np.any(np.diff(combined) == 0)):
            raise ValueError("Cross-client overlap detected across partition_map clients")

    if filter_set is not None and len(selected) != len(filter_set):
        found = {cid for cid, _, _ in selected}
        raise ValueError(f"Requested client_ids not found: {sorted(filter_set - found)}")

    return pm, selected


def materialize_b1_scenario(
    raw_dir: Path | str,
    b1_scenario_dir: Path | str,
    index_npz_path: Path | str,
    output_dir: Path | str,
    *,
    client_ids: Optional[Sequence[str]] = None,
    sample_per_client: Optional[int] = None,
    allow_empty_client: bool = False,
    expected_dataset_hash: Optional[str] = None,
    overwrite: bool = False,
    chunk_log_interval: int = 500_000,
) -> Dict[str, Any]:
    """Stream raw HCRL files once and materialize per-client hcrl_frame_18 shards.

    Writes canonical multiclass labels (0..4) in y.npy so binary labels can be
    derived as (y != 0) without duplicating X.npy features.
    """
    t0 = time.perf_counter()
    raw_path = Path(raw_dir)
    scenario_path = Path(b1_scenario_dir)
    idx_path = Path(index_npz_path)
    out_path = Path(output_dir)

    if sample_per_client is not None and sample_per_client < 1:
        raise ValueError("sample_per_client must be >= 1 when provided")

    loaded_index = load_validated_index(idx_path)
    pm, clients = _validate_and_collect_clients(
        scenario_path,
        loaded_index,
        allow_empty_client=allow_empty_client,
        expected_dataset_hash=expected_dataset_hash,
        client_ids_filter=client_ids,
        sample_per_client=sample_per_client,
    )

    out_path.mkdir(parents=True, exist_ok=True)
    n_features = len(FRAME_FEATURES_WITH_ID)

    # Prepare atomic temporary memmap targets per selected client
    tmp_dirs: List[Path] = []
    final_dirs: List[Path] = []
    x_mmaps: List[np.ndarray] = []
    y_mmaps: List[np.ndarray] = []
    k_mmaps: List[np.ndarray] = []

    try:
        for cid, keys, _ in clients:
            final_dir = out_path / cid
            if final_dir.exists():
                if not overwrite:
                    raise FileExistsError(f"Output client directory already exists: {final_dir}")
                shutil.rmtree(final_dir)
            tmp_dir = out_path / f".tmp_{cid}_{int(time.time() * 1000)}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_dirs.append(tmp_dir)
            final_dirs.append(final_dir)

            n_rows = len(keys)
            x_mm = np.lib.format.open_memmap(
                tmp_dir / "X.npy", mode="w+", dtype=np.float32, shape=(n_rows, n_features)
            )
            y_mm = np.lib.format.open_memmap(
                tmp_dir / "y.npy", mode="w+", dtype=np.int64, shape=(n_rows,)
            )
            k_mm = np.lib.format.open_memmap(
                tmp_dir / "keys.npy", mode="w+", dtype=np.int64, shape=(n_rows,)
            )
            if n_rows > 0:
                k_mm[:] = keys
            x_mmaps.append(x_mm)
            y_mmaps.append(y_mm)
            k_mmaps.append(k_mm)

        # Group requested (source_line, client_idx, local_idx) per source_id
        for sid, source_name in enumerate(DEFAULT_SOURCES):
            per_client_targets: List[Tuple[np.ndarray, np.ndarray, int]] = []
            for c_idx, (_, keys, _) in enumerate(clients):
                if len(keys) == 0:
                    continue
                s_ids = keys >> 32
                mask = s_ids == sid
                if bool(np.any(mask)):
                    local_idx = np.nonzero(mask)[0].astype(np.int64)
                    lines = (keys[mask] & 0xFFFFFFFF).astype(np.int64)
                    per_client_targets.append((lines, local_idx, c_idx))

            if not per_client_targets:
                continue

            src_file = raw_path / source_name
            if not src_file.is_file():
                raise FileNotFoundError(f"Raw HCRL file not found: {src_file}")

            # Build merged sorted schedule for single-pass streaming of src_file
            all_lines = np.concatenate([t[0] for t in per_client_targets])
            all_lidx = np.concatenate([t[1] for t in per_client_targets])
            all_cidx = np.concatenate(
                [np.full(len(t[0]), t[2], dtype=np.int64) for t in per_client_targets]
            )
            order = np.argsort(all_lines, kind="mergesort")
            sched_lines = all_lines[order]
            sched_lidx = all_lidx[order]
            sched_cidx = all_cidx[order]

            ptr = 0
            total_sched = len(sched_lines)
            last_line_seen = -1
            with src_file.open("r", encoding="utf-8", errors="strict") as fh:
                for line_no, raw_line in enumerate(fh):
                    last_line_seen = line_no
                    if ptr >= total_sched:
                        break
                    if line_no != int(sched_lines[ptr]):
                        continue
                    feat, _, cls_y = parse_raw_hcrl_line(raw_line, source_name, line_no)
                    while ptr < total_sched and int(sched_lines[ptr]) == line_no:
                        c_idx = int(sched_cidx[ptr])
                        l_idx = int(sched_lidx[ptr])
                        x_mmaps[c_idx][l_idx] = feat
                        y_mmaps[c_idx][l_idx] = cls_y
                        ptr += 1

            if ptr < total_sched:
                missing_line = int(sched_lines[ptr])
                raise ValueError(
                    f"Missing source_line {missing_line} in {source_name} (file has {last_line_seen + 1} lines)"
                )

        # Flush memmaps and write per-client manifests atomically
        client_summaries: List[Dict[str, Any]] = []
        for idx, (cid, keys, exp_cls) in enumerate(clients):
            x_mmaps[idx].flush()
            y_mmaps[idx].flush()
            k_mmaps[idx].flush()

            y_arr = np.asarray(y_mmaps[idx], dtype=np.int64)
            if not np.array_equal(y_arr, exp_cls):
                mismatches = int(np.sum(y_arr != exp_cls))
                raise ValueError(
                    f"Label mismatch during materialization for client {cid}: {mismatches} rows differ from index.npz"
                )

            class_counts = {
                cls_name: int(np.sum(y_arr == cls_id))
                for cls_id, cls_name in enumerate(DEFAULT_CLASSES)
            }
            s_ids = (keys >> 32) if len(keys) > 0 else np.zeros((0,), dtype=np.int64)
            source_counts = {
                str(sid): int(np.sum(s_ids == sid)) for sid in range(len(DEFAULT_SOURCES))
            }

            tmp_dir = tmp_dirs[idx]
            manifest = {
                "schema_version": "1.0.0",
                "feature_profile": "hcrl_frame_18",
                "n_features": n_features,
                "feature_order": list(FRAME_FEATURES_WITH_ID),
                "task_mode": "multiclass",
                "num_classes": len(DEFAULT_CLASSES),
                "class_order": list(DEFAULT_CLASSES),
                "binary_derivation": "binary_y = (y != 0).astype(int64)",
                "source_line_base": 0,
                "key_encoding": "int64 = (source_id << 32) | source_line (0-based)",
                "scenario": pm.get("scenario"),
                "client_id": cid,
                "num_samples": int(len(keys)),
                "is_sampled_smoke": sample_per_client is not None,
                "sample_per_client_cap": sample_per_client,
                "class_counts": class_counts,
                "source_counts": source_counts,
                "dataset_identity_hash": (pm.get("dataset") or {}).get("dataset_identity_hash"),
                "input_index_fingerprint_sha256": loaded_index.fingerprint_sha256,
                "membership_hash_sha256": compute_membership_hash_sha256(keys),
                "artifact_sha256": {
                    "X.npy": _sha256_file(tmp_dir / "X.npy"),
                    "y.npy": _sha256_file(tmp_dir / "y.npy"),
                    "keys.npy": _sha256_file(tmp_dir / "keys.npy"),
                },
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (tmp_dir / "client_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

            # Release memmap handles before atomic rename on Windows
            _close_memmap(x_mmaps[idx])
            _close_memmap(y_mmaps[idx])
            _close_memmap(k_mmaps[idx])
            x_mmaps[idx] = np.empty(0)
            y_mmaps[idx] = np.empty(0)
            k_mmaps[idx] = np.empty(0)

            tmp_dir.rename(final_dirs[idx])
            client_summaries.append(
                {
                    "client_id": cid,
                    "num_samples": manifest["num_samples"],
                    "class_counts": class_counts,
                    "output_dir": str(final_dirs[idx]),
                }
            )

    except Exception:
        # Clean up any leftover temporary directories on failure
        x_mmaps.clear()
        y_mmaps.clear()
        k_mmaps.clear()
        for td in tmp_dirs:
            if td.exists():
                shutil.rmtree(td, ignore_errors=True)
        raise

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "status": "PASS",
        "scenario": pm.get("scenario"),
        "is_sampled_smoke": sample_per_client is not None,
        "clients_materialized": len(client_summaries),
        "total_rows_materialized": sum(c["num_samples"] for c in client_summaries),
        "elapsed_seconds": elapsed,
        "peak_rss_mb": _get_peak_rss_mb(),
        "clients": client_summaries,
    }
