"""Strict label-alignment verification for materialized client shards (SGOD-P2-W05-B2)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from src.federated.client_materializer import LoadedIndex, load_validated_index
from src.federated.contracts import ValidationStatus
from src.federated.packed_validator import DEFAULT_CLASSES, DEFAULT_SOURCES, DEFAULT_SPLITS
from src.preprocessing.feature_extraction import FRAME_FEATURES_WITH_ID


@dataclass
class AlignmentCheck:
    """Single label-alignment verification check result."""

    check_id: str
    status: str
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)


def verify_client_label_alignment(
    client_dir: Path | str,
    *,
    index_npz_path: Optional[Path | str] = None,
    loaded_index: Optional[LoadedIndex] = None,
    partition_map_client_meta: Optional[Mapping[str, Any]] = None,
    expected_client_keys_path: Optional[Path | str] = None,
    raw_label_oracle: Optional[Mapping[int, int]] = None,
    expected_num_classes: int = 5,
) -> Dict[str, Any]:
    """Verify materialized client features/labels/keys against authoritative B1/index evidence.

    Never silently repairs mismatches. Returns overall status PASS, FAIL, or NOT_VERIFIABLE.
    """
    cdir = Path(client_dir)
    checks: List[AlignmentCheck] = []

    req_files = ("X.npy", "y.npy", "keys.npy", "client_manifest.json")
    missing = [name for name in req_files if not (cdir / name).is_file()]
    if missing:
        checks.append(
            AlignmentCheck("LA01", ValidationStatus.FAIL.value, f"Missing materialized files: {missing}")
        )
        return _build_result(cdir.name, checks)

    manifest = json.loads((cdir / "client_manifest.json").read_text(encoding="utf-8"))
    x = np.load(cdir / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(cdir / "y.npy", mmap_mode="r", allow_pickle=False)
    keys = np.load(cdir / "keys.npy", mmap_mode="r", allow_pickle=False)

    n_feat = len(FRAME_FEATURES_WITH_ID)
    if x.ndim != 2 or x.shape[1] != n_feat or x.dtype != np.float32:
        checks.append(
            AlignmentCheck(
                "LA01",
                ValidationStatus.FAIL.value,
                f"Invalid X.npy shape/dtype: {x.shape} {x.dtype}, expected (N, {n_feat}) float32",
            )
        )
        return _build_result(manifest.get("client_id", cdir.name), checks)

    n = int(x.shape[0])
    if y.shape != (n,) or y.dtype != np.int64 or keys.shape != (n,) or keys.dtype != np.int64:
        checks.append(
            AlignmentCheck(
                "LA01",
                ValidationStatus.FAIL.value,
                f"Length/dtype mismatch: X={x.shape}, y={y.shape} {y.dtype}, keys={keys.shape} {keys.dtype}",
            )
        )
        return _build_result(manifest.get("client_id", cdir.name), checks)

    if manifest.get("feature_order") != list(FRAME_FEATURES_WITH_ID) or manifest.get("num_classes") != expected_num_classes:
        checks.append(
            AlignmentCheck(
                "LA01",
                ValidationStatus.FAIL.value,
                "Manifest feature_order or num_classes disagrees with authoritative contract",
            )
        )
        return _build_result(manifest.get("client_id", cdir.name), checks)

    # Chunked finiteness check on X
    for start in range(0, n, 65_536):
        if not bool(np.isfinite(x[start : start + 65_536]).all()):
            checks.append(
                AlignmentCheck("LA01", ValidationStatus.FAIL.value, "Non-finite values in X.npy")
            )
            return _build_result(manifest.get("client_id", cdir.name), checks)

    checks.append(
        AlignmentCheck("LA01", ValidationStatus.PASS.value, f"Validated shapes/dtypes for {n} rows")
    )

    # LA02: Ordering, duplicates, and optional raw client_k.npy key match
    keys_arr = np.asarray(keys, dtype=np.int64)
    if n > 1 and bool(np.any(np.diff(keys_arr) <= 0)):
        checks.append(
            AlignmentCheck(
                "LA02",
                ValidationStatus.FAIL.value,
                "keys.npy is not strictly ascending or contains duplicates",
            )
        )
    elif expected_client_keys_path is not None and not manifest.get("is_sampled_smoke", False):
        raw_keys = np.load(Path(expected_client_keys_path), allow_pickle=False)
        if not np.array_equal(keys_arr, raw_keys):
            checks.append(
                AlignmentCheck(
                    "LA02",
                    ValidationStatus.FAIL.value,
                    "keys.npy does not match expected client_*.npy keys",
                )
            )
        else:
            checks.append(
                AlignmentCheck("LA02", ValidationStatus.PASS.value, "Strict ascending key order & B1 key match")
            )
    else:
        checks.append(
            AlignmentCheck("LA02", ValidationStatus.PASS.value, "Strict ascending key order verified")
        )

    # LA05: Global class ID bounds (no local remapping)
    y_arr = np.asarray(y, dtype=np.int64)
    if n > 0 and (int(y_arr.min()) < 0 or int(y_arr.max()) >= expected_num_classes):
        checks.append(
            AlignmentCheck(
                "LA05",
                ValidationStatus.FAIL.value,
                f"Invalid class IDs outside [0, {expected_num_classes - 1}]: min={int(y_arr.min())}, max={int(y_arr.max())}",
            )
        )
    else:
        class_counts = {
            cls_name: int(np.sum(y_arr == cls_id))
            for cls_id, cls_name in enumerate(DEFAULT_CLASSES[:expected_num_classes])
        }
        missing_classes = [c for c, cnt in class_counts.items() if cnt == 0]
        checks.append(
            AlignmentCheck(
                "LA05",
                ValidationStatus.PASS.value,
                f"Global class IDs [0..{expected_num_classes - 1}] preserved; missing_classes={missing_classes}",
                metrics={"class_counts": class_counts, "missing_classes": missing_classes},
            )
        )

    # LA03 & LA04: Index membership (train-only) and authoritative label alignment
    idx_obj = loaded_index
    if idx_obj is None and index_npz_path is not None:
        if Path(index_npz_path).is_file():
            idx_obj = load_validated_index(Path(index_npz_path))

    if idx_obj is None:
        checks.append(
            AlignmentCheck(
                "LA03",
                ValidationStatus.NOT_VERIFIABLE.value,
                "Authoritative index.npz not provided; cannot verify train-only membership",
            )
        )
        checks.append(
            AlignmentCheck(
                "LA04",
                ValidationStatus.NOT_VERIFIABLE.value,
                "Authoritative index.npz not provided; cannot verify row-for-row label alignment",
            )
        )
    elif n == 0:
        checks.append(AlignmentCheck("LA03", ValidationStatus.PASS.value, "Empty client: 0 leakage"))
        checks.append(AlignmentCheck("LA04", ValidationStatus.PASS.value, "Empty client: 0 mismatches"))
    else:
        pos = np.searchsorted(idx_obj.sorted_keys, keys_arr)
        in_bounds = pos < len(idx_obj.sorted_keys)
        matched = np.zeros(n, dtype=bool)
        matched[in_bounds] = idx_obj.sorted_keys[pos[in_bounds]] == keys_arr[in_bounds]
        unknown_count = int(np.sum(~matched))
        if unknown_count > 0:
            checks.append(
                AlignmentCheck(
                    "LA03",
                    ValidationStatus.FAIL.value,
                    f"{unknown_count} keys not found in authoritative index.npz",
                )
            )
            checks.append(
                AlignmentCheck(
                    "LA04",
                    ValidationStatus.FAIL.value,
                    "Cannot align labels for unknown keys",
                )
            )
        else:
            splits = idx_obj.sorted_split[pos]
            non_train = int(np.sum(splits != 0))
            if non_train > 0:
                bad = {
                    DEFAULT_SPLITS[s]: int(np.sum(splits == s))
                    for s in range(1, len(DEFAULT_SPLITS))
                    if np.any(splits == s)
                }
                checks.append(
                    AlignmentCheck(
                        "LA03",
                        ValidationStatus.FAIL.value,
                        f"Split leakage detected: {non_train} non-train rows ({bad})",
                    )
                )
            else:
                checks.append(
                    AlignmentCheck("LA03", ValidationStatus.PASS.value, f"100% train-only ({n}/{n})")
                )

            exp_cls = idx_obj.sorted_cls[pos].astype(np.int64)
            exp_bin = idx_obj.sorted_label[pos].astype(np.int64)
            cls_mismatch = int(np.sum(y_arr != exp_cls))
            bin_mismatch = int(np.sum((y_arr != 0).astype(np.int64) != exp_bin))
            if cls_mismatch > 0 or bin_mismatch > 0:
                checks.append(
                    AlignmentCheck(
                        "LA04",
                        ValidationStatus.FAIL.value,
                        f"Label mismatch: cls_mismatch={cls_mismatch}, binary_mismatch={bin_mismatch}",
                        metrics={"cls_mismatch": cls_mismatch, "binary_mismatch": bin_mismatch},
                    )
                )
            else:
                checks.append(
                    AlignmentCheck(
                        "LA04",
                        ValidationStatus.PASS.value,
                        f"100% label alignment verified ({n}/{n} multiclass & binary)",
                        metrics={"verified_rows": n},
                    )
                )

    # LA06: Reconcile counts against partition_map_client_meta
    if partition_map_client_meta is None:
        checks.append(
            AlignmentCheck(
                "LA06",
                ValidationStatus.NOT_VERIFIABLE.value,
                "partition_map client metadata not provided",
            )
        )
    else:
        actual_cls = {
            c: int(np.sum(y_arr == i)) for i, c in enumerate(DEFAULT_CLASSES[:expected_num_classes])
        }
        s_ids = (keys_arr >> 32) if n > 0 else np.zeros((0,), dtype=np.int64)
        actual_src = {str(s): int(np.sum(s_ids == s)) for s in range(len(DEFAULT_SOURCES))}
        if manifest.get("is_sampled_smoke", False):
            # Sampled smoke: reconcile manifest counts against computed array counts
            if manifest.get("class_counts") != actual_cls or manifest.get("source_counts") != actual_src:
                checks.append(
                    AlignmentCheck(
                        "LA06",
                        ValidationStatus.FAIL.value,
                        "Sampled manifest counts disagree with materialized arrays",
                    )
                )
            else:
                checks.append(
                    AlignmentCheck(
                        "LA06",
                        ValidationStatus.PASS.value,
                        f"Sampled smoke counts consistent ({n} rows)",
                    )
                )
        else:
            exp_rows = partition_map_client_meta.get("rows")
            exp_cls_map = partition_map_client_meta.get("rows_by_class")
            exp_src_map = partition_map_client_meta.get("rows_by_source_id")
            if exp_rows != n or exp_cls_map != actual_cls or exp_src_map != actual_src:
                checks.append(
                    AlignmentCheck(
                        "LA06",
                        ValidationStatus.FAIL.value,
                        "Full materialization counts disagree with B1 partition_map.json",
                    )
                )
            else:
                checks.append(
                    AlignmentCheck(
                        "LA06",
                        ValidationStatus.PASS.value,
                        f"100% reconciled with B1 partition_map.json ({n} rows)",
                    )
                )

    # LA07: Optional raw-label oracle spot/full check
    if raw_label_oracle is not None and n > 0:
        oracle_mismatches = 0
        for i, key in enumerate(keys_arr):
            k_int = int(key)
            if k_int in raw_label_oracle and int(raw_label_oracle[k_int]) != int(y_arr[i]):
                oracle_mismatches += 1
        if oracle_mismatches > 0:
            checks.append(
                AlignmentCheck(
                    "LA07",
                    ValidationStatus.FAIL.value,
                    f"{oracle_mismatches} rows disagree with raw_label_oracle",
                )
            )
        else:
            checks.append(
                AlignmentCheck(
                    "LA07",
                    ValidationStatus.PASS.value,
                    "Materialized labels match raw_label_oracle 100%",
                )
            )

    return _build_result(manifest.get("client_id", cdir.name), checks, extra={"num_samples": n, "class_counts": manifest.get("class_counts")})


def _build_result(
    client_id: str,
    checks: List[AlignmentCheck],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    statuses = [c.status for c in checks]
    if ValidationStatus.FAIL.value in statuses:
        overall = ValidationStatus.FAIL.value
    elif ValidationStatus.NOT_VERIFIABLE.value in statuses:
        overall = ValidationStatus.NOT_VERIFIABLE.value
    else:
        overall = ValidationStatus.PASS.value

    res: Dict[str, Any] = {
        "client_id": client_id,
        "overall_status": overall,
        "checks": [
            {"check_id": c.check_id, "status": c.status, "detail": c.detail, "metrics": c.metrics}
            for c in checks
        ],
    }
    if extra:
        res.update(extra)
    return res
