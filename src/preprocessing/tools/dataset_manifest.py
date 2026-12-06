#!/usr/bin/env python3
"""
dataset_manifest.py — SGOD-P1-W03-B2  F3: Dataset Versioning
==============================================================
Tạo dataset manifest với SHA-256 cho 5 raw files, schema version,
feature version, preprocessing config hash và code provenance.

Usage:
    python -m src.preprocessing.tools.dataset_manifest --data-dir D:\\SGOD\\SGOD-B2 --out results/preprocessing/week03/dataset_manifest.json

NOTE:
    Dataset identity hash KHÔNG bao gồm generation_timestamp hay absolute path.
    Chỉ bao gồm: file hashes, schema_version, feature_version, config_hash, commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Constants — phải đồng bộ với pipeline.py và feature_extraction.py
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "v1"
SCHEMA_HASH_INPUT = (
    "timestamp|can_id|dlc|data_0|data_1|data_2|data_3|"
    "data_4|data_5|data_6|data_7|flag_raw|label|attack_type|"
    "source_file|source_line"
)

FEATURE_VERSION = "v1"
# Canonical feature order — Baseline-A (23) và Baseline-B (22)
BASELINE_A_FEATURES = [
    "can_id_int", "dlc",
    "data_0", "data_1", "data_2", "data_3",
    "data_4", "data_5", "data_6", "data_7",
    "payload_mask_0", "payload_mask_1", "payload_mask_2", "payload_mask_3",
    "payload_mask_4", "payload_mask_5", "payload_mask_6", "payload_mask_7",
    "inter_arrival_time", "global_iat", "can_id_freq_1s",
    "rolling_mean_iat", "rolling_std_iat",
]  # 23 features

BASELINE_B_FEATURES = [f for f in BASELINE_A_FEATURES if f != "can_id_int"]  # 22 features

EXPECTED_FILES = [
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
    "normal_run_data.txt",
]

# PREPROCESSING CONFIG — phản ánh các hằng số trong split_strategy.py và pipeline.py
# (PENDING DEC-002/008 → ghi rõ trạng thái)
PREPROCESSING_CONFIG = {
    "seed": 42,
    "train_frac": 0.70,
    "val_frac": 0.15,
    "test_frac": 0.15,
    "gap_frac": 0.01,
    "shared_tail_policy": "exclude",           # DEC-002 PENDING
    "shared_tail_ts_start": 1_478_200_727.419470,
    "shared_tail_ts_end":   1_478_201_209.058944,
    "iat_scaler": "StandardScaler",            # DEC-007 USER_REPORTED_APPROVAL
    "nan_fill_strategy": "PENDING_DEC-008",    # DEC-008 PENDING
    "baseline_default": "baseline_a",          # DEC-007 USER_REPORTED_APPROVAL
    "pending_decisions": ["DEC-002", "DEC-008", "DEC-003", "DEC-004", "DEC-W03-04"],
}

# B1 SHA-256 reference values (từ SGOD-P1-W03-B1/results/validation_summary.json)
B1_SHA256_REFERENCE = {
    "DoS_dataset.csv":     "09bf3136647b1d846d13c374f26208f06ffeba18369093fc57c8076fc56b795e",
    "Fuzzy_dataset.csv":   "a0e78dff6365a1ad3d314973f1ac5879b57f9b80c40eb07b1e3bbe4aeddaecfe",
    "gear_dataset.csv":    "b4eba43605fff337117ff30e13c33f63b56eec3b00927c8bccb31192df3bee23",
    "RPM_dataset.csv":     "6718c6cb0a5fe6bdf0e966a680f1d6d7d79c063d603254d6118c16aaeb74974d",
    "normal_run_data.txt": "efbbafbf8e965c0d2f75eb97f1d118d0ae1c4b9f3077a6c4c000a26eb5be97ea",
}


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 1_048_576) -> str:
    """Stream-hash a file; returns hex digest."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_string(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_dict(d: dict) -> str:
    """Stable hash of a dict via sorted JSON."""
    return sha256_string(json.dumps(d, sort_keys=True, ensure_ascii=True))


def get_git_commit(repo_root: Path) -> dict:
    """Return current HEAD commit hash and working-tree status."""
    result = {"head_commit": "UNKNOWN", "working_tree_clean": None, "untracked_files": []}
    try:
        result["head_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True
        ).strip()
        lines = status.splitlines() if status else []
        tracked_changes = [l for l in lines if not l.startswith("??")]
        untracked = [l[3:].strip().strip('"') for l in lines if l.startswith("??")]
        result["working_tree_clean"] = len(tracked_changes) == 0
        result["untracked_files"] = untracked
    except Exception as e:
        result["git_error"] = str(e)
    return result


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------

def build_manifest(data_dir: Path, repo_root: Path) -> dict:
    """
    Build dataset manifest dict.
    Identity hash stable over: file_hashes + schema + features + config + commit.
    Does NOT include generation_timestamp or absolute paths in identity hash.
    """
    # 1. File hashes
    file_records: Dict[str, dict] = {}
    missing_files: List[str] = []
    for fname in EXPECTED_FILES:
        fpath = data_dir / fname
        if not fpath.exists():
            missing_files.append(fname)
            continue
        digest = sha256_file(fpath)
        size = fpath.stat().st_size
        b1_ref = B1_SHA256_REFERENCE.get(fname)
        matches_b1 = (digest == b1_ref) if b1_ref else None
        file_records[fname] = {
            "sha256": digest,
            "size_bytes": size,
            "size_mb": round(size / 1e6, 2),
            "size_mib": round(size / 1_048_576, 2),
            "b1_reference_sha256": b1_ref,
            "matches_b1_reference": matches_b1,
            "b1_reference_status": "PASS" if matches_b1 else ("FAIL" if b1_ref else "REFERENCE_UNAVAILABLE"),
        }

    if missing_files:
        raise FileNotFoundError(f"Missing raw files: {missing_files}")

    # 2. Schema hash
    schema_hash = sha256_string(SCHEMA_HASH_INPUT)

    # 3. Feature hash
    feature_hash_a = sha256_string("|".join(BASELINE_A_FEATURES))
    feature_hash_b = sha256_string("|".join(BASELINE_B_FEATURES))

    # 4. Config hash
    config_hash = sha256_dict(PREPROCESSING_CONFIG)

    # 5. Git provenance
    git_info = get_git_commit(repo_root)

    # 5b. Implementation fingerprint — SHA-256 of W03-B2 tool source files
    # NOTE: identity_hash is NOT changed (preserves compatibility).
    # This fingerprint documents untracked implementation files separately.
    _w03_tool_files = [
        "src/preprocessing/tools/dataset_manifest.py",
        "src/preprocessing/tools/split_manifest.py",
        "src/preprocessing/tools/leakage_audit.py",
        "src/preprocessing/tools/normalization_audit.py",
    ]
    impl_fingerprint_inputs: dict = {}
    for rel_path in _w03_tool_files:
        fp = repo_root / rel_path
        if fp.exists():
            impl_fingerprint_inputs[rel_path] = sha256_file(fp)
        else:
            impl_fingerprint_inputs[rel_path] = "FILE_MISSING"
    implementation_fingerprint = sha256_dict(impl_fingerprint_inputs)

    # 6. Dataset identity hash (stable — excludes timestamp and paths)
    identity_inputs = {
        "file_hashes": {k: v["sha256"] for k, v in file_records.items()},
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash,
        "feature_version": FEATURE_VERSION,
        "feature_hash_baseline_a": feature_hash_a,
        "feature_hash_baseline_b": feature_hash_b,
        "config_hash": config_hash,
        "code_commit": git_info["head_commit"],
    }
    dataset_identity_hash = sha256_dict(identity_inputs)

    manifest = {
        "manifest_version": "1.0",
        "task_id": "SGOD-P1-W03-B2",
        "dataset_name": "HCRL_Car-Hacking",
        "dataset_version": "v1",
        "dataset_identity_hash": dataset_identity_hash,
        "source_url": "https://ocslab.hksecurity.net/Dataset/car-hacking-dataset",
        "license_status": "PENDING_D1_MENTOR_CONFIRMATION",
        "generation_timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_files": file_records,
        "schema": {
            "version": SCHEMA_VERSION,
            "hash": schema_hash,
            "columns": SCHEMA_HASH_INPUT.split("|"),
            "note": "v1 = W01-B2 baseline (15 cols); v2 proposed (adds label_provenance, segment_id) — DEC-005 PENDING",
        },
        "features": {
            "version": FEATURE_VERSION,
            "baseline_a": {
                "count": len(BASELINE_A_FEATURES),
                "features": BASELINE_A_FEATURES,
                "hash": feature_hash_a,
            },
            "baseline_b": {
                "count": len(BASELINE_B_FEATURES),
                "features": BASELINE_B_FEATURES,
                "hash": feature_hash_b,
            },
        },
        "preprocessing_config": PREPROCESSING_CONFIG,
        "preprocessing_config_hash": config_hash,
        "code_provenance": {
            "head_commit": git_info["head_commit"],
            "base_commit": "8475375d0407401517f232e1209a2ba13bf452d7",
            "working_tree_has_tracked_changes": not git_info.get("working_tree_clean", True),
            "untracked_files_present": len(git_info.get("untracked_files", [])) > 0,
            "untracked_files": git_info.get("untracked_files", []),
            "note": "HEAD == base commit (no new commits). Untracked = reports/b2/week03/ and 'e main'. "
                    "Identity hash uses HEAD commit; untracked files NOT part of identity hash.",
        },
        "implementation_fingerprint": {
            "fingerprint": implementation_fingerprint,
            "method": "SHA-256(sorted JSON of {rel_path: sha256_file(path)} for W03 tool files)",
            "files": impl_fingerprint_inputs,
            "note": (
                "W03-B2 implementation files are untracked (not committed). "
                "HEAD commit alone does NOT represent this implementation. "
                "Use this fingerprint to verify implementation identity."
            ),
        },
        "reference_commits": {
            "b1_w03": "14a7023 (origin/feature/P1-W3-B1-data-dictionary)",
            "b2_w02_base": "c125781 (feat: implement B2 CAN data preprocessing)",
            "b2_w03_head": "8475375d (feat(B2): complete SGOD-P1-W02-B2 feature extraction)",
        },
        "pending_decisions": {
            "DEC-002": "shared_tail_policy — USER_REPORTED_APPROVAL from B1 for commit c125781; pending formal mentor confirmation",
            "DEC-003": "binary vs multiclass — PENDING",
            "DEC-004": "FL client definition — PENDING",
            "DEC-005": "schema v2 (label_provenance, segment_id) — USER_REPORTED_APPROVAL from B1; pending formal confirmation",
            "DEC-007": "baseline_a as default — USER_REPORTED_APPROVAL from B1; pending formal confirmation",
            "DEC-008": "NaN fill strategy for temporal features — PENDING",
            "DEC-W03-04": "normalization scope (which features) — PENDING",
            "BLK-001": "label_provenance string values: B2 uses 'observed'/'inferred'; B1/B3/C1 use 'observed_flag'/'inferred_from_source' — PENDING alignment",
        },
        "identity_hash_inputs_description": (
            "dataset_identity_hash covers: file SHA-256s + schema version/hash + "
            "feature version/hashes + config hash + code commit. "
            "Excludes: generation_timestamp, absolute paths."
        ),
    }

    return manifest


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

REQUIRED_MANIFEST_KEYS = [
    "manifest_version", "dataset_name", "dataset_version",
    "dataset_identity_hash", "raw_files", "schema",
    "features", "preprocessing_config", "code_provenance",
    "generation_timestamp",
]


def validate_manifest(manifest: dict) -> list[str]:
    """Return list of validation errors; empty list = valid."""
    errors = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            errors.append(f"Missing required key: {key}")
    # Feature counts
    fa = manifest.get("features", {}).get("baseline_a", {})
    fb = manifest.get("features", {}).get("baseline_b", {})
    if fa.get("count") != 23:
        errors.append(f"Baseline-A feature count expected 23, got {fa.get('count')}")
    if fb.get("count") != 22:
        errors.append(f"Baseline-B feature count expected 22, got {fb.get('count')}")
    # Raw files
    rf = manifest.get("raw_files", {})
    for fname in EXPECTED_FILES:
        if fname not in rf:
            errors.append(f"Missing raw file entry: {fname}")
    return errors


def verify_manifest_against_disk(manifest: dict, data_dir: Path) -> list[str]:
    """Recompute SHA-256 and compare to manifest; returns errors."""
    errors = []
    for fname, info in manifest.get("raw_files", {}).items():
        fpath = data_dir / fname
        if not fpath.exists():
            errors.append(f"File missing: {fname}")
            continue
        actual = sha256_file(fpath)
        expected = info.get("sha256")
        if actual != expected:
            errors.append(f"Hash mismatch {fname}: expected {expected}, got {actual}")
    return errors


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build HCRL dataset manifest")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(r"D:\SGOD\SGOD-B2"),
                        help="Directory containing raw HCRL files")
    parser.add_argument("--repo-root", type=Path,
                        default=Path(r"D:\SGOD\SGOD-Group6-IDS"),
                        help="Repository root for git provenance")
    parser.add_argument("--out", type=Path,
                        default=Path(r"results/preprocessing/week03/dataset_manifest.json"),
                        help="Output manifest path")
    parser.add_argument("--verify", action="store_true",
                        help="Verify existing manifest against disk instead of generating")
    args = parser.parse_args()

    if args.verify and args.out.exists():
        with args.out.open() as f:
            manifest = json.load(f)
        errors = validate_manifest(manifest)
        disk_errors = verify_manifest_against_disk(manifest, args.data_dir)
        all_errors = errors + disk_errors
        if all_errors:
            print("FAIL — manifest errors:")
            for e in all_errors:
                print(f"  {e}")
        else:
            print("PASS — manifest valid and matches disk")
        return

    print("Building manifest...")
    manifest = build_manifest(args.data_dir, args.repo_root)

    errors = validate_manifest(manifest)
    if errors:
        print("WARNING — manifest validation errors:")
        for e in errors:
            print(f"  {e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Manifest saved to: {args.out}")
    print(f"Dataset identity hash: {manifest['dataset_identity_hash']}")
    print(f"B1 reference match: {all(v['b1_reference_status'] == 'PASS' for v in manifest['raw_files'].values())}")


if __name__ == "__main__":
    main()
