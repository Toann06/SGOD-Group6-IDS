#!/usr/bin/env python3
"""SGOD-P2-W07-A4: Pre-Demo Risk Audit & Failure-Mode Guardrails (aligned with PR #60/#61/#65).

Owner: A4 — Huynh Le Yen Nhi (Group 6, UTH — SGOD FL-BC-IDS)
ClickUp ID: z8tj1hzwfu

Verifies all Demo-breaking failure modes on the W07-A2 release candidate (PR #60):
  1. Empty batch / empty sequence window (frame_2d & sequence_3d L=16)
  2. NaN / +Inf / -Inf values
  3. Wrong feature dimension / wrong tensor rank / wrong dtype
  4. Corrupted / truncated / tampered / unfrozen checkpoint (.pt & .meta.json)
  5. Feature column order mismatch / swapped columns / legacy payload_changed_bytes drift
  6. Manifest vs Checkpoint SHA-256 / model_id drift (PR #53 vs PR #61 MLP->CNN switch risk)
  7. Sequence window fragmentation audit (PR #50: row-wise IID breaks source_line continuity)
  8. Eager 3D tensor RAM footprint check (Windows OOM risk without lazy CausalSequenceDataset)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w05_a4.guards import validate_raw_can_batch

CANONICAL_FEATURE_ORDERS: dict[str, list[str]] = {
    "b2_baseline_a_23": (
        ["can_id_int", "dlc"]
        + [f"data_{i}" for i in range(8)]
        + [f"payload_mask_{i}" for i in range(8)]
        + ["inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat"]
    ),
    "b2_baseline_b_22": (
        ["dlc"]
        + [f"data_{i}" for i in range(8)]
        + [f"payload_mask_{i}" for i in range(8)]
        + ["inter_arrival_time", "global_iat", "can_id_freq_1s", "rolling_mean_iat", "rolling_std_iat"]
    ),
}

RELEASE_MODEL_PATHS: dict[str, tuple[str, str]] = {
    "cnn1d_23f": (
        "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
        "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json",
    ),
    "cnn1d_22f": (
        "checkpoints/w06_a2/cnn1d_b2_baseline_b_22_best.pt",
        "checkpoints/w06_a2/cnn1d_b2_baseline_b_22_best.meta.json",
    ),
    "mlp_23f": (
        "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
        "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json",
    ),
}


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_feature_order(
    provided_order: list[str],
    expected_order: list[str],
) -> None:
    """Reject any column permutation, missing/extra feature, or schema drift."""
    if not isinstance(provided_order, list) or not provided_order:
        raise ValueError("feature_order must be a non-empty list")
    if len(provided_order) != len(set(provided_order)):
        raise ValueError("Duplicate columns detected in feature_order")
    if provided_order != expected_order:
        raise ValueError(
            f"feature_order mismatch: expected {len(expected_order)} canonical columns, "
            f"got {len(provided_order)}"
        )


def validate_demo_input(
    x_raw: np.ndarray,
    *,
    provided_feature_order: list[str],
    expected_feature_order: list[str],
    input_mode: str = "frame_2d",
) -> None:
    """Unified pre-demo entry gate for both frame_2d (N, D) and sequence_3d (N, T, D) inputs."""
    validate_feature_order(provided_feature_order, expected_feature_order)
    if not isinstance(x_raw, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(x_raw).__name__}")

    if input_mode == "frame_2d":
        validate_raw_can_batch(x_raw, expected_feature_order)
        return
    if input_mode == "sequence_3d":
        if x_raw.ndim != 3:
            raise ValueError(f"sequence_3d expects 3D array (N, T, D), got shape {x_raw.shape}")
        if x_raw.shape[0] == 0 or x_raw.shape[1] == 0:
            raise ValueError(f"Empty sequence batch/window rejected: shape {x_raw.shape}")
        flat = x_raw.reshape(x_raw.shape[0] * x_raw.shape[1], x_raw.shape[2])
        validate_raw_can_batch(flat, expected_feature_order)
        return
    raise ValueError(f"Unsupported input_mode: {input_mode!r}")


def verify_frozen_checkpoint_for_demo(
    ckpt_path: Path,
    meta_path: Path,
    *,
    expected_feature_order: list[str] | None = None,
    manifest_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify frozen checkpoint integrity, zip container, feature_order, and optional manifest alignment."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file missing: {ckpt_path.name}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata missing: {meta_path.name}")

    try:
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupted metadata JSON: {meta_path.name}") from exc

    if meta.get("checkpoint_frozen") is not True:
        raise ValueError(f"Unfrozen checkpoint rejected for Demo: {ckpt_path.name}")

    expected_sha = meta.get("checkpoint_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"Invalid or missing checkpoint_sha256 in {meta_path.name}")

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise ValueError(f"Corrupted/tampered checkpoint SHA-256 mismatch: {ckpt_path.name}")

    try:
        with zipfile.ZipFile(ckpt_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise ValueError(f"Corrupted zip member {bad_member!r} in {ckpt_path.name}")
            if not any(name.endswith("/data/0") for name in zf.namelist()):
                raise ValueError(f"Missing tensor storage data/0 in {ckpt_path.name}")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Corrupted checkpoint archive (BadZipFile): {ckpt_path.name}") from exc

    meta_order = list(meta.get("feature_order", []))
    profile = str(meta.get("feature_profile", ""))
    target_order = expected_feature_order or CANONICAL_FEATURE_ORDERS.get(profile)
    if target_order is not None:
        validate_feature_order(meta_order, target_order)

    if manifest_entry is not None:
        if manifest_entry.get("checkpoint_sha256") != actual_sha:
            raise ValueError(f"Manifest checkpoint_sha256 mismatch for {ckpt_path.name}")
        if manifest_entry.get("state_dict_sha256") != meta.get("state_dict_sha256"):
            raise ValueError(f"Manifest state_dict_sha256 mismatch for {ckpt_path.name}")
        if manifest_entry.get("model_id") != meta.get("model_id"):
            raise ValueError(
                f"Manifest model_id mismatch: {manifest_entry.get('model_id')!r} != {meta.get('model_id')!r}"
            )
        if manifest_entry.get("model_version") != meta.get("model_version"):
            raise ValueError(
                f"Manifest model_version mismatch: {manifest_entry.get('model_version')!r} != {meta.get('model_version')!r}"
            )

    return {
        "checkpoint_file": ckpt_path.name,
        "feature_profile": profile,
        "input_mode": str(meta.get("input_mode", "frame_2d")),
        "sequence_length": meta.get("sequence_length"),
        "model_id": str(meta.get("model_id", "unknown")),
        "model_version": str(meta.get("model_version", "unknown")),
        "checkpoint_frozen": True,
        "checkpoint_sha256": actual_sha,
        "state_dict_sha256": meta.get("state_dict_sha256"),
        "model_signature": meta.get("model_signature"),
        "manifest_aligned": manifest_entry is not None,
        "verified": True,
    }


def measure_sequence_fragmentation(
    source_lines: np.ndarray,
    *,
    seq_len: int = 16,
) -> dict[str, float]:
    """Measure how often source_line discontinuities reset causal L-frame windows to 1 real frame (PR #50)."""
    lines = np.asarray(source_lines, dtype=np.int64)
    if lines.ndim != 1 or len(lines) == 0:
        raise ValueError("source_lines must be a non-empty 1D array")
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")

    effective_lens: list[int] = []
    run_len = 1
    effective_lens.append(1)
    for idx in range(1, len(lines)):
        if lines[idx] == lines[idx - 1] + 1:
            run_len = min(run_len + 1, seq_len)
        else:
            run_len = 1
        effective_lens.append(run_len)

    arr = np.asarray(effective_lens, dtype=np.float64)
    return {
        "n_frames": len(lines),
        "seq_len": int(seq_len),
        "single_frame_reset_ratio": round(float(np.mean(arr == 1)), 6),
        "full_window_ratio": round(float(np.mean(arr == seq_len)), 6),
        "mean_effective_window": round(float(arr.mean()), 4),
    }


def estimate_eager_3d_ram_mib(
    n_rows: int,
    *,
    seq_len: int = 16,
    n_features: int = 23,
    bytes_per_val: int = 4,
) -> float:
    """Estimate RAM (MiB) required to eagerly materialize an (N, L, D) float32 tensor."""
    if n_rows <= 0 or seq_len <= 0 or n_features <= 0:
        raise ValueError("Dimensions must be positive integers")
    total_bytes = n_rows * seq_len * n_features * bytes_per_val
    return round(total_bytes / (1024.0 * 1024.0), 2)


def run_demo_risk_audit(repo_root: Path = REPO_ROOT, output_dir: Path | None = None) -> dict[str, Any]:
    """Execute W07-A4 pre-demo audit across W07-A2 release manifest, failure probes, #50 fragmentation & OOM."""
    out_dir = output_dir if output_dir is not None else (repo_root / "results" / "w07_a4")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = repo_root / "results" / "w07_a2" / "w07_a2_demo_release_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_models: dict[str, Any] = dict(manifest["models"])

    verified_ckpts: dict[str, dict[str, Any]] = {}
    for key, (rel_pt, rel_meta) in RELEASE_MODEL_PATHS.items():
        verified_ckpts[key] = verify_frozen_checkpoint_for_demo(
            repo_root / rel_pt,
            repo_root / rel_meta,
            manifest_entry=manifest_models[key],
        )

    order_23 = CANONICAL_FEATURE_ORDERS["b2_baseline_a_23"]
    x_clean_2d = np.zeros((3, 23), dtype=np.float32)
    x_clean_2d[:, 0] = 320.0
    x_clean_2d[:, 1] = 8.0
    x_clean_2d[:, 10:18] = 1.0
    x_clean_3d = np.repeat(x_clean_2d[:, np.newaxis, :], 16, axis=1)

    probe_matrix: dict[str, str] = {}
    cases: list[tuple[str, Any]] = [
        ("empty_batch_2d", lambda: validate_demo_input(x_clean_2d[:0], provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
        ("empty_batch_3d", lambda: validate_demo_input(x_clean_3d[:0], provided_feature_order=order_23, expected_feature_order=order_23, input_mode="sequence_3d")),
        ("empty_window_3d", lambda: validate_demo_input(x_clean_3d[:, :0, :], provided_feature_order=order_23, expected_feature_order=order_23, input_mode="sequence_3d")),
        ("nan_input_2d", lambda: validate_demo_input(np.where(np.arange(69).reshape(3, 23) == 0, np.nan, x_clean_2d).astype(np.float32), provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
        ("inf_input_3d", lambda: validate_demo_input(np.where(np.arange(3 * 16 * 23).reshape(3, 16, 23) == 5, np.inf, x_clean_3d).astype(np.float32), provided_feature_order=order_23, expected_feature_order=order_23, input_mode="sequence_3d")),
        ("wrong_feature_dim_22_for_23", lambda: validate_demo_input(x_clean_2d[:, :22], provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
        ("wrong_ndim_2d_for_3d", lambda: validate_demo_input(x_clean_2d, provided_feature_order=order_23, expected_feature_order=order_23, input_mode="sequence_3d")),
        ("wrong_dtype_float64", lambda: validate_demo_input(x_clean_2d.astype(np.float64), provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
        ("swapped_feature_order", lambda: validate_demo_input(x_clean_2d, provided_feature_order=[order_23[1], order_23[0], *order_23[2:]], expected_feature_order=order_23, input_mode="frame_2d")),
        ("legacy_payload_changed_bytes_drift", lambda: validate_demo_input(x_clean_2d, provided_feature_order=[*order_23[:-1], "payload_changed_bytes"], expected_feature_order=order_23, input_mode="frame_2d")),
        ("dlc_ood_9", lambda: validate_demo_input(np.column_stack([x_clean_2d[:, 0], np.full(3, 9.0, dtype=np.float32), x_clean_2d[:, 2:]]), provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
        ("can_id_ood_2048", lambda: validate_demo_input(np.column_stack([np.full(3, 2048.0, dtype=np.float32), x_clean_2d[:, 1:]]), provided_feature_order=order_23, expected_feature_order=order_23, input_mode="frame_2d")),
    ]
    for name, fn in cases:
        try:
            fn()
            probe_matrix[name] = "ACCEPTED"
        except (ValueError, TypeError):
            probe_matrix[name] = "REJECTED"

    # Simulate PR #50 sequence fragmentation: K=5 row-wise IID vs contiguous block partition
    rng = np.random.default_rng(42)
    full_lines = np.arange(1, 5001, dtype=np.int64)
    iid_client0 = np.sort(rng.choice(full_lines, size=1000, replace=False))
    block_client0 = full_lines[:1000]
    frag_audit = {
        "row_wise_iid_k5_synthetic": measure_sequence_fragmentation(iid_client0, seq_len=16),
        "contiguous_block_k5_synthetic": measure_sequence_fragmentation(block_client0, seq_len=16),
        "observed_pr50_macro_f1_drop": "99.18% -> 58.24% under row-wise IID fragmentation",
    }

    ram_audit = {
        "hcrl_100k_train_70923_eager_3d_mib": estimate_eager_3d_ram_mib(70923, seq_len=16, n_features=23),
        "hcrl_1m_rows_eager_3d_mib": estimate_eager_3d_ram_mib(1_000_000, seq_len=16, n_features=23),
        "hcrl_full_13_99m_eager_3d_mib": estimate_eager_3d_ram_mib(13_990_000, seq_len=16, n_features=23),
        "lazy_causal_dataset_mitigation": "CausalSequenceDataset indexes 2D base arrays lazily (16x RAM reduction)",
    }

    report = {
        "task": "SGOD-P2-W07-A4",
        "clickup_id": "z8tj1hzwfu",
        "version": "1.1.0",
        "owner": "A4 (Huynh Le Yen Nhi)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "w07_a2_release_status": manifest.get("release_status"),
        "verified_release_checkpoints": verified_ckpts,
        "demo_failure_probe_matrix": probe_matrix,
        "all_failure_probes_rejected": all(v == "REJECTED" for v in probe_matrix.values()),
        "sequence_fragmentation_audit_pr50": frag_audit,
        "windows_ram_oom_audit": ram_audit,
    }

    report_path = out_dir / "demo_risk_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text(f"{sha256_file(report_path)}  {report_path.name}\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W07-A4 pre-demo risk audit.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    rep = run_demo_risk_audit(repo_root=args.repo_root, output_dir=args.output_dir)
    print(json.dumps({
        "task": rep["task"],
        "w07_a2_release_status": rep["w07_a2_release_status"],
        "verified_models": list(rep["verified_release_checkpoints"].keys()),
        "all_failure_probes_rejected": rep["all_failure_probes_rejected"],
        "iid_single_frame_reset_ratio": rep["sequence_fragmentation_audit_pr50"]["row_wise_iid_k5_synthetic"]["single_frame_reset_ratio"],
        "full_13_99m_eager_3d_mib": rep["windows_ram_oom_audit"]["hcrl_full_13_99m_eager_3d_mib"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

