"""Phase2Evaluator enforcing strict checkpoint verification, sample_ids comparability, and zero-leakage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.w05_a3.metrics import DEFAULT_CLASS_ORDER, compute_classification_metrics


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class EvaluationSpec:
    run_id: str
    model_profile: str
    seed: int
    npz_path: Path
    checkpoint_pt_path: Path | None = None
    checkpoint_meta_path: Path | None = None
    require_sample_ids: bool = True
    dataset_split: str = "test"
    task_mode: str = "multiclass"
    class_order: tuple[str, ...] = DEFAULT_CLASS_ORDER


class Phase2Evaluator:
    """Deterministic evaluator with strict frozen-checkpoint and sample_ids comparability gates."""

    def __init__(
        self,
        *,
        checkpoint_frozen: bool = True,
        require_comparable: bool = True,
        zero_division: float = 0.0,
    ) -> None:
        self.require_checkpoint_frozen = checkpoint_frozen
        self.require_comparable = require_comparable
        self.zero_division = zero_division
        self._reference_sample_ids_hash: str | None = None
        self._reference_y_true_hash: str | None = None
        self._reference_count: int | None = None

    def _verify_checkpoint_metadata(self, pt_path: Path, meta_path: Path, expected_profile: str) -> dict[str, Any]:
        if not pt_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"CHECKPOINT_INCOMPLETE: {pt_path} / {meta_path}")
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        frozen_val = meta.get("checkpoint_frozen")
        if type(frozen_val) is not bool:
            raise TypeError(f"checkpoint_frozen must be strict bool, got {type(frozen_val).__name__}")
        if self.require_checkpoint_frozen and not frozen_val:
            raise ValueError("CHECKPOINT_NOT_FROZEN: refusing test evaluation on unfrozen checkpoint.")
        actual_sha = sha256_file(pt_path)
        if actual_sha != meta.get("checkpoint_sha256"):
            raise ValueError("CHECKPOINT_SHA256_MISMATCH")
        if meta.get("feature_profile") != expected_profile:
            raise ValueError(
                f"PROFILE_MISMATCH: expected {expected_profile!r}, got {meta.get('feature_profile')!r}"
            )
        return meta

    def evaluate_run(self, spec: EvaluationSpec) -> dict[str, Any]:
        """Evaluate a single prediction artifact enforcing frozen & comparability contracts."""
        if not spec.npz_path.is_file():
            raise FileNotFoundError(f"Missing prediction artifact: {spec.npz_path}")

        has_pt = spec.checkpoint_pt_path is not None
        has_meta = spec.checkpoint_meta_path is not None
        if has_pt != has_meta:
            raise ValueError(f"CHECKPOINT_INCOMPLETE: {spec.run_id} provided only one of .pt / .meta.json.")

        meta: dict[str, Any] = {}
        checkpoint_verified = False
        checkpoint_frozen_val: bool | None = None
        ckpt_status = "PREDICTIONS_ONLY_NO_CKPT_EXPORTED"
        if spec.checkpoint_pt_path is not None and spec.checkpoint_meta_path is not None:
            meta = self._verify_checkpoint_metadata(
                spec.checkpoint_pt_path,
                spec.checkpoint_meta_path,
                spec.model_profile,
            )
            checkpoint_verified = True
            checkpoint_frozen_val = bool(meta["checkpoint_frozen"])
            ckpt_status = "VERIFIED_FROZEN_SHA256"

        with np.load(spec.npz_path, allow_pickle=False) as data:
            y_true = data["y_true"]
            y_pred = data["y_pred"]
            y_prob = data["y_prob"] if "y_prob" in data.files else None
            sample_ids = data["sample_ids"] if "sample_ids" in data.files else None

        metrics = compute_classification_metrics(
            y_true,
            y_pred,
            y_prob,
            class_order=spec.class_order,
            zero_division=self.zero_division,
        )

        y_true_i64 = np.asarray(y_true, dtype=np.int64)
        y_true_hash = hashlib.sha256(np.ascontiguousarray(y_true_i64, dtype="<i8").tobytes()).hexdigest()

        sample_ids_hash: str | None = None
        if sample_ids is not None:
            s_arr = np.asarray(sample_ids)
            if s_arr.ndim != 1 or len(s_arr) != len(y_true_i64):
                raise ValueError(f"SAMPLE_IDS_INVALID: {spec.run_id} sample_ids shape {s_arr.shape} != ({len(y_true_i64)},)")
            s_list = [str(x) for x in s_arr.tolist()]
            if len(set(s_list)) != len(s_list):
                raise ValueError(f"SAMPLE_IDS_DUPLICATE: {spec.run_id} contains duplicate sample_ids.")
            sample_ids_hash = hashlib.sha256("\n".join(s_list).encode("utf-8")).hexdigest()
        elif self.require_comparable and spec.require_sample_ids:
            raise ValueError(f"SAMPLE_IDS_MISSING: {spec.run_id} requires canonical sample_ids for comparability.")

        if self.require_comparable:
            if self._reference_y_true_hash is None:
                self._reference_y_true_hash = y_true_hash
                self._reference_count = len(y_true_i64)
            elif len(y_true_i64) != self._reference_count or y_true_hash != self._reference_y_true_hash:
                raise ValueError(f"COMPARABILITY_MISMATCH: {spec.run_id} y_true differs from reference test set.")

            if sample_ids_hash is not None:
                if self._reference_sample_ids_hash is None:
                    self._reference_sample_ids_hash = sample_ids_hash
                elif sample_ids_hash != self._reference_sample_ids_hash:
                    raise ValueError(
                        f"COMPARABILITY_MISMATCH: {spec.run_id} sample_ids differ from reference test set."
                    )

        comp_mode = "y_true_and_sample_ids_verified" if sample_ids_hash is not None else "y_true_only_legacy_w04"
        return {
            "run_id": spec.run_id,
            "model_profile": spec.model_profile,
            "seed": spec.seed,
            "dataset_split": spec.dataset_split,
            "task_mode": spec.task_mode,
            "origin": str(meta.get("training_origin", "REAL")),
            "observation_type": "observed",
            "evaluation_status": "EVALUATED_OBSERVED",
            "checkpoint_verified": checkpoint_verified,
            "checkpoint_verification_status": ckpt_status,
            "checkpoint_frozen": checkpoint_frozen_val,
            "comparability_mode": comp_mode,
            "split_manifest_sha256": meta.get("split_manifest_sha256"),
            "checkpoint_sha256": meta.get("checkpoint_sha256"),
            "npz_sha256": sha256_file(spec.npz_path),
            "has_sample_ids": sample_ids_hash is not None,
            "sample_ids_sha256": sample_ids_hash,
            **metrics,
        }
