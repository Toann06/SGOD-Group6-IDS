"""SGOD-P2-W5-A3 Phase 2 Evaluator for A2 Checkpoints & Prediction NPZ Bundles."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .confusion_matrix import build_confusion_matrix, save_confusion_matrix_bundle
from .metrics import (
    MetricsValidationError,
    aggregate_three_seed_runs,
    compute_metrics_v1,
    validate_probabilities,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CONFIG = REPO_ROOT / "configs" / "w04_a3" / "experiment_config.json"
DEFAULT_METRICS_CONFIG = Path(__file__).resolve().parents[1] / "config" / "metrics_config.json"
DEFAULT_EVALUATION_CONFIG = Path(__file__).resolve().parents[1] / "config" / "evaluation_config.json"


class CheckpointIntegrityError(ValueError):
    """Raised when checkpoint or metadata violates frozen/integrity/contract rules."""


class ComparabilityError(ValueError):
    """Raised when compared runs violate strict comparability requirements."""


def _to_repo_rel_posix(path: str | Path | None, repo_root: Path = REPO_ROOT) -> str | None:
    if path is None:
        return None
    p = Path(path).resolve()
    try:
        return p.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return p.name


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk without loading it whole into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_canonical_json(obj: Any) -> str:
    payload = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_model_signature(meta: dict[str, Any]) -> str:
    """Recompute A1 model_interface.md §8 canonical model_signature from metadata."""
    required = (
        "model_id",
        "model_version",
        "input_mode",
        "schema_version",
        "feature_profile",
        "feature_order",
        "task_mode",
        "num_classes",
        "class_order",
        "state_dict_shapes",
    )
    missing = [k for k in required if k not in meta]
    if missing:
        raise CheckpointIntegrityError(f"Metadata missing model_signature fields: {missing}")

    sig_payload = {
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "input_mode": meta["input_mode"],
        "sequence_length": meta.get("sequence_length", None),
        "schema_version": meta["schema_version"],
        "feature_profile": meta["feature_profile"],
        "feature_order": list(meta["feature_order"]),
        "task_mode": meta["task_mode"],
        "num_classes": int(meta["num_classes"]),
        "class_order": list(meta["class_order"]),
        "param_shapes": {k: list(v) for k, v in dict(meta["state_dict_shapes"]).items()},
    }
    return _sha256_canonical_json(sig_payload)


def load_prediction_npz(
    npz_path: str | Path,
    *,
    num_classes: int,
    prob_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load prediction NPZ safely with allow_pickle=False and validate arrays."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in ("y_true", "y_pred", "y_prob") if k not in data.files]
        if missing:
            raise CheckpointIntegrityError(f"Prediction NPZ {path.name} missing required keys: {missing}")
        raw_true = np.asarray(data["y_true"])
        raw_pred = np.asarray(data["y_pred"])
        raw_prob = np.asarray(data["y_prob"])

    if raw_true.ndim != 1 or raw_pred.ndim != 1:
        raise MetricsValidationError(
            f"Expected 1D y_true/y_pred, got {raw_true.shape} and {raw_pred.shape}."
        )
    if raw_true.shape[0] == 0 or raw_true.shape[0] != raw_pred.shape[0]:
        raise MetricsValidationError("y_true and y_pred must be non-empty and equal length.")
    if not np.issubdtype(raw_true.dtype, np.integer) or raw_true.dtype == np.bool_:
        raise MetricsValidationError(f"y_true must have integer dtype, got {raw_true.dtype}.")
    if not np.issubdtype(raw_pred.dtype, np.integer) or raw_pred.dtype == np.bool_:
        raise MetricsValidationError(f"y_pred must have integer dtype, got {raw_pred.dtype}.")

    y_true = raw_true.astype(np.int64, copy=False)
    y_pred = raw_pred.astype(np.int64, copy=False)
    y_prob = validate_probabilities(
        raw_prob,
        expected_samples=y_true.shape[0],
        num_classes=num_classes,
        prob_tol=prob_tol,
    )
    return y_true, y_pred, y_prob, sha256_file(path)


class Phase2Evaluator:
    """Enforces frozen-checkpoint, metadata/feature/label alignment, and comparability rules."""

    def __init__(
        self,
        checkpoint_frozen: bool = True,
        require_comparable: bool = True,
        *,
        experiment_config_path: str | Path = DEFAULT_EXPERIMENT_CONFIG,
        metrics_config_path: str | Path = DEFAULT_METRICS_CONFIG,
        evaluation_protocol_id: str = "SGOD_P2_W05_EVAL_V1",
    ) -> None:
        self.checkpoint_frozen = bool(checkpoint_frozen)
        self.require_comparable = bool(require_comparable)
        self.evaluation_protocol_id = str(evaluation_protocol_id)

        exp_path = Path(experiment_config_path)
        met_path = Path(metrics_config_path)
        if not exp_path.is_file():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        if not met_path.is_file():
            raise FileNotFoundError(f"Metrics config not found: {met_path}")

        self.experiment_config: dict[str, Any] = json.loads(exp_path.read_text(encoding="utf-8"))
        self.metrics_config: dict[str, Any] = json.loads(met_path.read_text(encoding="utf-8"))
        self.experiment_config_sha256 = sha256_file(exp_path)
        self.zero_division = self.metrics_config.get("zero_division_policy", 0.0)

    def _validate_metadata_against_config(
        self,
        meta: dict[str, Any],
        *,
        expected_profile: str | None = None,
        expected_seed: int | None = None,
        dataset_split: str = "test",
        checkpoint_path: str | Path | None = None,
    ) -> tuple[str, str, list[str], str | None]:
        if self.checkpoint_frozen and dataset_split == "test":
            if meta.get("checkpoint_frozen") is not True:
                raise CheckpointIntegrityError(
                    "checkpoint_frozen=True is required when evaluating split='test'."
                )

        profile = str(meta.get("feature_profile", ""))
        profiles = self.experiment_config.get("feature_profiles", {})
        if profile not in profiles:
            raise CheckpointIntegrityError(f"Unknown feature_profile in metadata: {profile!r}")
        if expected_profile is not None and profile != expected_profile:
            raise CheckpointIntegrityError(
                f"Feature profile mismatch: expected {expected_profile!r}, got {profile!r}."
            )

        prof_cfg = profiles[profile]
        expected_order = list(prof_cfg["feature_order"])
        expected_dim = int(prof_cfg["n_features"])
        actual_dim = int(meta.get("n_features", -1))
        actual_order = list(meta.get("feature_order", []))
        if actual_dim != expected_dim:
            raise CheckpointIntegrityError(
                f"Feature dimension mismatch for {profile!r}: expected {expected_dim}, got {actual_dim}."
            )
        if actual_order != expected_order:
            raise CheckpointIntegrityError(
                f"Feature order mismatch for {profile!r}: expected {expected_order}, got {actual_order}."
            )

        first_layer = dict(meta.get("state_dict_shapes", {})).get("backbone.0.weight")
        if first_layer is not None and len(first_layer) == 2 and int(first_layer[1]) != expected_dim:
            raise CheckpointIntegrityError(
                f"Checkpoint backbone.0.weight input dim {first_layer[1]} != {expected_dim}."
            )

        if meta.get("schema_version") != prof_cfg.get("schema_version"):
            raise CheckpointIntegrityError(
                f"Schema version mismatch for {profile!r}: "
                f"expected {prof_cfg.get('schema_version')!r}, got {meta.get('schema_version')!r}."
            )

        task_mode = str(meta.get("task_mode", ""))
        label_contracts = self.metrics_config["label_contracts"]
        contract = next(
            (
                c
                for c in label_contracts.values()
                if c["task_mode"] == task_mode and int(c["num_classes"]) == int(meta.get("num_classes", -1))
            ),
            None,
        )
        if contract is None:
            raise CheckpointIntegrityError(
                f"Unsupported label contract: task_mode={task_mode!r}, num_classes={meta.get('num_classes')!r}."
            )

        class_order = list(meta.get("class_order", []))
        if class_order != list(contract["class_order"]):
            raise CheckpointIntegrityError(
                f"Label mapping / class_order mismatch: expected {contract['class_order']}, got {class_order}."
            )

        if expected_seed is not None and int(meta.get("seed", -1)) != int(expected_seed):
            raise CheckpointIntegrityError(
                f"Seed mismatch in metadata: expected {expected_seed}, got {meta.get('seed')!r}."
            )

        if "model_signature" in meta:
            recomputed = compute_model_signature(meta)
            if recomputed != meta["model_signature"]:
                raise CheckpointIntegrityError(
                    f"model_signature mismatch: expected {meta['model_signature']}, recomputed {recomputed}."
                )

        ckpt_sha256: str | None = meta.get("checkpoint_sha256")
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            if not cp.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {cp}")
            actual_sha = sha256_file(cp)
            if ckpt_sha256 and actual_sha != ckpt_sha256:
                raise CheckpointIntegrityError(
                    f"Checkpoint SHA-256 mismatch for {cp.name}: metadata={ckpt_sha256}, actual={actual_sha}."
                )
            ckpt_sha256 = actual_sha

        return profile, task_mode, class_order, ckpt_sha256

    def evaluate_artifact(
        self,
        *,
        run_id: str,
        npz_path: str | Path,
        meta_path: str | Path,
        checkpoint_path: str | Path | None = None,
        summary_path: str | Path | None = None,
        expected_profile: str | None = None,
        expected_seed: int | None = None,
        dataset_split: str = "test",
        regime: str = "CFG-0",
        prob_tol: float = 1e-3,
        cm_dir: Path | None = None,
        figures_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate one A2 prediction bundle with frozen checkpoint & metadata guarantees."""
        m_path = Path(meta_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Checkpoint metadata not found: {m_path}")
        meta = json.loads(m_path.read_text(encoding="utf-8"))

        ckpt_pre_sha: str | None = None
        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            ckpt_pre_sha = sha256_file(checkpoint_path)

        profile, task_mode, class_order, ckpt_sha256 = self._validate_metadata_against_config(
            meta,
            expected_profile=expected_profile,
            expected_seed=expected_seed,
            dataset_split=dataset_split,
            checkpoint_path=checkpoint_path,
        )
        num_classes = len(class_order)
        y_true, y_pred, y_prob, npz_sha256 = load_prediction_npz(
            npz_path,
            num_classes=num_classes,
            prob_tol=prob_tol,
        )

        # Cross-verify summary metrics if summary_path is supplied.
        summary_ref: dict[str, Any] | None = None
        if summary_path is not None and Path(summary_path).is_file():
            summary_ref = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            sum_spec = summary_ref.get("model_spec", {})
            if sum_spec.get("feature_profile") != profile:
                raise CheckpointIntegrityError(
                    f"Summary feature_profile mismatch: {sum_spec.get('feature_profile')} != {profile}."
                )

        metrics = compute_metrics_v1(
            y_true,
            y_pred,
            task_mode=task_mode,
            class_order=class_order,
            y_prob=y_prob,
            zero_division=self.zero_division,
            prob_tol=prob_tol,
        )
        cm = build_confusion_matrix(y_true, y_pred, task_mode=task_mode, class_order=class_order)

        cm_artifacts: dict[str, str | None] | None = None
        if cm_dir is not None:
            raw_artifacts = save_confusion_matrix_bundle(
                cm,
                cm_dir=cm_dir,
                figures_dir=figures_dir,
                prefix=run_id.lower(),
                title=f"{run_id} ({profile}, seed={meta.get('seed')})",
            )
            cm_artifacts = {k: _to_repo_rel_posix(v) for k, v in raw_artifacts.items()}

        if checkpoint_path is not None and ckpt_pre_sha is not None:
            ckpt_post_sha = sha256_file(checkpoint_path)
            if ckpt_post_sha != ckpt_pre_sha:
                raise CheckpointIntegrityError("Checkpoint file mutated during evaluation!")

        origin = str(meta.get("training_origin", "UNKNOWN"))
        y_true_sha256 = _sha256_canonical_json(y_true.tolist())
        split_manifest_sha256 = meta.get("split_manifest_sha256")
        seed = int(meta.get("seed", expected_seed if expected_seed is not None else -1))

        comparability_envelope = {
            "evaluation_protocol_id": self.evaluation_protocol_id,
            "task_mode": task_mode,
            "num_classes": num_classes,
            "class_order": class_order,
            "origin": origin,
            "dataset_split": dataset_split,
            "sample_count": int(y_true.shape[0]),
            "y_true_sha256": y_true_sha256,
            "split_manifest_sha256": split_manifest_sha256,
            "checkpoint_frozen": bool(meta.get("checkpoint_frozen", False)),
        }

        return {
            "run_id": run_id,
            "regime": regime,
            "model_id": str(meta.get("model_id", "unknown")),
            "model_profile": profile,
            "n_features": int(meta["n_features"]),
            "seed": seed,
            "dataset_split": dataset_split,
            "dataset_source": dict(meta.get("training_context", {})).get("dataset_source"),
            "task_mode": task_mode,
            "num_classes": num_classes,
            "class_order": class_order,
            "origin": origin,
            "is_mock_or_sample": bool(meta.get("is_mock_or_sample", origin != "REAL")),
            "observation_type": "observed",
            "evaluation_status": "EVALUATED_OBSERVED",
            "evaluation_protocol_id": self.evaluation_protocol_id,
            "checkpoint_frozen": bool(meta.get("checkpoint_frozen", False)),
            "split_manifest_sha256": split_manifest_sha256,
            "model_signature": meta.get("model_signature"),
            "npz_path": _to_repo_rel_posix(npz_path),
            "npz_sha256": npz_sha256,
            "meta_path": _to_repo_rel_posix(meta_path),
            "checkpoint_path": _to_repo_rel_posix(checkpoint_path),
            "checkpoint_sha256": ckpt_sha256,
            "accuracy": round(metrics["accuracy"], 6),
            "precision": round(metrics["macro_precision"], 6),
            "recall": round(metrics["macro_recall"], 6),
            "f1_macro": round(metrics["macro_f1"], 6),
            "f1_weighted": round(metrics["weighted_f1"], 6),
            "f1_micro": round(metrics["micro_f1"], 6),
            "precision_weighted": round(metrics["weighted_precision"], 6),
            "recall_weighted": round(metrics["weighted_recall"], 6),
            "benign_fpr": None if metrics["benign_fpr"] is None else round(metrics["benign_fpr"], 6),
            "attack_roc_auc": None
            if metrics["attack_roc_auc"] is None
            else round(metrics["attack_roc_auc"], 6),
            "attack_average_precision": None
            if metrics["attack_average_precision"] is None
            else round(metrics["attack_average_precision"], 6),
            "sample_count": metrics["sample_count"],
            "zero_division_policy": metrics["zero_division_policy"],
            "has_zero_division": metrics["has_zero_division"],
            "missing_in_true": metrics["missing_in_true"],
            "missing_in_pred": metrics["missing_in_pred"],
            "per_class": metrics["per_class"],
            "confusion_matrix": cm.to_dict(),
            "confusion_matrix_artifacts": cm_artifacts,
            "comparability_envelope": comparability_envelope,
            "evaluator_runtime": {
                "torch_available": importlib.util.find_spec("torch") is not None,
                "reads_precomputed_npz": True,
                "checkpoint_inference_executed": False,
                "checkpoint_verification_mode": "sha256_and_metadata_only",
            },
            "a2_reference_test_metrics": summary_ref.get("test_metrics") if summary_ref else None,
        }

    def check_comparable(self, baseline_run: dict[str, Any], candidate_run: dict[str, Any]) -> tuple[bool, list[str]]:
        """Check whether two evaluated runs share the identical dataset, split, and protocol."""
        env_a = baseline_run.get("comparability_envelope")
        env_b = candidate_run.get("comparability_envelope")
        if not isinstance(env_a, dict) or not isinstance(env_b, dict):
            issues = ["missing_comparability_envelope"]
            if self.require_comparable:
                raise ComparabilityError(", ".join(issues))
            return False, issues

        issues: list[str] = []
        for key in (
            "evaluation_protocol_id",
            "task_mode",
            "num_classes",
            "class_order",
            "origin",
            "dataset_split",
            "sample_count",
            "y_true_sha256",
            "split_manifest_sha256",
        ):
            if env_a.get(key) != env_b.get(key):
                issues.append(f"mismatch:{key}")
        if env_a.get("split_manifest_sha256") is None or env_b.get("split_manifest_sha256") is None:
            issues.append("missing:split_manifest_sha256")

        if issues and self.require_comparable:
            raise ComparabilityError(f"Runs are not comparable: {', '.join(issues)}")
        return len(issues) == 0, issues

    def evaluate_deliverable_manifest(
        self,
        *,
        eval_config_path: str | Path = DEFAULT_EVALUATION_CONFIG,
        repo_root: str | Path = REPO_ROOT,
        cm_dir: Path | None = None,
        figures_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate available A2 predictions and honestly record missing expected deliverables."""
        cfg = json.loads(Path(eval_config_path).read_text(encoding="utf-8"))
        root = Path(repo_root)

        runs: list[dict[str, Any]] = []
        missing_slots: list[dict[str, Any]] = []

        w04 = cfg.get("available_w04_baseline")
        if w04:
            npz = root / w04["npz_path"]
            meta = root / w04["meta_path"]
            if npz.is_file() and meta.is_file():
                runs.append(
                    self.evaluate_artifact(
                        run_id=w04["slot_id"],
                        npz_path=npz,
                        meta_path=meta,
                        checkpoint_path=root / w04["checkpoint_path"],
                        summary_path=root / w04["summary_path"],
                        expected_profile=w04["feature_profile"],
                        expected_seed=w04["seed"],
                        dataset_split="test",
                        regime="CFG-0_W04_BASELINE",
                        prob_tol=float(cfg.get("probability_sum_tolerance", 1e-3)),
                        cm_dir=cm_dir,
                        figures_dir=figures_dir,
                    )
                )

        for slot in cfg.get("expected_a2_deliverables", []):
            npz = root / slot["npz_path"]
            meta = root / slot["meta_path"]
            ckpt = root / slot["checkpoint_path"]
            if npz.is_file() and meta.is_file():
                runs.append(
                    self.evaluate_artifact(
                        run_id=slot["slot_id"],
                        npz_path=npz,
                        meta_path=meta,
                        checkpoint_path=ckpt if ckpt.is_file() else None,
                        expected_profile=slot["feature_profile"],
                        expected_seed=slot["seed"],
                        dataset_split="test",
                        regime="CFG-0_W05_3SEED",
                        prob_tol=float(cfg.get("probability_sum_tolerance", 1e-3)),
                        cm_dir=cm_dir,
                        figures_dir=figures_dir,
                    )
                )
            else:
                missing_files = [
                    str(p.relative_to(root).as_posix())
                    for p in (npz, meta, ckpt)
                    if not p.is_file()
                ]
                missing_slots.append(
                    {
                        "slot_id": slot["slot_id"],
                        "model_profile": slot["feature_profile"],
                        "seed": slot["seed"],
                        "expected_npz": slot["npz_path"],
                        "expected_meta": slot["meta_path"],
                        "missing_files": missing_files,
                        "observation_type": "not_available",
                        "evaluation_status": "MISSING_A2_ARTIFACT",
                    }
                )

        expected_seeds = cfg.get("expected_seeds", [42, 43, 44])
        ddof = int(cfg.get("std_ddof", 1))
        three_seed_summaries = {
            "hcrl_frame_18": aggregate_three_seed_runs(runs, profile="hcrl_frame_18", expected_seeds=expected_seeds, ddof=ddof),
            "b2_baseline_a_23": aggregate_three_seed_runs(runs, profile="b2_baseline_a_23", expected_seeds=expected_seeds, ddof=ddof),
            "b2_baseline_b_22": aggregate_three_seed_runs(runs, profile="b2_baseline_b_22", expected_seeds=expected_seeds, ddof=ddof),
        }

        n_expected = len(cfg.get("expected_a2_deliverables", []))
        n_w05_eval = sum(1 for r in runs if r["regime"] == "CFG-0_W05_3SEED")
        overall_status = (
            "COMPLETE"
            if n_expected > 0 and n_w05_eval == n_expected
            else "PARTIAL_WAITING_FOR_A2_CHECKPOINTS"
        )

        return {
            "task_id": "P2-W5-A3",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "evaluation_protocol_id": self.evaluation_protocol_id,
            "checkpoint_frozen_enforced": self.checkpoint_frozen,
            "require_comparable_enforced": self.require_comparable,
            "evaluator_runtime": {
                "torch_available": importlib.util.find_spec("torch") is not None,
                "reads_precomputed_npz": True,
                "checkpoint_inference_executed": False,
                "checkpoint_verification_mode": "sha256_and_metadata_only",
            },
            "experiment_config_sha256": self.experiment_config_sha256,
            "overall_status": overall_status,
            "expected_w05_npz_count": n_expected,
            "evaluated_w05_npz_count": n_w05_eval,
            "evaluated_w04_npz_count": sum(1 for r in runs if r["regime"] == "CFG-0_W04_BASELINE"),
            "runs": runs,
            "missing_deliverables": missing_slots,
            "three_seed_summaries": three_seed_summaries,
        }

    def export_metrics_v1_bundle(self, report: dict[str, Any], *, results_dir: Path) -> dict[str, Any]:
        """Write metrics_v1.csv, metrics_v1.json, and three_seed_summary.{csv,json}."""
        results_dir.mkdir(parents=True, exist_ok=True)
        columns = list(self.metrics_config["metrics_v1_csv_columns"])

        csv_rows: list[dict[str, Any]] = []
        for r in report.get("runs", []):
            csv_rows.append({col: r.get(col) for col in columns})
        for m in report.get("missing_deliverables", []):
            csv_rows.append(
                {
                    "run_id": m["slot_id"],
                    "model_profile": m["model_profile"],
                    "seed": m["seed"],
                    "dataset_split": "test",
                    "task_mode": "multiclass",
                    "origin": "PENDING_A2_DELIVERY",
                    "observation_type": m["observation_type"],
                    "evaluation_status": m["evaluation_status"],
                    "sample_count": 0,
                    "num_classes": 5,
                    "checkpoint_frozen": None,
                }
            )

        csv_path = results_dir / "metrics_v1.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)

        # Write 3-seed summary CSV + JSON.
        three_seed_csv = results_dir / "three_seed_summary.csv"
        ts_fields = [
            "metric",
            "profile",
            "seed_1",
            "seed_2",
            "seed_3",
            "mean",
            "std",
            "observation_type",
            "status",
        ]
        with three_seed_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=ts_fields, lineterminator="\n")
            writer.writeheader()
            for block in report.get("three_seed_summaries", {}).values():
                for row in block.get("rows", []):
                    writer.writerow(row)

        three_seed_json = results_dir / "three_seed_summary.json"
        three_seed_json.write_text(
            json.dumps(report.get("three_seed_summaries", {}), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        json_payload = dict(report)
        json_payload["metrics_v1_csv"] = csv_path.name
        json_payload["metrics_v1_csv_sha256"] = sha256_file(csv_path)
        json_payload["three_seed_summary_csv_sha256"] = sha256_file(three_seed_csv)

        json_path = results_dir / "metrics_v1.json"
        json_path.write_text(
            json.dumps(json_payload, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return {
            "metrics_v1_csv": str(csv_path),
            "metrics_v1_csv_sha256": json_payload["metrics_v1_csv_sha256"],
            "metrics_v1_json": str(json_path),
            "metrics_v1_json_sha256": sha256_file(json_path),
            "three_seed_summary_csv": str(three_seed_csv),
            "three_seed_summary_json": str(three_seed_json),
        }
