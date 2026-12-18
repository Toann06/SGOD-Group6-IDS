#!/usr/bin/env python3
"""Phase 2 Evaluation Framework & Structured Metrics Logger for SGOD (W03 A3 V1.1).

Pure Python 3.10+ standard library — zero external dependencies.
Supports:
- Multiclass (HCRL 5-class / Mock 6-class) and Binary evaluation with fair P(Attack)=1-P(Benign) conversion.
- Strict evaluation guards (adopted from A3 v0.1 review): explicit class_order check, unique ordered
  sample_ids validation, split_manifest_sha256 (64-hex) check, checkpoint_frozen=True gate for test split,
  and origin='REAL' block during W03 unless explicitly unlocked in Phase 2.
- Fair cross-model comparability verification via are_runs_comparable() / is_comparable().
- Provenance-stratified reporting (observed_flag vs inferred_from_source).
- Centralized Baseline (B0) vs Federated Learning (B1 IID / Non-IID) comparison tables.
- CAN ID Shortcut Ablation delta (b2_baseline_a_23 vs b2_baseline_b_22).
- Deterministic LF-normalized JSON/CSV logging with SHA-256 integrity hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    from .config_loader import load_experiment_config
    from .evaluation_metrics import (
        aggregate_multi_seed_metrics,
        check_split_attack_coverage,
        compute_classification_metrics,
        compute_provenance_stratified_metrics,
    )
    from .fedavg_demo import select_best_checkpoint, summarize_separated_latency
except ImportError:
    from config_loader import load_experiment_config
    from evaluation_metrics import (
        aggregate_multi_seed_metrics,
        check_split_attack_coverage,
        compute_classification_metrics,
        compute_provenance_stratified_metrics,
    )
    from fedavg_demo import select_best_checkpoint, summarize_separated_latency


HCRL_CLASS_NAMES = ["normal", "dos", "fuzzy", "gear", "rpm"]
BINARY_CLASS_NAMES = ["normal", "attack"]
ALLOWED_SPLITS = ("validation", "test")
ALLOWED_ORIGINS = ("MOCK", "SYNTHETIC", "B1_FIXTURE", "REAL")
HEX_CHARS = set("0123456789abcdef")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_sha256_hex(digest: str, field_name: str = "split_manifest_sha256") -> str:
    if not isinstance(digest, str) or len(digest) != 64 or any(ch not in HEX_CHARS for ch in digest):
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256 string")
    return digest


class Phase2Evaluator:
    """Standardized evaluator for Phase 2 IDS & Federated Learning experiments."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_experiment_config()

    def evaluate_run(
        self,
        run_id: str,
        regime: str,
        feature_profile: str,
        task_mode: str,
        seed: int,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        y_score: Sequence[float] | Sequence[Sequence[float]] | None = None,
        provenances: Sequence[str] | None = None,
        round_logs: Sequence[dict[str, Any]] | None = None,
        latency_records: Sequence[dict[str, float]] | None = None,
        is_mock_or_sample: bool = True,
        *,
        split: str = "validation",
        checkpoint_frozen: bool = False,
        origin: str = "MOCK",
        allow_real_in_w03: bool = False,
        class_order: Sequence[str] | None = None,
        sample_ids: Sequence[str] | None = None,
        split_manifest_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate a single experiment run under strict A2/A3/A4 contract checks."""
        if feature_profile not in self.config["feature_profiles"]:
            raise ValueError(f"Unknown feature_profile: {feature_profile!r}")
        if task_mode == "multiclass":
            num_classes = 5
            names = list(HCRL_CLASS_NAMES)
        elif task_mode == "binary":
            num_classes = 2
            names = list(BINARY_CLASS_NAMES)
        else:
            raise ValueError(f"Unsupported task_mode: {task_mode!r}")

        if class_order is not None and list(class_order) != names:
            raise ValueError(f"class_order mismatch: expected {names}, got {list(class_order)}")

        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Invalid evaluation split {split!r}; expected one of {ALLOWED_SPLITS}")
        if split == "test" and checkpoint_frozen is not True:
            raise ValueError("Evaluation on split='test' requires checkpoint_frozen=True declaration")

        if origin not in ALLOWED_ORIGINS:
            raise ValueError(f"Unknown data origin {origin!r}; expected one of {ALLOWED_ORIGINS}")
        if origin == "REAL" and not allow_real_in_w03:
            raise ValueError("origin='REAL' is blocked in W03 until Mentor approval and Phase 2 activation")

        sample_ids_sha256: str | None = None
        if sample_ids is not None:
            if len(sample_ids) != len(y_true):
                raise ValueError("sample_ids length must match y_true length")
            if any(not isinstance(sid, str) or not sid.strip() for sid in sample_ids):
                raise ValueError("All sample_ids must be non-empty strings")
            if len(set(sample_ids)) != len(sample_ids):
                raise ValueError("Duplicate sample_ids detected within evaluation split")
            sample_ids_sha256 = _sha256_json(list(sample_ids))

        validated_manifest_digest: str | None = None
        if split_manifest_sha256 is not None:
            validated_manifest_digest = validate_sha256_hex(split_manifest_sha256)

        if provenances is not None:
            strat = compute_provenance_stratified_metrics(
                y_true, y_pred, provenances, num_classes=num_classes, y_score=y_score, class_names=names
            )
            metrics = strat["overall"]
            provenance_breakdown = {
                "observed_only_macro_f1": strat["observed_only"]["macro_f1"] if strat["observed_only"] else None,
                "inferred_normal_only": strat["inferred_normal_only"],
            }
        else:
            metrics = compute_classification_metrics(
                y_true, y_pred, num_classes=num_classes, y_score=y_score, class_names=names
            )
            provenance_breakdown = None

        coverage = check_split_attack_coverage(y_true, num_classes=num_classes, min_attack_per_class=1)
        checkpoint = (
            select_best_checkpoint(round_logs, patience=self.config["fl_training"]["early_stopping_patience"])
            if round_logs
            else None
        )
        latency = summarize_separated_latency(latency_records) if latency_records else None

        comparability_envelope = {
            "task_mode": task_mode,
            "class_order": names,
            "origin": origin,
            "split": split,
            "checkpoint_frozen": bool(checkpoint_frozen),
            "sample_count": len(y_true),
            "sample_ids_sha256": sample_ids_sha256,
            "y_true_sha256": _sha256_json([int(v) for v in y_true]),
            "split_manifest_sha256": validated_manifest_digest,
        }

        return {
            "run_id": run_id,
            "regime": regime,
            "feature_profile": feature_profile,
            "n_features": self.config["feature_profiles"][feature_profile]["n_features"],
            "task_mode": task_mode,
            "seed": seed,
            "is_mock_or_sample": is_mock_or_sample,
            "origin": origin,
            "split": split,
            "checkpoint_frozen": bool(checkpoint_frozen),
            "comparability_envelope": comparability_envelope,
            "metrics": metrics,
            "provenance_breakdown": provenance_breakdown,
            "coverage": coverage,
            "checkpoint": checkpoint,
            "latency_ms": latency,
        }

    @staticmethod
    def are_runs_comparable(
        baseline_run: dict[str, Any], candidate_run: dict[str, Any]
    ) -> tuple[bool, list[str]]:
        """Verify two evaluated runs share identical evaluation contract, ordered sample IDs, y_true & split digest."""
        env_a = baseline_run.get("comparability_envelope")
        env_b = candidate_run.get("comparability_envelope")
        if not isinstance(env_a, dict) or not isinstance(env_b, dict):
            return False, ["missing_comparability_envelope"]

        reasons: list[str] = []
        for field in (
            "task_mode",
            "class_order",
            "origin",
            "split",
            "sample_count",
            "sample_ids_sha256",
            "y_true_sha256",
            "split_manifest_sha256",
        ):
            if env_a.get(field) != env_b.get(field):
                reasons.append(f"mismatch:{field}")
        if env_a.get("sample_ids_sha256") is None or env_b.get("sample_ids_sha256") is None:
            reasons.append("missing:sample_ids")
        if env_a.get("split_manifest_sha256") is None or env_b.get("split_manifest_sha256") is None:
            reasons.append("missing:split_manifest_sha256")
        return len(reasons) == 0, reasons

    @classmethod
    def is_comparable(cls, baseline_run: dict[str, Any], candidate_run: dict[str, Any]) -> bool:
        """Boolean convenience wrapper around are_runs_comparable()."""
        ok, _ = cls.are_runs_comparable(baseline_run, candidate_run)
        return ok

    @classmethod
    def compute_comparison_delta(
        cls,
        baseline_run: dict[str, Any],
        candidate_run: dict[str, Any],
        label: str,
        *,
        require_comparable: bool = False,
    ) -> dict[str, Any]:
        """Compute delta (candidate - baseline) for primary IDS metrics with comparability guard."""
        comp_ok, comp_issues = cls.are_runs_comparable(baseline_run, candidate_run)
        if require_comparable and not comp_ok:
            raise ValueError(f"Runs are not strictly comparable ({label}): {', '.join(comp_issues)}")
        bm = baseline_run["metrics"]
        cm = candidate_run["metrics"]
        keys = ("accuracy", "macro_f1", "weighted_f1", "benign_fpr", "attack_roc_auc", "attack_average_precision")
        deltas: dict[str, float | None] = {}
        for k in keys:
            bv, cv = bm.get(k), cm.get(k)
            deltas[f"delta_{k}"] = None if (bv is None or cv is None) else round(float(cv) - float(bv), 6)
        return {
            "comparison_label": label,
            "baseline_run_id": baseline_run["run_id"],
            "candidate_run_id": candidate_run["run_id"],
            "strictly_comparable": comp_ok,
            "comparability_issues": comp_issues,
            "deltas": deltas,
        }


class MetricsLogger:
    """Persist structured JSON reports and LF-normalized CSV comparison tables with SHA-256."""

    CSV_FIELDS = [
        "run_id",
        "regime",
        "feature_profile",
        "n_features",
        "task_mode",
        "origin",
        "split",
        "seed",
        "is_mock_or_sample",
        "sample_count",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "benign_fpr",
        "attack_roc_auc",
        "attack_average_precision",
        "best_round",
    ]

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_bundle(
        self,
        runs: Sequence[dict[str, Any]],
        comparisons: Sequence[dict[str, Any]],
        multi_seed_summary: dict[str, Any] | None = None,
        report_name: str = "phase2_eval_smoke_report.json",
        csv_name: str = "comparison_table_mock.csv",
    ) -> dict[str, Any]:
        csv_path = self.output_dir / csv_name
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            for r in runs:
                m = r["metrics"]
                ckpt = r.get("checkpoint") or {}
                writer.writerow({
                    "run_id": r["run_id"],
                    "regime": r["regime"],
                    "feature_profile": r["feature_profile"],
                    "n_features": r["n_features"],
                    "task_mode": r["task_mode"],
                    "origin": r.get("origin", "MOCK"),
                    "split": r.get("split", "validation"),
                    "seed": r["seed"],
                    "is_mock_or_sample": r["is_mock_or_sample"],
                    "sample_count": m["sample_count"],
                    "accuracy": round(m["accuracy"], 6),
                    "macro_precision": None if m["macro_precision"] is None else round(m["macro_precision"], 6),
                    "macro_recall": None if m["macro_recall"] is None else round(m["macro_recall"], 6),
                    "macro_f1": None if m["macro_f1"] is None else round(m["macro_f1"], 6),
                    "weighted_f1": None if m["weighted_f1"] is None else round(m["weighted_f1"], 6),
                    "benign_fpr": None if m["benign_fpr"] is None else round(m["benign_fpr"], 6),
                    "attack_roc_auc": None if m["attack_roc_auc"] is None else round(m["attack_roc_auc"], 6),
                    "attack_average_precision": None if m["attack_average_precision"] is None else round(m["attack_average_precision"], 6),
                    "best_round": ckpt.get("best_round"),
                })

        report_payload = {
            "task": "SGOD-P1-W03-A3",
            "version": "1.1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "is_mock_or_sample": all(bool(r["is_mock_or_sample"]) for r in runs),
            "scope_note": (
                "Framework smoke validation on deterministic synthetic fixtures; "
                "NOT real trained IDS/FL model results."
            ),
            "limitations": [
                "split_manifest_sha256 is format-validated and cross-matched across compared runs; independent cryptographic authentication is deferred to Phase 2 pipeline lock",
                "checkpoint_frozen is a declarative evaluation guard; checkpoint artifact hash verification activates in Phase 2",
                "predictions are synthetic fixtures verifying evaluation logic, not real IDS model performance",
            ],
            "comparison_csv": csv_name,
            "comparison_csv_sha256": sha256_file(csv_path),
            "runs": list(runs),
            "comparisons": list(comparisons),
            "multi_seed_summary": multi_seed_summary,
        }
        rep_path = self.output_dir / report_name
        rep_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        return report_payload


def run_smoke_evaluation(output_dir: Path) -> dict[str, Any]:
    """Execute deterministic Phase 2 framework smoke test (B0 vs B1 & 23f vs 22f ablation)."""
    evaluator = Phase2Evaluator()
    sample_ids = [f"SGOD_SMOKE_{i:03d}" for i in range(1, 13)]
    y_true = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    provs = ["inferred_from_source", "inferred_from_source"] + ["observed_flag"] * 10
    manifest_digest = _sha256_json({"split": "validation", "sample_ids": sample_ids, "y_true": y_true})

    # Synthetic fixture predictions (strictly labeled is_mock_or_sample=True)
    probs_b0_23 = [
        [0.92, 0.02, 0.02, 0.02, 0.02],
        [0.88, 0.03, 0.03, 0.03, 0.03],
        [0.90, 0.04, 0.02, 0.02, 0.02],
        [0.40, 0.30, 0.10, 0.10, 0.10],  # 1 false positive
        [0.05, 0.88, 0.03, 0.02, 0.02],
        [0.08, 0.84, 0.04, 0.02, 0.02],
        [0.05, 0.05, 0.82, 0.04, 0.04],
        [0.10, 0.05, 0.77, 0.04, 0.04],
        [0.06, 0.04, 0.04, 0.80, 0.06],
        [0.09, 0.05, 0.04, 0.76, 0.06],
        [0.04, 0.04, 0.04, 0.04, 0.84],
        [0.07, 0.03, 0.05, 0.05, 0.80],
    ]
    pred_b0_23 = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4]

    pred_b0_22 = [0, 0, 0, 1, 1, 1, 2, 0, 3, 3, 4, 4]
    probs_b0_22 = [list(r) for r in probs_b0_23]
    probs_b0_22[7] = [0.55, 0.05, 0.32, 0.04, 0.04]

    pred_fl_noniid = [0, 0, 0, 1, 1, 1, 2, 0, 3, 3, 4, 3]
    probs_fl_noniid = [list(r) for r in probs_b0_22]
    probs_fl_noniid[11] = [0.08, 0.02, 0.05, 0.48, 0.37]

    round_logs_fl = [
        {"round": 1, "macro_f1": 0.61, "val_loss": 0.92},
        {"round": 2, "macro_f1": 0.74, "val_loss": 0.63},
        {"round": 3, "macro_f1": 0.74, "val_loss": 0.58},
        {"round": 4, "macro_f1": 0.72, "val_loss": 0.61},
    ]
    latency_fl = [
        {"ids_inference_ms": 0.42, "fl_communication_ms": 18.5, "blockchain_verify_ms": 12.1},
        {"ids_inference_ms": 0.45, "fl_communication_ms": 19.2, "blockchain_verify_ms": 13.4},
    ]

    common_kwargs = {
        "split": "validation",
        "origin": "SYNTHETIC",
        "class_order": HCRL_CLASS_NAMES,
        "sample_ids": sample_ids,
        "split_manifest_sha256": manifest_digest,
    }

    r_b0_23 = evaluator.evaluate_run(
        "MOCK_B0_23F_S42", "B0_CENTRALIZED", "b2_baseline_a_23", "multiclass", 42,
        y_true, pred_b0_23, y_score=probs_b0_23, provenances=provs, is_mock_or_sample=True,
        **common_kwargs,
    )
    r_b0_22 = evaluator.evaluate_run(
        "MOCK_B0_22F_S42", "B0_CENTRALIZED_ABLATION", "b2_baseline_b_22", "multiclass", 42,
        y_true, pred_b0_22, y_score=probs_b0_22, provenances=provs, is_mock_or_sample=True,
        **common_kwargs,
    )
    r_fl = evaluator.evaluate_run(
        "MOCK_B1_FL_NONIID_22F_S42", "B1_FL_NON_IID_ALPHA05", "b2_baseline_b_22", "multiclass", 42,
        y_true, pred_fl_noniid, y_score=probs_fl_noniid, provenances=provs,
        round_logs=round_logs_fl, latency_records=latency_fl, is_mock_or_sample=True,
        **common_kwargs,
    )

    comparisons = [
        evaluator.compute_comparison_delta(
            r_b0_23, r_b0_22, "CAN_ID_SHORTCUT_ABLATION (22f vs 23f)", require_comparable=True
        ),
        evaluator.compute_comparison_delta(
            r_b0_22, r_fl, "CENTRALIZED_VS_FL_NON_IID (B1 vs B0)", require_comparable=True
        ),
    ]
    ms = aggregate_multi_seed_metrics(
        [r_b0_23["metrics"], r_b0_22["metrics"], r_fl["metrics"]],
        ("accuracy", "macro_f1", "benign_fpr"),
    )
    logger = MetricsLogger(output_dir)
    return logger.write_bundle([r_b0_23, r_b0_22, r_fl], comparisons, multi_seed_summary=ms)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P1-W03-A3 Phase 2 evaluation framework smoke test.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "w03_a3",
    )
    args = parser.parse_args()
    rep = run_smoke_evaluation(args.output_dir)
    print(json.dumps({
        "task": rep["task"],
        "version": rep["version"],
        "is_mock_or_sample": rep["is_mock_or_sample"],
        "runs_evaluated": len(rep["runs"]),
        "comparisons": len(rep["comparisons"]),
        "all_strictly_comparable": all(c["strictly_comparable"] for c in rep["comparisons"]),
        "comparison_csv_sha256": rep["comparison_csv_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
