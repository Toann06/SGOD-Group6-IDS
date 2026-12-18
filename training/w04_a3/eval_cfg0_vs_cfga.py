"""SGOD-P2-W04-A3: Evaluate Script connecting Phase2Evaluator (A3 V1.1) to A2 CFG-0 & FL CFG-A."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

# Allow execution from either SGOD-Group6-IDS repo root or SGOD_Tuan_4/P2-W4-A3/.
_HERE = Path(__file__).resolve()
_PKG_ROOT = _HERE.parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

# Support P1-W3-A3 located either at repo root (P1-W3-A3/) or sibling SGOD_Tuan_3/P1-W3-A3/.
for _w03_root in (_PKG_ROOT / "P1-W3-A3", _PKG_ROOT.parents[1] / "SGOD_Tuan_3" / "P1-W3-A3"):
    if _w03_root.is_dir():
        if str(_w03_root) not in sys.path:
            sys.path.append(str(_w03_root))
        _w03_training = _w03_root / "training"
        _training_pkg = sys.modules.get("training")
        if _training_pkg is not None and _w03_training.is_dir():
            _pkg_path = getattr(_training_pkg, "__path__", None)
            if isinstance(_pkg_path, list) and str(_w03_training) not in _pkg_path:
                _pkg_path.append(str(_w03_training))

from training.w03_a3.phase2_evaluator import (
    MetricsLogger,
    Phase2Evaluator,
    sha256_file,
)
from training.w04_a3.locked_config_loader import load_locked_experiment_config


def load_prediction_npz(
    npz_path: str | Path,
    *,
    num_classes: int = 5,
    prob_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Safely load A2/FL prediction bundle (.npz) with allow_pickle=False & probability validation."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = ("y_true", "y_pred", "y_prob")
        missing = [k for k in required if k not in data.files]
        if missing:
            raise KeyError(f"Prediction NPZ missing required arrays {missing}: {path.name}")
        y_true = np.asarray(data["y_true"], dtype=np.int64)
        y_pred = np.asarray(data["y_pred"], dtype=np.int64)
        y_prob = np.asarray(data["y_prob"], dtype=np.float64)

    if y_true.ndim != 1 or y_pred.ndim != 1 or y_prob.ndim != 2:
        raise ValueError(
            f"Invalid prediction shapes: y_true={y_true.shape}, y_pred={y_pred.shape}, y_prob={y_prob.shape}"
        )
    if not (y_true.shape[0] == y_pred.shape[0] == y_prob.shape[0]) or y_true.shape[0] == 0:
        raise ValueError("Mismatched or empty sample counts in prediction NPZ.")
    if y_prob.shape[1] != num_classes:
        raise ValueError(f"Expected y_prob with {num_classes} classes, got {y_prob.shape[1]}")
    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite values (NaN or Inf) found in y_prob.")
    if np.any(y_prob < -1e-6) or np.any(y_prob > 1.0 + 1e-6):
        raise ValueError("y_prob values out of valid [0, 1] probability range.")

    row_sums = y_prob.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=prob_tol):
        raise ValueError("y_prob rows do not sum to 1.0 within tolerance.")

    # Renormalize in float64 to eliminate float32 rounding drift before Phase2Evaluator.
    y_prob = np.clip(y_prob, 0.0, 1.0)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    return y_true, y_pred, y_prob, sha256_file(path)


def _build_deterministic_mock_cfga_probs(y_prob_cfg0: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic synthetic CFG-A placeholder until real B3/C2 FL outputs arrive."""
    rng = np.random.default_rng(seed + 1000)
    noise = rng.uniform(0.0, 0.02, size=y_prob_cfg0.shape)
    blended = 0.94 * y_prob_cfg0 + 0.06 * (noise / noise.sum(axis=1, keepdims=True))
    blended = blended / blended.sum(axis=1, keepdims=True)
    y_pred_mock = np.argmax(blended, axis=1).astype(np.int64)
    return y_pred_mock, blended


def _extract_round_logs_and_latency(
    a2_summary_path: Path | None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, float]] | None]:
    if a2_summary_path is None or not a2_summary_path.is_file():
        return None, None
    summary = json.loads(a2_summary_path.read_text(encoding="utf-8"))
    round_logs: list[dict[str, Any]] = []
    for ep in summary.get("epoch_history", []):
        val = ep.get("val") or {}
        if val.get("macro_f1") is not None and val.get("loss") is not None:
            round_logs.append(
                {
                    "round": int(ep["epoch"]),
                    "macro_f1": float(val["macro_f1"]),
                    "val_loss": float(val["loss"]),
                }
            )
    tm = summary.get("test_metrics") or {}
    latency_records: list[dict[str, float]] | None = None
    if tm.get("avg_latency_ms_per_sample") is not None:
        latency_records = [
            {
                "ids_inference_ms": round(float(tm["avg_latency_ms_per_sample"]), 6),
                "fl_communication_ms": 0.0,
                "blockchain_verify_ms": 0.0,
            }
        ]
    return (round_logs or None), latency_records


def _write_enriched_bundle(
    *,
    logger: MetricsLogger,
    runs: Sequence[dict[str, Any]],
    comparisons: Sequence[dict[str, Any]],
    report_name: str,
    csv_name: str,
    scope_note: str,
    limitations: list[str],
    config_rel_path: str,
    config_sha256: str,
    input_artifacts: dict[str, Any],
    is_mock_or_sample: bool,
) -> dict[str, Any]:
    bundle = logger.write_bundle(
        runs=runs,
        comparisons=comparisons,
        multi_seed_summary=None,
        report_name=report_name,
        csv_name=csv_name,
    )
    report_path = logger.output_dir / report_name
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["task"] = "SGOD-P2-W04-A3"
    payload["version"] = "v1.0-locked"
    payload["generated_at_utc"] = datetime.now(UTC).isoformat()
    payload["is_mock_or_sample"] = is_mock_or_sample
    payload["scope_note"] = scope_note
    payload["limitations"] = limitations
    payload["config_version"] = "v1.0-locked"
    payload["config_path"] = config_rel_path
    payload["config_sha256"] = config_sha256
    payload["input_artifacts"] = input_artifacts

    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "report_path": report_path,
        "csv_path": logger.output_dir / csv_name,
        "report_sha256": sha256_file(report_path),
        "csv_sha256": bundle["comparison_csv_sha256"],
        "payload": payload,
    }


def evaluate_cfg0_and_cfga(
    *,
    config_path: str | Path,
    cfg0_npz_path: str | Path,
    cfg0_meta_path: str | Path,
    output_dir: str | Path,
    cfg0_summary_path: str | Path | None = None,
    cfg_a_npz_path: str | Path | None = None,
    cfg_a_real: bool = False,
    cfg_a_split_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Run locked Phase2Evaluator on real A2 CFG-0 predictions and CFG-0 vs CFG-A comparison."""
    cfg_path = Path(config_path)
    cfg, config_sha256 = load_locked_experiment_config(cfg_path)
    evaluator = Phase2Evaluator(config=cfg)
    logger = MetricsLogger(Path(output_dir))

    meta = json.loads(Path(cfg0_meta_path).read_text(encoding="utf-8"))
    profile = str(meta["feature_profile"])
    task_mode = str(meta["task_mode"])
    num_classes = int(meta["num_classes"])
    class_order = list(meta["class_order"])
    seed = int(meta.get("seed", 42))
    split_manifest_sha256 = str(meta["split_manifest_sha256"])
    checkpoint_frozen = bool(meta.get("checkpoint_frozen", False))

    y_true, y_pred, y_prob, npz_sha256 = load_prediction_npz(cfg0_npz_path, num_classes=num_classes)
    sample_ids = [f"test_{idx:06d}" for idx in range(len(y_true))]
    round_logs, latency_records = _extract_round_logs_and_latency(
        Path(cfg0_summary_path) if cfg0_summary_path is not None else None
    )

    cfg0_run = evaluator.evaluate_run(
        run_id=f"CFG0_MLP_{profile.upper()}_S{seed}",
        regime="CFG-0",
        feature_profile=profile,
        task_mode=task_mode,
        seed=seed,
        y_true=y_true.tolist(),
        y_pred=y_pred.tolist(),
        y_score=y_prob.tolist(),
        round_logs=round_logs,
        latency_records=latency_records,
        is_mock_or_sample=False,
        split="test",
        checkpoint_frozen=checkpoint_frozen,
        origin="REAL",
        allow_real_in_w03=bool(cfg["origin_real_unlocked"]),
        class_order=class_order,
        sample_ids=sample_ids,
        split_manifest_sha256=split_manifest_sha256,
    )

    input_artifacts_cfg0 = {
        "cfg0_predictions_npz": Path(cfg0_npz_path).name,
        "cfg0_predictions_sha256": npz_sha256,
        "cfg0_checkpoint_sha256": meta.get("checkpoint_sha256"),
        "cfg0_model_signature": meta.get("model_signature"),
    }

    cfg0_bundle = _write_enriched_bundle(
        logger=logger,
        runs=[cfg0_run],
        comparisons=[],
        report_name="cfg0_real_hcrl_100k_report.json",
        csv_name="cfg0_real_hcrl_100k_metrics.csv",
        scope_note=(
            "Real HCRL 100k continuous-slice CFG-0 (MLPBaseline, hcrl_frame_18, 5-class) "
            "evaluated through Phase2Evaluator with origin='REAL' and checkpoint_frozen=True."
        ),
        limitations=[
            "Evaluated on A2 W04 100k continuous HCRL slice (15,002 test rows); re-run on full 13.99M C1/C2 export when released.",
            "Single seed (42) in W04; multi-seed [42, 43, 44] aggregation activates in W05.",
            "label_provenance array not bundled inside W04 A2 .npz; provenance-stratified breakdown activates when C1/C2 exports per-row provenance.",
        ],
        config_rel_path="configs/w04_a3/experiment_config.json",
        config_sha256=config_sha256,
        input_artifacts=input_artifacts_cfg0,
        is_mock_or_sample=False,
    )

    # CFG-A run: real FL NPZ if provided, otherwise honest deterministic SYNTHETIC placeholder.
    if cfg_a_npz_path is not None:
        ya_true, ya_pred, ya_prob, cfga_npz_sha = load_prediction_npz(cfg_a_npz_path, num_classes=num_classes)
        cfga_origin = "REAL" if cfg_a_real else "SYNTHETIC"
        cfga_is_mock = not cfg_a_real
        cfga_manifest = cfg_a_split_manifest_sha256 or split_manifest_sha256
        cfga_run_id = f"CFGA_FL_{'REAL' if cfg_a_real else 'SYNTH'}_{profile.upper()}_S{seed}"
        cfga_mode = "REAL_FL_PREDICTIONS" if cfg_a_real else "SYNTHETIC_NPZ_INPUT"
        cfga_sample_ids = [f"test_{idx:06d}" for idx in range(len(ya_true))]
    else:
        ya_true = y_true
        ya_pred, ya_prob = _build_deterministic_mock_cfga_probs(y_prob, seed=seed)
        cfga_npz_sha = None
        cfga_origin = "SYNTHETIC"
        cfga_is_mock = True
        cfga_manifest = split_manifest_sha256
        cfga_run_id = f"CFGA_FL_MOCK_{profile.upper()}_S{seed}"
        cfga_mode = "MOCK_PLACEHOLDER_PENDING_B3_C2"
        cfga_sample_ids = sample_ids

    cfga_run = evaluator.evaluate_run(
        run_id=cfga_run_id,
        regime="CFG-A_NON_IID_ALPHA05",
        feature_profile=profile,
        task_mode=task_mode,
        seed=seed,
        y_true=ya_true.tolist(),
        y_pred=ya_pred.tolist(),
        y_score=ya_prob.tolist(),
        is_mock_or_sample=cfga_is_mock,
        split="test",
        checkpoint_frozen=True,
        origin=cfga_origin,
        allow_real_in_w03=bool(cfg["origin_real_unlocked"]),
        class_order=class_order,
        sample_ids=cfga_sample_ids,
        split_manifest_sha256=cfga_manifest,
    )

    comparison = Phase2Evaluator.compute_comparison_delta(
        baseline_run=cfg0_run,
        candidate_run=cfga_run,
        label="CMP-02: CFG-0 (Centralized) vs CFG-A (FL Non-IID alpha=0.5)",
        require_comparable=bool(cfg_a_real),
    )

    mixed_artifacts = {
        **input_artifacts_cfg0,
        "cfg_a_mode": cfga_mode,
        "cfg_a_predictions_npz": Path(cfg_a_npz_path).name if cfg_a_npz_path is not None else None,
        "cfg_a_predictions_sha256": cfga_npz_sha,
    }

    cmp_bundle = _write_enriched_bundle(
        logger=logger,
        runs=[cfg0_run, cfga_run],
        comparisons=[comparison],
        report_name="cfg0_vs_cfga_eval_report.json",
        csv_name="cfg0_vs_cfga_metrics.csv",
        scope_note=(
            "Strict REAL-vs-REAL CFG-0 vs CFG-A comparison."
            if cfg_a_real
            else "Mixed-origin W04 integration bundle: CFG-0 is REAL HCRL 100k MLPBaseline output; "
            "CFG-A is a deterministic MOCK placeholder (origin='SYNTHETIC', is_mock_or_sample=True) "
            "verifying the comparison schema until B3/C2 deliver real multi-round FL predictions."
        ),
        limitations=(
            []
            if cfg_a_real
            else [
                "CFG-A row is a deterministic synthetic placeholder (NOT real Flower FL training output).",
                "strictly_comparable is intentionally False (mismatch:origin) to prevent equating mock FL with real CFG-0.",
                "Re-run with --cfg-a-npz <path> --cfg-a-real once B3/C2 export real FL test predictions to enforce require_comparable=True.",
            ]
        ),
        config_rel_path="configs/w04_a3/experiment_config.json",
        config_sha256=config_sha256,
        input_artifacts=mixed_artifacts,
        is_mock_or_sample=cfga_is_mock,
    )

    return {
        "config_sha256": config_sha256,
        "cfg0_bundle": cfg0_bundle,
        "cmp_bundle": cmp_bundle,
        "comparison": comparison,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P2-W04-A3 CFG-0 vs CFG-A Evaluator")
    parser.add_argument(
        "--config",
        type=Path,
        default=_PKG_ROOT / "configs" / "w04_a3" / "experiment_config.json",
    )
    parser.add_argument("--cfg0-npz", type=Path, required=True, help="A2 real test predictions .npz")
    parser.add_argument("--cfg0-meta", type=Path, required=True, help="A2 checkpoint .meta.json")
    parser.add_argument("--cfg0-summary", type=Path, default=None, help="Optional A2 train summary JSON")
    parser.add_argument("--cfg-a-npz", type=Path, default=None, help="Optional CFG-A FL predictions .npz")
    parser.add_argument("--cfg-a-real", action="store_true", help="Mark CFG-A as origin='REAL' & require_comparable=True")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PKG_ROOT / "results" / "w04_a3",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = evaluate_cfg0_and_cfga(
        config_path=args.config,
        cfg0_npz_path=args.cfg0_npz,
        cfg0_meta_path=args.cfg0_meta,
        output_dir=args.output_dir,
        cfg0_summary_path=args.cfg0_summary,
        cfg_a_npz_path=args.cfg_a_npz,
        cfg_a_real=args.cfg_a_real,
    )
    m = res["cfg0_bundle"]["payload"]["runs"][0]["metrics"]
    print(
        f"[OK] SGOD-P2-W04-A3 evaluated CFG-0 (acc={m['accuracy']:.6f}, "
        f"macro_f1={m['macro_f1']:.6f}, roc_auc={m['attack_roc_auc']:.6f}, "
        f"config_sha256={res['config_sha256'][:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
