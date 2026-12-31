"""Phase 3 (GD3) security evaluation metrics and test matrix schema for SGOD-P3-W08-A3.

Aligned strictly with:
- docs/fl_contract.md (G3/G4 gates, 11 ERR_* codes, 3-layer latency split)
- docs/model_interface.md v1.0 (checkpoint_frozen, state_dict_sha256, model_signature)
- docs/blockchain/hash_contract.md Draft v0.2 (weights_hash, metadata_hash, nonce, section 11 limits)

Notice: Official PASS/FAIL acceptance thresholds are NOT fabricated here; they remain
marked PENDING_MENTOR until confirmed by Mentor, A1 (Threat Model), and A4 (W08 Attack Scenarios).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

ATTACK_CLASSES: tuple[str, ...] = ("dos", "fuzzy", "gear", "rpm")

DEFAULT_THRESHOLD_POLICY = "PENDING_MENTOR"

REQUIRED_MATRIX_COLUMNS: tuple[str, ...] = (
    "test_id",
    "security_scenario",
    "threat_attack",
    "input_or_condition",
    "expected_behavior",
    "related_metric",
    "evidence_required",
    "responsible_module",
    "status",
    "dependency",
    "notes",
)

SECURITY_METRIC_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "metric_id": "SEC-M01",
        "code": "hash_mismatch_detection_rate",
        "name": "Hash Mismatch Detection Rate (HMDR)",
        "unit": "ratio [0.0, 1.0] (or %)",
        "formula": "detected_hash_mismatches / total_tampered_updates",
        "inputs": ["total_tampered_updates", "detected_hash_mismatches"],
        "insufficient_data_rule": "If total_tampered_updates == 0, return value=None and status='NOT_APPLICABLE_NO_TAMPER_CASES'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "C2 src/fl/validation.py (ERR_HASH_MISMATCH / WEIGHTS_HASH_MISMATCH), C3 src/federated/serialization.py (SerializationError SHA-256), C3 hash_contract.md Draft v0.2 (G5-G6), A4 W08 attack logs",
    },
    {
        "metric_id": "SEC-M02",
        "code": "false_rejection_rate",
        "name": "False Rejection Rate (FRR)",
        "unit": "ratio [0.0, 1.0] (or %)",
        "formula": "falsely_rejected_valid_updates / total_benign_valid_updates",
        "inputs": ["total_benign_valid_updates", "falsely_rejected_valid_updates"],
        "insufficient_data_rule": "If total_benign_valid_updates == 0, return value=None and status='NOT_APPLICABLE_NO_VALID_UPDATES'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "C2 src/fl/server.py (accepted_updates / rejected_updates), B3 src/w05_b3/, src/integration/fl_e2e_bridge.py (reorder_state_dict_for_model)",
    },
    {
        "metric_id": "SEC-M03",
        "code": "replay_rejection_rate",
        "name": "Replay Rejection Rate (RRR)",
        "unit": "ratio [0.0, 1.0] (or %)",
        "formula": "rejected_replay_attempts / total_replay_attempts",
        "inputs": ["total_replay_attempts", "rejected_replay_attempts"],
        "insufficient_data_rule": "If total_replay_attempts == 0, return value=None and status='NOT_APPLICABLE_NO_REPLAY_CASES'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "C2 src/fl/validation.py (ERR_DUPLICATE_CLIENT_UPDATE, ERR_STALE_OR_WRONG_ROUND), C3 hash_contract.md Draft v0.2 (nonce, update_id, round_id ledger)",
    },
    {
        "metric_id": "SEC-M04A",
        "code": "delta_macro_f1_poison",
        "name": "Model Degradation — ΔMacro-F1 under Poisoning",
        "unit": "score delta [-1.0, 1.0]",
        "formula": "degradation = macro_f1_clean - macro_f1_poisoned; signed_shift = macro_f1_poisoned - macro_f1_clean",
        "inputs": ["macro_f1_clean", "macro_f1_poisoned", "comparability_metadata"],
        "insufficient_data_rule": "Require strictly comparable clean & poisoned runs on identical test set (sample_ids/y_true/profile). Otherwise status='PENDING_POISONING_RUNS'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "A3 src/w05_a3/phase2_evaluator.py, C2 src/fl/aggregation.py (CFG-A vs CFG-B vs Poisoned), W08-A1/W08-A4 poisoning configs",
    },
    {
        "metric_id": "SEC-M04B",
        "code": "delta_fnr_poison",
        "name": "Model Degradation — ΔFNR under Poisoning (Overall & Per-Attack-Class)",
        "unit": "rate delta [-1.0, 1.0]",
        "formula": "delta_fnr(c) = fnr_poisoned(c) - fnr_clean(c) for c in {overall_attack, dos, fuzzy, gear, rpm}",
        "inputs": ["fnr_clean_by_class", "fnr_poisoned_by_class", "comparability_metadata"],
        "insufficient_data_rule": "If clean or poisoned class-level FNR is unavailable or class support == 0, record value=None and status='PENDING_POISONING_RUNS' or 'NO_CLASS_SUPPORT'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "A3 src/w05_a3/metrics.py (fnr_dos, fnr_fuzzy, fnr_gear, fnr_rpm), A4 W08 poisoning scenarios",
    },
    {
        "metric_id": "SEC-M05",
        "code": "security_and_verification_overhead",
        "name": "Security & Blockchain Verification Overhead",
        "unit": "milliseconds (ms), ratio (x / %), bytes (B)",
        "formula": "delta_round_ms = round_ms_cfg_b - round_ms_cfg_a; verify_share = blockchain_verify_ms / total_round_ms; plus mean/std(ddof=1)/p95 of ids_inference_ms, fl_communication_ms, blockchain_verify_ms, bytes_tx, bytes_rx",
        "inputs": [
            "ids_inference_ms",
            "fl_communication_ms",
            "blockchain_verify_ms",
            "bytes_tx",
            "bytes_rx",
            "baseline_round_total_ms",
        ],
        "insufficient_data_rule": "If CFG-A or CFG-B telemetry rounds are absent, return status='PENDING_CFG_B_TELEMETRY'.",
        "acceptance_threshold": DEFAULT_THRESHOLD_POLICY,
        "data_source_and_modules": "docs/fl_contract.md section 5.2 (3-layer latency split), C2 FLServer, C3 Blockchain/Verification ledger, C4 container benchmark",
    },
)


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a strict int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_bounded_count(total: Any, subset: Any, total_name: str, subset_name: str) -> tuple[int, int]:
    t = _validate_non_negative_int(total, total_name)
    s = _validate_non_negative_int(subset, subset_name)
    if s > t:
        raise ValueError(f"{subset_name} ({s}) cannot exceed {total_name} ({t}).")
    return t, s


def compute_hash_mismatch_detection_rate(
    total_tampered_updates: int,
    detected_hash_mismatches: int,
) -> dict[str, Any]:
    """Compute Hash Mismatch Detection Rate (HMDR) with explicit zero-denominator guard."""
    total, detected = _validate_bounded_count(
        total_tampered_updates,
        detected_hash_mismatches,
        "total_tampered_updates",
        "detected_hash_mismatches",
    )
    if total == 0:
        return {
            "metric": "hash_mismatch_detection_rate",
            "value": None,
            "detected_hash_mismatches": detected,
            "total_tampered_updates": total,
            "missed_tamper_updates": 0,
            "status": "NOT_APPLICABLE_NO_TAMPER_CASES",
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }
    rate = float(detected / total)
    return {
        "metric": "hash_mismatch_detection_rate",
        "value": rate,
        "detected_hash_mismatches": detected,
        "total_tampered_updates": total,
        "missed_tamper_updates": total - detected,
        "status": "COMPUTED",
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def compute_false_rejection_rate(
    total_benign_valid_updates: int,
    falsely_rejected_valid_updates: int,
) -> dict[str, Any]:
    """Compute False Rejection Rate (FRR) on legitimate contract-compliant updates."""
    total, rejected = _validate_bounded_count(
        total_benign_valid_updates,
        falsely_rejected_valid_updates,
        "total_benign_valid_updates",
        "falsely_rejected_valid_updates",
    )
    if total == 0:
        return {
            "metric": "false_rejection_rate",
            "value": None,
            "falsely_rejected_valid_updates": rejected,
            "total_benign_valid_updates": total,
            "accepted_valid_updates": 0,
            "status": "NOT_APPLICABLE_NO_VALID_UPDATES",
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }
    rate = float(rejected / total)
    return {
        "metric": "false_rejection_rate",
        "value": rate,
        "falsely_rejected_valid_updates": rejected,
        "total_benign_valid_updates": total,
        "accepted_valid_updates": total - rejected,
        "status": "COMPUTED",
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def compute_replay_rejection_rate(
    total_replay_attempts: int,
    rejected_replay_attempts: int,
) -> dict[str, Any]:
    """Compute Replay Rejection Rate (RRR) across duplicate update/nonce/stale-round replays."""
    total, rejected = _validate_bounded_count(
        total_replay_attempts,
        rejected_replay_attempts,
        "total_replay_attempts",
        "rejected_replay_attempts",
    )
    if total == 0:
        return {
            "metric": "replay_rejection_rate",
            "value": None,
            "rejected_replay_attempts": rejected,
            "total_replay_attempts": total,
            "accepted_replay_breaches": 0,
            "status": "NOT_APPLICABLE_NO_REPLAY_CASES",
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }
    rate = float(rejected / total)
    return {
        "metric": "replay_rejection_rate",
        "value": rate,
        "rejected_replay_attempts": rejected,
        "total_replay_attempts": total,
        "accepted_replay_breaches": total - rejected,
        "status": "COMPUTED",
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def _validate_unit_metric(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be float in [0.0, 1.0], got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {val}")
    return val


def _assert_comparable_pair(clean_run: Mapping[str, Any], poisoned_run: Mapping[str, Any]) -> None:
    keys_to_match = ("model_profile", "task_mode", "dataset_split", "sample_ids_sha256")
    for k in keys_to_match:
        c_val = clean_run.get(k)
        p_val = poisoned_run.get(k)
        if c_val is not None and p_val is not None and c_val != p_val:
            raise ValueError(f"COMPARABILITY_MISMATCH on {k!r}: clean={c_val!r} vs poisoned={p_val!r}")
    if "sample_count" in clean_run and "sample_count" in poisoned_run:
        if clean_run["sample_count"] != poisoned_run["sample_count"]:
            raise ValueError(
                f"COMPARABILITY_MISMATCH on sample_count: {clean_run['sample_count']} vs {poisoned_run['sample_count']}"
            )


def _extract_overall_attack_fnr(run: Mapping[str, Any]) -> float | None:
    """Extract binary attack FNR (attack misclassified as normal=0) if available."""
    for key in ("fnr_overall_attack", "fnr_attack"):
        if key in run and run[key] is not None:
            return _validate_unit_metric(run[key], key)
    cm_raw = run.get("confusion_matrix")
    if cm_raw is not None:
        cm = np.asarray(cm_raw, dtype=np.int64)
        if cm.ndim == 2 and cm.shape[0] == cm.shape[1] and cm.shape[0] >= 2:
            attack_support = int(cm[1:, :].sum())
            if attack_support == 0:
                return None
            missed_as_normal = int(cm[1:, 0].sum())
            return float(missed_as_normal / attack_support)
    return None


def compute_model_degradation(
    clean_run: Mapping[str, Any] | None,
    poisoned_run: Mapping[str, Any] | None,
    *,
    require_comparable: bool = True,
    attack_classes: Sequence[str] = ATTACK_CLASSES,
) -> dict[str, Any]:
    """Compute ΔMacro-F1 and ΔFNR degradation metrics comparing clean vs poisoned runs."""
    if clean_run is None or poisoned_run is None:
        return {
            "status": "PENDING_POISONING_RUNS",
            "delta_macro_f1_degradation": None,
            "signed_macro_f1_shift": None,
            "delta_fnr": {},
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }

    if require_comparable:
        _assert_comparable_pair(clean_run, poisoned_run)

    f1_clean = _validate_unit_metric(clean_run["f1_macro"], "clean_run.f1_macro")
    f1_poison = _validate_unit_metric(poisoned_run["f1_macro"], "poisoned_run.f1_macro")

    delta_fnr: dict[str, dict[str, float | None]] = {}
    overall_c = _extract_overall_attack_fnr(clean_run)
    overall_p = _extract_overall_attack_fnr(poisoned_run)
    delta_fnr["overall_attack"] = {
        "clean_fnr": overall_c,
        "poisoned_fnr": overall_p,
        "delta_fnr_poison_minus_clean": (overall_p - overall_c)
        if (overall_c is not None and overall_p is not None)
        else None,
    }

    for cls_name in attack_classes:
        key = f"fnr_{cls_name}"
        if key in clean_run and key in poisoned_run and clean_run[key] is not None and poisoned_run[key] is not None:
            fnr_c = _validate_unit_metric(clean_run[key], f"clean_run.{key}")
            fnr_p = _validate_unit_metric(poisoned_run[key], f"poisoned_run.{key}")
            delta_fnr[cls_name] = {
                "clean_fnr": fnr_c,
                "poisoned_fnr": fnr_p,
                "delta_fnr_poison_minus_clean": fnr_p - fnr_c,
            }
        else:
            delta_fnr[cls_name] = {
                "clean_fnr": None,
                "poisoned_fnr": None,
                "delta_fnr_poison_minus_clean": None,
            }

    return {
        "status": "COMPUTED",
        "clean_macro_f1": f1_clean,
        "poisoned_macro_f1": f1_poison,
        "delta_macro_f1_degradation": f1_clean - f1_poison,
        "signed_macro_f1_shift": f1_poison - f1_clean,
        "delta_fnr": delta_fnr,
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def compute_multi_seed_poison_degradation(
    clean_runs: Sequence[Mapping[str, Any]],
    poisoned_runs: Sequence[Mapping[str, Any]],
    *,
    expected_seeds: Sequence[int] = (42, 43, 44),
    require_comparable: bool = True,
    ddof: int = 1,
) -> dict[str, Any]:
    """Aggregate paired clean-vs-poisoned degradation across seeds using sample std (ddof=1)."""
    clean_by_seed: dict[int, Mapping[str, Any]] = {}
    poison_by_seed: dict[int, Mapping[str, Any]] = {}
    for rec in clean_runs:
        s = int(rec["seed"])
        if s in clean_by_seed:
            raise ValueError(f"DUPLICATE_SEED in clean_runs: {s}")
        clean_by_seed[s] = rec
    for rec in poisoned_runs:
        s = int(rec["seed"])
        if s in poison_by_seed:
            raise ValueError(f"DUPLICATE_SEED in poisoned_runs: {s}")
        poison_by_seed[s] = rec

    paired_seeds = [s for s in expected_seeds if s in clean_by_seed and s in poison_by_seed]
    if not paired_seeds:
        return {
            "status": "PENDING_POISONING_RUNS",
            "paired_seeds": [],
            "ddof": ddof,
            "per_seed": [],
            "summary": {},
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }

    per_seed: list[dict[str, Any]] = []
    for s in paired_seeds:
        res = compute_model_degradation(
            clean_by_seed[s],
            poison_by_seed[s],
            require_comparable=require_comparable,
        )
        per_seed.append({"seed": s, **res})

    f1_degs = [float(r["delta_macro_f1_degradation"]) for r in per_seed]
    summary: dict[str, Any] = {
        "delta_macro_f1_degradation": {
            "mean": float(np.mean(f1_degs)),
            "std": float(np.std(f1_degs, ddof=ddof)) if len(f1_degs) >= 2 else None,
        },
        "delta_fnr": {},
    }
    for cls_key in ("overall_attack", *ATTACK_CLASSES):
        vals = [
            float(r["delta_fnr"][cls_key]["delta_fnr_poison_minus_clean"])
            for r in per_seed
            if r["delta_fnr"].get(cls_key, {}).get("delta_fnr_poison_minus_clean") is not None
        ]
        summary["delta_fnr"][cls_key] = {
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals, ddof=ddof)) if len(vals) >= 2 else None,
        }

    status = (
        f"COMPLETE ({len(paired_seeds)}/{len(expected_seeds)} seeds)"
        if len(paired_seeds) == len(expected_seeds)
        else f"PARTIAL ({len(paired_seeds)}/{len(expected_seeds)} seeds)"
    )
    return {
        "status": status,
        "paired_seeds": paired_seeds,
        "ddof": ddof,
        "per_seed": per_seed,
        "summary": summary,
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def _extract_finite_series(records: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    vals: list[float] = []
    for rec in records:
        if key not in rec or rec[key] is None:
            continue
        raw = rec[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"{key} must be numeric, got {type(raw).__name__}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{key} must be finite and >= 0, got {val}")
        vals.append(val)
    return vals


def _series_stats(vals: Sequence[float], *, ddof: int = 1) -> dict[str, float | int | None]:
    if not vals:
        return {"count": 0, "mean": None, "std": None, "median": None, "p95": None, "ddof": ddof}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)) if arr.size >= 2 else None,
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "ddof": ddof,
    }


def compute_overhead_summary(
    cfg_b_rounds: Sequence[Mapping[str, Any]],
    *,
    cfg_a_rounds: Sequence[Mapping[str, Any]] | None = None,
    ddof: int = 1,
) -> dict[str, Any]:
    """Summarize 3-layer latency and byte overhead for CFG-B vs optional CFG-A baseline."""
    if not cfg_b_rounds:
        return {
            "status": "PENDING_CFG_B_TELEMETRY",
            "n_rounds_cfg_b": 0,
            "n_rounds_cfg_a": len(cfg_a_rounds) if cfg_a_rounds else 0,
            "layers_ms": {},
            "traffic_bytes": {},
            "delta_vs_cfg_a": None,
            "threshold_status": DEFAULT_THRESHOLD_POLICY,
        }

    layer_keys = ("ids_inference_ms", "fl_communication_ms", "blockchain_verify_ms")
    layers_ms = {k: _series_stats(_extract_finite_series(cfg_b_rounds, k), ddof=ddof) for k in layer_keys}
    traffic_bytes = {
        k: _series_stats(_extract_finite_series(cfg_b_rounds, k), ddof=ddof) for k in ("bytes_tx", "bytes_rx")
    }

    round_totals_b: list[float] = []
    verify_shares: list[float] = []
    for rec in cfg_b_rounds:
        if all(k in rec and rec[k] is not None for k in layer_keys):
            inf_ms = float(rec["ids_inference_ms"])
            fl_ms = float(rec["fl_communication_ms"])
            bc_ms = float(rec["blockchain_verify_ms"])
            for v, name in ((inf_ms, "ids_inference_ms"), (fl_ms, "fl_communication_ms"), (bc_ms, "blockchain_verify_ms")):
                if not math.isfinite(v) or v < 0.0:
                    raise ValueError(f"{name} must be finite and >= 0, got {v}")
            tot = inf_ms + fl_ms + bc_ms
            round_totals_b.append(tot)
            if tot > 0.0:
                verify_shares.append(bc_ms / tot)

    total_b_stats = _series_stats(round_totals_b, ddof=ddof)
    verify_share_stats = _series_stats(verify_shares, ddof=ddof)

    delta_vs_cfg_a: dict[str, Any] | None = None
    if cfg_a_rounds:
        round_totals_a: list[float] = []
        for rec in cfg_a_rounds:
            if "ids_inference_ms" in rec and "fl_communication_ms" in rec:
                inf_a = float(rec["ids_inference_ms"])
                fl_a = float(rec["fl_communication_ms"])
                bc_a = float(rec.get("blockchain_verify_ms", 0.0) or 0.0)
                round_totals_a.append(inf_a + fl_a + bc_a)
        total_a_stats = _series_stats(round_totals_a, ddof=ddof)
        mean_a = total_a_stats["mean"]
        mean_b = total_b_stats["mean"]
        if isinstance(mean_a, float) and isinstance(mean_b, float) and mean_a > 0.0:
            delta_ms = mean_b - mean_a
            delta_vs_cfg_a = {
                "cfg_a_mean_round_ms": mean_a,
                "cfg_b_mean_round_ms": mean_b,
                "delta_round_latency_ms": delta_ms,
                "relative_overhead_ratio": delta_ms / mean_a,
            }

    return {
        "status": "COMPUTED",
        "n_rounds_cfg_b": len(cfg_b_rounds),
        "n_rounds_cfg_a": len(cfg_a_rounds) if cfg_a_rounds else 0,
        "layers_ms": layers_ms,
        "total_round_ms": total_b_stats,
        "blockchain_verify_share_ratio": verify_share_stats,
        "traffic_bytes": traffic_bytes,
        "delta_vs_cfg_a": delta_vs_cfg_a,
        "threshold_status": DEFAULT_THRESHOLD_POLICY,
    }


def summarize_round_security_telemetry(
    round_events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-update security events across FL rounds into HMDR, FRR, and RRR."""
    tampered_total = 0
    tampered_detected = 0
    valid_total = 0
    valid_falsely_rejected = 0
    replay_total = 0
    replay_rejected = 0

    for ev in round_events:
        kind = str(ev.get("event_type", "")).strip().lower()
        accepted = ev.get("accepted")
        if not isinstance(accepted, bool):
            raise TypeError("Event 'accepted' must be a strict bool.")
        error_code = str(ev.get("error_code", "") or "")
        if kind == "benign_valid":
            valid_total += 1
            if not accepted:
                valid_falsely_rejected += 1
        elif kind == "tampered_hash":
            tampered_total += 1
            if not accepted and error_code in {
                "ERR_HASH_MISMATCH",
                "WEIGHTS_HASH_MISMATCH",
                "METADATA_HASH_MISMATCH",
                "SerializationError",
            }:
                tampered_detected += 1
        elif kind == "replay":
            replay_total += 1
            if not accepted and error_code in {
                "ERR_DUPLICATE_CLIENT_UPDATE",
                "DUPLICATE_CLIENT_UPDATE",
                "ERR_STALE_OR_WRONG_ROUND",
                "ROUND_ID_MISMATCH",
                "ERR_REPLAY_NONCE",
            }:
                replay_rejected += 1
        else:
            raise ValueError(f"Unsupported security telemetry event_type: {kind!r}")

    return {
        "hmdr": compute_hash_mismatch_detection_rate(tampered_total, tampered_detected),
        "frr": compute_false_rejection_rate(valid_total, valid_falsely_rejected),
        "rrr": compute_replay_rejection_rate(replay_total, replay_rejected),
        "total_events": len(round_events),
    }


def build_default_security_test_matrix() -> list[dict[str, str]]:
    """Return canonical GD3 Security Test Matrix grounded in fl_contract.md & hash_contract.md v0.2."""
    return [
        {
            "test_id": "SEC-TM-01",
            "security_scenario": "Valid client update round-trip through G3 -> C3 -> C2 -> G5/G6",
            "threat_attack": "Baseline Benign Integrity (False Rejection check)",
            "input_or_condition": "Valid ClientUpdatePackage with canonical state_dict order, valid SHA-256, unique nonce & round_id==t",
            "expected_behavior": "Accepted into S(t); HMDR N/A, contributes denominator to FRR (0 false rejections expected)",
            "related_metric": "FRR; Overhead (CFG-B)",
            "evidence_required": "G4 validation JSON log, round_id ledger record, checkpoint & hash match trace",
            "responsible_module": "C2 (src/fl/server.py), C3 (src/federated/serialization.py), integration bridge",
            "status": "READY_FOR_GD3_EXECUTION",
            "dependency": "W08 Blockchain Ledger / CFG-B runner",
            "notes": "C3->C2 key reordering via reorder_state_dict_for_model() verified in W05 PR #42",
        },
        {
            "test_id": "SEC-TM-02",
            "security_scenario": "Payload bit/weight tampering in transit (G4 weights_sha256 mismatch)",
            "threat_attack": "MITM / Unauthorized Weights Modification",
            "input_or_condition": "Mutate >=1 float32 entry in updated_state_dict without updating weights_sha256 or ledger hash",
            "expected_behavior": "Reject with WEIGHTS_HASH_MISMATCH / ERR_HASH_MISMATCH before FedAvg",
            "related_metric": "HMDR",
            "evidence_required": "Rejected update log with client_id, expected vs actual SHA-256",
            "responsible_module": "C2 (src/fl/validation.py), C3 (G5-G6 verifier)",
            "status": "PARTIAL_LOCAL_READY_PENDING_W08_A4",
            "dependency": "W08-A4 weight-tampering script & CFG-B Smart Contract verifier",
            "notes": "Local C2 hash check exists in src/fl/validation.py; on-chain G5-G6 cross-check awaits GD3 C3",
        },
        {
            "test_id": "SEC-TM-03",
            "security_scenario": "Corrupted sgod-torch-bin-v1 binary frame checksum",
            "threat_attack": "Wire Serialization Corruption / Payload Tampering",
            "input_or_condition": "Flip byte inside serialized weights envelope after MAGIC_HEADER 'SGOD'",
            "expected_behavior": "Raise SerializationError during deserialize_weights() before model load",
            "related_metric": "HMDR",
            "evidence_required": "Serialization exception log and zero propagation to FLServer",
            "responsible_module": "C3 (src/federated/serialization.py, src/fl/transport.py)",
            "status": "UNIT_VERIFIED_W04_AWAITING_GD3_HARNESS",
            "dependency": "W08-A4 harness",
            "notes": "Serialization SHA-256 covers metadata + little-endian tensor bytes",
        },
        {
            "test_id": "SEC-TM-04",
            "security_scenario": "Metadata JSON tampering (num_samples or participant_id altered vs committed metadata_hash)",
            "threat_attack": "Metadata Forgery / n_k Inflation After Commit",
            "input_or_condition": "Modify num_samples or participant_id vs canonical metadata_hash recorded on ledger",
            "expected_behavior": "Reject on metadata_hash mismatch before weighted FedAvg",
            "related_metric": "HMDR",
            "evidence_required": "On-chain vs off-chain metadata diff log",
            "responsible_module": "C3 (hash_contract.md Draft v0.2), C2 (FLServer)",
            "status": "PENDING_W08_C3_METADATA_HASH_IMPL",
            "dependency": "C3 GD3 metadata_hash implementation & W08-A4 scenario",
            "notes": "Per hash_contract.md section 11.5, hash detects post-commit edits, not pre-commit false self-reporting",
        },
        {
            "test_id": "SEC-TM-05",
            "security_scenario": "Global model weights tampered in G3 broadcast (Server -> Client)",
            "threat_attack": "Downlink Model Tampering (G3)",
            "input_or_condition": "Modify global_state_dict or global_model_hash in GlobalWeightsPackage",
            "expected_behavior": "Client G3 gate aborts load with ERR_HASH_MISMATCH",
            "related_metric": "HMDR",
            "evidence_required": "B3 client rejection event log",
            "responsible_module": "B3 (src/w05_b3/), fl_contract.md section 3.2",
            "status": "PENDING_W08_B3_A4",
            "dependency": "W08-A1 Threat Model, W08-A4, B3 G3 client gate",
            "notes": "Defined in fl_contract.md section 3.2 rule 5",
        },
        {
            "test_id": "SEC-TM-06",
            "security_scenario": "Same-round duplicate client update submission",
            "threat_attack": "Intra-Round Replay Attack",
            "input_or_condition": "Submit valid ClientUpdatePackage twice for identical (task_id, round_id, client_id)",
            "expected_behavior": "Accept first valid package; reject second with DUPLICATE_CLIENT_UPDATE / ERR_DUPLICATE_CLIENT_UPDATE",
            "related_metric": "RRR; FRR (ensure first valid accepted)",
            "evidence_required": "accepted_updates count == 1, rejected_updates entry with DUPLICATE_CLIENT_UPDATE",
            "responsible_module": "C2 (src/fl/validation.py, src/fl/server.py)",
            "status": "IMPLEMENTED_C2_PENDING_GD3_E2E_RUN",
            "dependency": "W08-A4 attack script",
            "notes": "Dedup tracked by (task_id, round_id, client_id) in UpdateValidator",
        },
        {
            "test_id": "SEC-TM-07",
            "security_scenario": "Cross-round stale replay or future round injection",
            "threat_attack": "Cross-Round Replay Attack (Stale / Future Round)",
            "input_or_condition": "Submit update carrying round_id = t - 1 or round_id = t + 1 when server round_id == t",
            "expected_behavior": "Reject with ROUND_ID_MISMATCH / ERR_STALE_OR_WRONG_ROUND",
            "related_metric": "RRR",
            "evidence_required": "rejected_updates trace showing expected round_id vs received round_id",
            "responsible_module": "C2 (src/fl/validation.py)",
            "status": "IMPLEMENTED_C2_PENDING_GD3_E2E_RUN",
            "dependency": "W08-A4 attack script",
            "notes": "PR #44 (C1) also prevents bool/float round_id coercion",
        },
        {
            "test_id": "SEC-TM-08",
            "security_scenario": "Nonce / update_id reuse across rounds or tasks",
            "threat_attack": "Nonce Replay / Ledger Collision Attack",
            "input_or_condition": "Reuse previously committed nonce or update_id in a subsequent round or spoofed task",
            "expected_behavior": "Reject duplicate nonce/update_id via off-chain/on-chain registry",
            "related_metric": "RRR",
            "evidence_required": "Blockchain/nonce ledger rejection log",
            "responsible_module": "C3 (Blockchain Smart Contract / Nonce Registry)",
            "status": "PENDING_W08_C3_A1_A4",
            "dependency": "C3 Smart Contract nonce scope confirmation & W08-A4",
            "notes": "Open question from hash_contract.md section 15.3: nonce uniqueness scope",
        },
        {
            "test_id": "SEC-TM-09",
            "security_scenario": "Label-flipping data poisoning on minority FL client(s)",
            "threat_attack": "Data Poisoning (Targeted/Untargeted Label Flip)",
            "input_or_condition": "Malicious client(s) flip DoS/Fuzzy/Gear/RPM labels to 'normal' before local training; valid SHA-256 computed honestly",
            "expected_behavior": "Hash check passes (per hash_contract section 11.1); Layer-2 defense / robust aggregation or impact measured via ΔMacro-F1 & ΔFNR",
            "related_metric": "ΔMacro-F1; ΔFNR (overall & DoS/Fuzzy/Gear/RPM)",
            "evidence_required": "Clean vs Poisoned test predictions .npz evaluated via Phase2Evaluator(require_comparable=True)",
            "responsible_module": "A3 (evaluation), A1/C2 (D-06 Krum/Median decision), W08-A4",
            "status": "PENDING_W08_A1_A4_D06",
            "dependency": "W08-A1 Threat Model (malicious fraction f/K), W08-A4 poisoning script, Mentor D-06",
            "notes": "Proves hash_contract section 11.1: SHA-256 alone cannot detect poisoning committed before hashing",
        },
        {
            "test_id": "SEC-TM-10",
            "security_scenario": "Byzantine / Model poisoning (sign-flip or scaled gradient upload)",
            "threat_attack": "Model Poisoning / Byzantine Update",
            "input_or_condition": "Malicious client uploads scaled (-alpha * delta) or extreme finite weights with valid SHA-256",
            "expected_behavior": "Measure ΔMacro-F1 & ΔFNR under FedAvg baseline vs Layer-2 defense (Krum/Median if D-06 approved)",
            "related_metric": "ΔMacro-F1; ΔFNR (DoS/Fuzzy/Gear/RPM); FRR (honest Non-IID drift)",
            "evidence_required": "Comparable clean/attacked Test metrics CSV/JSON + Layer-2 acceptance log",
            "responsible_module": "C2 (aggregation/Layer-2), A3 (metrics), W08-A1, W08-A4",
            "status": "PENDING_W08_A1_A4_D06",
            "dependency": "W08-A1 Threat Model, W08-A4 scenarios, Mentor D-06",
            "notes": "Also verify FRR on benign Non-IID clients if outlier filtering (Krum/Median) is enabled",
        },
        {
            "test_id": "SEC-TM-11",
            "security_scenario": "NaN / ±Inf parameter injection in G4 update",
            "threat_attack": "Availability / Poisoning via Non-Finite Weights",
            "input_or_condition": "Inject NaN or +Inf into one parameter tensor; compute matching SHA-256 if bypass attempt",
            "expected_behavior": "Reject with NON_FINITE_TENSOR:<key> / ERR_NONFINITE_WEIGHTS; preserve W_t if |S(t)| == 0",
            "related_metric": "ΔMacro-F1 (0 degradation when blocked); HMDR/Validation Rejection",
            "evidence_required": "UpdateValidator rejection log and round_failed fallback state",
            "responsible_module": "C2 (src/fl/validation.py, src/fl/aggregation.py), C3 (serialization.py)",
            "status": "IMPLEMENTED_C2_PENDING_GD3_E2E_RUN",
            "dependency": "W08-A4 negative suite",
            "notes": "Fallback W_t <- W_{t-1} avoids NaN poisoning of global model",
        },
        {
            "test_id": "SEC-TM-12",
            "security_scenario": "Unregistered / cross-architecture model_signature or key mismatch",
            "threat_attack": "Model Version Confusion / Unauthorized Architecture Injection",
            "input_or_condition": "Submit update with mismatched model_signature, model_version, or state_dict_keys",
            "expected_behavior": "Reject with MODEL_SIGNATURE_MISMATCH / STATE_DICT_KEYS_MISMATCH before FedAvg",
            "related_metric": "FRR (verify compliant profile passes); Validation Integrity",
            "evidence_required": "Rejection trace in FLServer.rejected_updates",
            "responsible_module": "C2 (src/fl/validation.py), A1 (model_interface.md)",
            "status": "IMPLEMENTED_C2_PENDING_GD3_E2E_RUN",
            "dependency": "W08-A4 negative suite",
            "notes": "Protects multi-profile 18f/23f/22f and W06 1D-CNN/LSTM transitions",
        },
        {
            "test_id": "SEC-TM-13",
            "security_scenario": "Invalid num_samples (bool/float/<=0) or unverified sample count claim",
            "threat_attack": "Weight-Dominance Spoofing in FedAvg",
            "input_or_condition": "Pass num_samples=True, 0, -5, NaN, or disproportionately inflated n_k",
            "expected_behavior": "Type/range violations rejected with ERR_INVALID_NUM_SAMPLES; declared n_k audited against B1 expected_num_samples.json",
            "related_metric": "FRR; ΔMacro-F1 under weight-inflation",
            "evidence_required": "Validation log + B1 expected_num_samples cross-check log",
            "responsible_module": "C2 (src/fl/validation.py), B1 (results/client_stats/v1/), A1/A4",
            "status": "PARTIAL_LOCAL_READY_PENDING_W08_A1_A4",
            "dependency": "W08-A1 n_k audit policy & hash_contract section 12 item 6",
            "notes": "PR #30 (B1) provides expected_num_samples.json for cross-verification",
        },
        {
            "test_id": "SEC-TM-14",
            "security_scenario": "Strict order / key-order discrepancy during C3->C2 deserialization (Benign Compatibility)",
            "threat_attack": "Benign Operational Risk (False Rejection Check)",
            "input_or_condition": "Decode G4 envelope via C3 (alphabetical order) without vs with reorder_state_dict_for_model()",
            "expected_behavior": "Without bridge triggers STATE_DICT_KEYS_MISMATCH (FRR spike); with bridge FRR == 0.0",
            "related_metric": "FRR",
            "evidence_required": "A1 W05 PR #39 contract test & PR #42 E2E bridge test logs",
            "responsible_module": "C3 (transport.py), A2/C2 integration bridge (src/integration/fl_e2e_bridge.py)",
            "status": "VERIFIED_W05_BASELINE_MONITOR_GD3",
            "dependency": "Keep bridge active in CFG-B W08 runner",
            "notes": "Root cause documented in docs/model_interface.md v1.0 section 6.2",
        },
        {
            "test_id": "SEC-TM-15",
            "security_scenario": "End-to-end Blockchain verification latency & network overhead (CFG-B vs CFG-A)",
            "threat_attack": "System Overhead / Scalability Bottleneck under Security Controls",
            "input_or_condition": "Execute K clients over >=3 rounds in CFG-A (FL-only) vs CFG-B (FL + Blockchain hash verify)",
            "expected_behavior": "Measure separated ids_inference_ms, fl_communication_ms, blockchain_verify_ms, bytes_tx, bytes_rx",
            "related_metric": "Overhead (latency ms, Δround_ms, verify_share_ratio, bytes_tx/rx)",
            "evidence_required": "CFG-A vs CFG-B round telemetry JSON/CSV with seed and hardware environment logged",
            "responsible_module": "C2 (FLServer), C3 (Blockchain), C4 (Docker benchmark), A3 (W08 aggregator)",
            "status": "PENDING_CFG_B_AND_CFG_A_LOGS",
            "dependency": "W07 CFG-A FL baseline telemetry & W08 CFG-B Blockchain benchmark",
            "notes": "3-layer latency breakdown required by fl_contract.md section 5.2 and A4 P5",
        },
        {
            "test_id": "SEC-TM-16",
            "security_scenario": "CAN input domain spoofing / boundary noise prior to local training or inference",
            "threat_attack": "Adversarial Input Perturbation (DLC>8, CAN ID OOD, IAT spike)",
            "input_or_condition": "Feed malformed or perturbed CAN frames into model forward vs A4 guard",
            "expected_behavior": "Runtime guard validate_raw_can_batch() rejects out-of-domain DLC/mask/CAN-ID before scaling",
            "related_metric": "FRR (on valid frames); Attack detection stability (ΔFNR)",
            "evidence_required": "A4 guard rejection logs + clean/perturbed inference comparison",
            "responsible_module": "A4 (src/w05_a4/guards.py), C1/B2 preprocessor",
            "status": "PARTIAL_W05_A4_READY_PENDING_W08_A4",
            "dependency": "W05 PR #45 merge & W08-A4 expansion",
            "notes": "Grounded in W05-A4 Weakness W05-A4-W05 (weakness_catalog_w06.json)",
        },
    ]


def validate_security_test_matrix(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate completeness, unique test_id, and required columns of Security Test Matrix."""
    if not rows:
        raise ValueError("Security Test Matrix must contain at least one test case.")

    seen_ids: set[str] = set()
    status_counts: dict[str, int] = {}
    for idx, row in enumerate(rows):
        missing_cols = [col for col in REQUIRED_MATRIX_COLUMNS if col not in row]
        if missing_cols:
            raise ValueError(f"Row {idx} missing required columns: {missing_cols}")
        for col in REQUIRED_MATRIX_COLUMNS:
            val = str(row[col]).strip()
            if not val:
                raise ValueError(f"Row {idx} column {col!r} must be non-empty.")
        tid = str(row["test_id"]).strip()
        if tid in seen_ids:
            raise ValueError(f"Duplicate test_id in Security Test Matrix: {tid!r}")
        seen_ids.add(tid)
        st = str(row["status"]).strip()
        status_counts[st] = status_counts.get(st, 0) + 1

    return {
        "valid": True,
        "total_cases": len(rows),
        "unique_test_ids": len(seen_ids),
        "status_counts": dict(sorted(status_counts.items())),
    }


def audit_matrix_contract_coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit that the Security Test Matrix covers all GD3 metrics and A1/C3 security gates."""
    joined_metrics = " | ".join(str(r.get("related_metric", "")) for r in rows)
    joined_all = " | ".join(
        " ".join(str(r.get(k, "")) for k in ("security_scenario", "threat_attack", "expected_behavior", "notes"))
        for r in rows
    )
    required_metric_tokens = ("HMDR", "FRR", "RRR", "ΔMacro-F1", "ΔFNR", "Overhead")
    required_gate_tokens = (
        "WEIGHTS_HASH_MISMATCH",
        "ERR_HASH_MISMATCH",
        "DUPLICATE_CLIENT_UPDATE",
        "ERR_STALE_OR_WRONG_ROUND",
        "NON_FINITE_TENSOR",
        "MODEL_SIGNATURE_MISMATCH",
        "ERR_INVALID_NUM_SAMPLES",
        "D-06",
    )
    missing_metrics = [tok for tok in required_metric_tokens if tok not in joined_metrics]
    missing_gates = [tok for tok in required_gate_tokens if tok not in joined_all]
    return {
        "covered": not missing_metrics and not missing_gates,
        "missing_metric_tokens": missing_metrics,
        "missing_gate_tokens": missing_gates,
        "total_cases_audited": len(rows),
    }
