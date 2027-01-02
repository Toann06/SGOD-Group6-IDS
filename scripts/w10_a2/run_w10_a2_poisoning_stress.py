"""SGOD-P3-W10-A2: Reproducible Multi-Round Noisy & Poisoned FL Stress Audit CLI.

Executes 25 controlled multi-round FL stress scenarios × 2 real frozen GD2 checkpoints
(W05 MLP 23f v1.0.0 & W06 1D-CNN 23f v2.0.0) = 50 runs (150 FL rounds, 750 submissions)
on real HCRL 100k C1 purged temporal splits (Train=70,923; Val=12,011; Locked Test=15,002)
using `blockchain.simulator.PermissionedHashLedger` (`blockchain_simulator_v1`).

Exports (UTF-8 without BOM, LF, zero personal machine paths):
  - results/w10_a2/w10_a2_multiround_matrix.csv        (50 rows — scenario-level metrics for W10-A3/A4)
  - results/w10_a2/w10_a2_per_round_trajectory.csv     (150 rows — round-by-round drift & quarantine)
  - results/w10_a2/w10_a2_stress_summary.json          (full structured summary, KPIs, partitions, timing)
  - results/w10_a2/w10_a2_probe_stratification.json    (5-class stratified vs W09 3-class prefix probe proof)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from src.w10_a2.poisoning_stress_runner import MultiRoundScenarioResult

_PKG_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_W10_NUM_CLIENTS = 5
EXPECTED_NUM_CLASSES = 5


def _ensure_repo_on_path() -> None:
    root_str = str(_PKG_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _verify_split_disjointness(
    sf_tr: Sequence[Any],
    sl_tr: Sequence[Any],
    sf_va: Sequence[Any],
    sl_va: Sequence[Any],
    sf_te: Sequence[Any],
    sl_te: Sequence[Any],
) -> None:
    """Enforce zero canonical (source_file, source_line) overlap across Train, Val, and Test."""
    if len(sf_tr) != len(sl_tr) or len(sf_va) != len(sl_va) or len(sf_te) != len(sl_te):
        raise ValueError("SPLIT_METADATA_LENGTH_MISMATCH")

    tr_ids = {(str(f), int(ln)) for f, ln in zip(sf_tr, sl_tr)}
    va_ids = {(str(f), int(ln)) for f, ln in zip(sf_va, sl_va)}
    te_ids = {(str(f), int(ln)) for f, ln in zip(sf_te, sl_te)}

    if len(tr_ids) != len(sf_tr):
        raise ValueError("SPLIT_INTERNAL_DUPLICATE_IDS:train")
    if len(va_ids) != len(sf_va):
        raise ValueError("SPLIT_INTERNAL_DUPLICATE_IDS:val")
    if len(te_ids) != len(sf_te):
        raise ValueError("SPLIT_INTERNAL_DUPLICATE_IDS:test")

    tr_va_overlap = len(tr_ids & va_ids)
    tr_te_overlap = len(tr_ids & te_ids)
    va_te_overlap = len(va_ids & te_ids)

    if tr_va_overlap > 0:
        raise ValueError(f"SPLIT_LEAKAGE:train_val_overlap={tr_va_overlap}")
    if tr_te_overlap > 0:
        raise ValueError(f"SPLIT_LEAKAGE:train_test_overlap={tr_te_overlap}")
    if va_te_overlap > 0:
        raise ValueError(f"SPLIT_LEAKAGE:val_test_overlap={va_te_overlap}")


def _validate_cli_config(
    *,
    export_dir: Path,
    num_rounds: int,
    num_clients: int,
    samples_per_client: int,
    probe_size: int,
    min_per_class: int,
    trim_k: int,
    seed: int,
) -> None:
    """Validate CLI parameters and split directories upfront before loading checkpoints or data."""
    _check_positive_int("num_rounds", num_rounds)
    _check_positive_int("num_clients", num_clients)
    if num_clients != OFFICIAL_W10_NUM_CLIENTS:
        raise ValueError(
            f"DEFAULT_W10_SCENARIOS_REQUIRES_NUM_CLIENTS_{OFFICIAL_W10_NUM_CLIENTS}: "
            f"got num_clients={num_clients} (scenario IDs and KPI keys encode 1of5/2of5 ratios)"
        )
    _check_positive_int("samples_per_client", samples_per_client)
    _check_positive_int("probe_size", probe_size)
    if probe_size < EXPECTED_NUM_CLASSES:
        raise ValueError(
            f"PROBE_SIZE_BELOW_NUM_CLASSES: probe_size={probe_size} < {EXPECTED_NUM_CLASSES}"
        )
    _check_positive_int("min_per_class", min_per_class)
    _check_non_negative_int("trim_k", trim_k)
    _check_non_negative_int("seed", seed)

    train_dir = export_dir / "train"
    val_dir = export_dir / "val"
    test_dir = export_dir / "test"
    for split_name, split_path in (("train", train_dir), ("val", val_dir), ("test", test_dir)):
        if not split_path.is_dir():
            raise FileNotFoundError(f"MISSING_SPLIT_DIR:{split_name}:{split_path}")
    resolved = {train_dir.resolve(), val_dir.resolve(), test_dir.resolve()}
    if len(resolved) != 3:
        raise ValueError("SPLIT_LEAKAGE:split_directories_must_be_distinct")


def _compute_w10_kpi_summary(results: Sequence[MultiRoundScenarioResult]) -> dict[str, Any]:
    clean_iid = [r for r in results if r.scenario_group == "clean_baseline"]
    clean_non_iid = [r for r in results if r.scenario_group == "clean_non_iid"]
    transit_no_verify = [r for r in results if r.scenario_id == "transit_exp_1of5_no_verify"]
    transit_l1 = [r for r in results if r.scenario_id == "transit_exp_1of5_l1"]
    poison_l1 = [r for r in results if r.scenario_group == "poisoning_valid_hash" and r.policy == "l1_only_fedavg"]
    poison_1of5_l123 = [
        r
        for r in results
        if r.scenario_id in ("poison_sign_flip_1of5_l123", "poison_scaling_1of5_l123")
    ]
    poison_2of5_l123 = [r for r in results if r.scenario_id == "poison_sign_flip_2of5_l123"]
    poison_1of5_trimmed = [r for r in results if r.scenario_id == "poison_sign_flip_1of5_trimmed"]
    poison_2of5_trimmed = [r for r in results if r.scenario_id == "poison_sign_flip_2of5_trimmed"]
    targeted_l1 = [r for r in results if r.scenario_id == "poison_targeted_gear_rpm_1of5_l1"]
    targeted_strat5 = [r for r in results if r.scenario_id == "poison_targeted_gear_rpm_1of5_l123_strat5"]
    targeted_prefix3 = [r for r in results if r.scenario_id == "poison_targeted_gear_rpm_1of5_l123_prefix3"]
    non_iid_poison_l1 = [r for r in results if r.scenario_id == "poison_sign_flip_1of5_non_iid_l1"]
    non_iid_poison_l123 = [r for r in results if r.scenario_id == "poison_sign_flip_1of5_non_iid_l123"]
    non_iid_poison_trimmed = [r for r in results if r.scenario_id == "poison_sign_flip_1of5_non_iid_trimmed"]

    def _ratio_str(num: int, den: int) -> str:
        return f"{num}/{den}"

    return {
        "total_runs": len(results),
        "total_fl_rounds": sum(r.num_rounds for r in results),
        "total_client_submissions": sum(r.total_submissions for r in results),
        "clean_iid_benign_false_rejections": _ratio_str(
            sum(r.total_honest_false_rejected for r in clean_iid),
            sum(r.total_honest_submissions for r in clean_iid),
        ),
        "clean_non_iid_benign_false_rejections": _ratio_str(
            sum(r.total_honest_false_rejected for r in clean_non_iid),
            sum(r.total_honest_submissions for r in clean_non_iid),
        ),
        "transit_tampering_l1_blocked": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in transit_l1),
            sum(r.total_malicious_submissions for r in transit_l1),
        ),
        "worst_delta_macro_f1_transit_no_verify": round(
            min((r.delta_macro_f1 for r in transit_no_verify), default=0.0), 6
        ),
        "worst_delta_macro_f1_transit_l1": round(
            min((r.delta_macro_f1 for r in transit_l1), default=0.0), 6
        ),
        "valid_hash_poison_l1_only_blocked": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in poison_l1),
            sum(r.total_malicious_submissions for r in poison_l1),
        ),
        "worst_delta_macro_f1_poison_l1_only": round(
            min((r.delta_macro_f1 for r in poison_l1), default=0.0), 6
        ),
        "valid_hash_poison_1of5_l123_quarantined": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in poison_1of5_l123),
            sum(r.total_malicious_submissions for r in poison_1of5_l123),
        ),
        "worst_delta_macro_f1_poison_1of5_l123": round(
            min((r.delta_macro_f1 for r in poison_1of5_l123), default=0.0), 6
        ),
        "valid_hash_poison_2of5_l123_quarantined": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in poison_2of5_l123),
            sum(r.total_malicious_submissions for r in poison_2of5_l123),
        ),
        "worst_delta_macro_f1_poison_2of5_l123": round(
            min((r.delta_macro_f1 for r in poison_2of5_l123), default=0.0), 6
        ),
        "worst_delta_macro_f1_poison_1of5_trimmed": round(
            min((r.delta_macro_f1 for r in poison_1of5_trimmed), default=0.0), 6
        ),
        "worst_delta_macro_f1_poison_2of5_trimmed": round(
            min((r.delta_macro_f1 for r in poison_2of5_trimmed), default=0.0), 6
        ),
        "targeted_gear_rpm_l1_only_blocked": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in targeted_l1),
            sum(r.total_malicious_submissions for r in targeted_l1),
        ),
        "targeted_gear_rpm_prefix3_quarantined": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in targeted_prefix3),
            sum(r.total_malicious_submissions for r in targeted_prefix3),
        ),
        "targeted_gear_rpm_strat5_quarantined": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in targeted_strat5),
            sum(r.total_malicious_submissions for r in targeted_strat5),
        ),
        "worst_delta_fnr_gear_targeted_prefix3": round(
            max(((r.delta_fnr_gear or 0.0) for r in targeted_prefix3), default=0.0), 6
        ),
        "worst_delta_fnr_gear_targeted_strat5": round(
            max(((r.delta_fnr_gear or 0.0) for r in targeted_strat5), default=0.0), 6
        ),
        "worst_delta_fnr_rpm_targeted_prefix3": round(
            max(((r.delta_fnr_rpm or 0.0) for r in targeted_prefix3), default=0.0), 6
        ),
        "worst_delta_fnr_rpm_targeted_strat5": round(
            max(((r.delta_fnr_rpm or 0.0) for r in targeted_strat5), default=0.0), 6
        ),
        "non_iid_poison_1of5_l1_blocked": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in non_iid_poison_l1),
            sum(r.total_malicious_submissions for r in non_iid_poison_l1),
        ),
        "non_iid_poison_1of5_l123_quarantined": _ratio_str(
            sum(r.total_malicious_blocked_or_quarantined for r in non_iid_poison_l123),
            sum(r.total_malicious_submissions for r in non_iid_poison_l123),
        ),
        "non_iid_poison_1of5_l123_benign_false_rejections": _ratio_str(
            sum(r.total_honest_false_rejected for r in non_iid_poison_l123),
            sum(r.total_honest_submissions for r in non_iid_poison_l123),
        ),
        "worst_delta_macro_f1_non_iid_poison_l1": round(
            min((r.delta_macro_f1 for r in non_iid_poison_l1), default=0.0), 6
        ),
        "worst_delta_macro_f1_non_iid_poison_l123": round(
            min((r.delta_macro_f1 for r in non_iid_poison_l123), default=0.0), 6
        ),
        "worst_delta_macro_f1_non_iid_poison_trimmed": round(
            min((r.delta_macro_f1 for r in non_iid_poison_trimmed), default=0.0), 6
        ),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV to {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_w10_a2_audit(
    export_dir: Path,
    out_root: Path,
    *,
    checkpoint_root: Path | None = None,
    num_rounds: int = 3,
    num_clients: int = OFFICIAL_W10_NUM_CLIENTS,
    samples_per_client: int = 512,
    probe_size: int = 2000,
    min_per_class: int = 150,
    trim_k: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full 50-run (150 FL rounds) W10-A2 stress audit on real HCRL 100k splits."""
    _validate_cli_config(
        export_dir=export_dir,
        num_rounds=num_rounds,
        num_clients=num_clients,
        samples_per_client=samples_per_client,
        probe_size=probe_size,
        min_per_class=min_per_class,
        trim_k=trim_k,
        seed=seed,
    )

    _ensure_repo_on_path()
    t0 = time.perf_counter()
    ckpt_base = checkpoint_root if checkpoint_root is not None else _PKG_ROOT

    from models.w04_a2 import verify_checkpoint as verify_w04_mlp_checkpoint
    from models.w05_a2.feature_profiles import (
        ScalerStats,
        apply_scaler,
        build_causal_23_and_22_features,
    )
    from models.w06_a2.sequence_features import (
        SequenceScalerStats,
        apply_sequence_scaler,
        build_causal_23_and_22_with_segments,
        materialize_causal_sequences,
    )
    from models.w06_a2.sequence_models import verify_checkpoint as verify_w06_checkpoint
    from scripts.w08_a2.run_w08_a2_impact_audit import _load_test_split
    from src.w09_a2.fl_integrity_runner import evaluate_model_snapshot
    from src.w10_a2.poisoning_stress_runner import (
        DEFAULT_W10_SCENARIOS,
        MODULE_VERSION,
        build_client_partitions,
        build_prefix_val_probe,
        build_stratified_val_probe,
        result_to_json_dict,
        run_multiround_stress_scenario,
    )

    # Load real HCRL 100k purged temporal Train / Val / Test splits and verify zero overlap!
    x18_tr, y_tr, ts_tr, sf_tr, sl_tr = _load_test_split(export_dir / "train", require_all_classes=True)
    x18_va, y_va, ts_va, sf_va, sl_va = _load_test_split(export_dir / "val", require_all_classes=True)
    x18_te, y_te, ts_te, sf_te, sl_te = _load_test_split(export_dir / "test", require_all_classes=True)
    _verify_split_disjointness(sf_tr, sl_tr, sf_va, sl_va, sf_te, sl_te)

    val_record_ids = [(str(f), int(ln)) for f, ln in zip(sf_va, sl_va)]
    test_record_ids = [(str(f), int(ln)) for f, ln in zip(sf_te, sl_te)]

    # Build 5-class stratified Validation-only probe AND legacy W09 prefix probe for ablation
    strat5_idx, strat5_meta = build_stratified_val_probe(
        y_va,
        target_size=probe_size,
        min_per_class=min_per_class,
        seed=seed,
        require_all_classes=True,
    )
    prefix3_idx, prefix3_meta = build_prefix_val_probe(y_va, target_size=probe_size)
    probe_ids_by_mode = {
        "stratified_5class_val": [val_record_ids[int(i)] for i in strat5_idx],
        "legacy_w09_prefix_val": [val_record_ids[int(i)] for i in prefix3_idx],
    }

    # Build strictly disjoint IID and label-skewed Non-IID 5-client partitions from Train only
    iid_parts, iid_summary = build_client_partitions(
        y_tr,
        num_clients=num_clients,
        samples_per_client=samples_per_client,
        distribution="iid",
        seed=seed,
    )
    non_iid_parts, non_iid_summary = build_client_partitions(
        y_tr,
        num_clients=num_clients,
        samples_per_client=samples_per_client,
        distribution="non_iid",
        seed=seed + 1000,
    )
    partitions_by_dist = {"iid": iid_parts, "non_iid": non_iid_parts}

    # Prepare both frozen GD2 models + scaled features
    w05_pt = ckpt_base / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    mlp_model, mlp_meta = verify_w04_mlp_checkpoint(
        w05_pt, require_frozen=True, verify_sha256=True, map_location="cpu"
    )
    mlp_scaler = ScalerStats.from_dict(mlp_meta["scaler_stats"])
    mlp_x_tr_t = torch.from_numpy(
        apply_scaler(build_causal_23_and_22_features(x18_tr, ts_tr, sf_tr)[0], mlp_scaler)
    )
    mlp_x_va_t = torch.from_numpy(
        apply_scaler(build_causal_23_and_22_features(x18_va, ts_va, sf_va)[0], mlp_scaler)
    )
    mlp_x_te_t = torch.from_numpy(
        apply_scaler(build_causal_23_and_22_features(x18_te, ts_te, sf_te)[0], mlp_scaler)
    )
    mlp_init_state = {k: v.detach().cpu().clone() for k, v in mlp_model.state_dict().items()}
    mlp_init_snap, _ = evaluate_model_snapshot(mlp_model, mlp_x_te_t, y_te, temperature=1.0)

    w06_pt = ckpt_base / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    cnn_model, cnn_meta = verify_w06_checkpoint(w06_pt, require_frozen=True, verify_sha256=True)
    cnn_scaler = SequenceScalerStats.from_dict(cnn_meta["scaler_stats"])
    seq_len = int(cnn_meta["sequence_length"])
    cnn_temp = float(cnn_meta.get("calibration_temperature", 1.0))

    x23_tr_raw, _, seg_tr = build_causal_23_and_22_with_segments(x18_tr, ts_tr, sf_tr, sl_tr)
    cnn_x_tr_t = torch.from_numpy(
        materialize_causal_sequences(apply_sequence_scaler(x23_tr_raw, cnn_scaler), seg_tr, sequence_length=seq_len)
    )
    x23_va_raw, _, seg_va = build_causal_23_and_22_with_segments(x18_va, ts_va, sf_va, sl_va)
    cnn_x_va_t = torch.from_numpy(
        materialize_causal_sequences(apply_sequence_scaler(x23_va_raw, cnn_scaler), seg_va, sequence_length=seq_len)
    )
    x23_te_raw, _, seg_te = build_causal_23_and_22_with_segments(x18_te, ts_te, sf_te, sl_te)
    cnn_x_te_t = torch.from_numpy(
        materialize_causal_sequences(apply_sequence_scaler(x23_te_raw, cnn_scaler), seg_te, sequence_length=seq_len)
    )
    cnn_init_state = {k: v.detach().cpu().clone() for k, v in cnn_model.state_dict().items()}
    cnn_init_snap, _ = evaluate_model_snapshot(cnn_model, cnn_x_te_t, y_te, temperature=cnn_temp)

    model_bundles = [
        {
            "label": "mlp_23f",
            "model": mlp_model,
            "init_state": mlp_init_state,
            "init_snap": mlp_init_snap,
            "x_tr": mlp_x_tr_t,
            "x_va": mlp_x_va_t,
            "x_te": mlp_x_te_t,
            "temperature": 1.0,
            "meta": {
                "label": "mlp_23f",
                "checkpoint_file": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
                "model_id": mlp_meta["model_id"],
                "model_version": mlp_meta["model_version"],
                "model_signature": mlp_meta["model_signature"],
                "state_dict_sha256": mlp_meta["state_dict_sha256"],
                "calibration_temperature": 1.0,
            },
        },
        {
            "label": "cnn1d_23f",
            "model": cnn_model,
            "init_state": cnn_init_state,
            "init_snap": cnn_init_snap,
            "x_tr": cnn_x_tr_t,
            "x_va": cnn_x_va_t,
            "x_te": cnn_x_te_t,
            "temperature": cnn_temp,
            "meta": {
                "label": "cnn1d_23f",
                "checkpoint_file": "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
                "model_id": cnn_meta["model_id"],
                "model_version": cnn_meta["model_version"],
                "model_signature": cnn_meta["model_signature"],
                "state_dict_sha256": cnn_meta["state_dict_sha256"],
                "calibration_temperature": cnn_temp,
            },
        },
    ]

    all_results: list[MultiRoundScenarioResult] = []
    trajectory_rows: list[dict[str, Any]] = []

    for bundle in model_bundles:
        m_label = str(bundle["label"])
        x_va_all: torch.Tensor = bundle["x_va"]
        probe_slices = {
            "stratified_5class_val": (x_va_all[strat5_idx], y_va[strat5_idx]),
            "legacy_w09_prefix_val": (x_va_all[prefix3_idx], y_va[prefix3_idx]),
        }
        for spec in DEFAULT_W10_SCENARIOS:
            p_mode = str(spec["probe_mode"])
            x_probe, y_probe = probe_slices[p_mode]
            res = run_multiround_stress_scenario(
                scenario_spec=spec,
                model=bundle["model"],
                model_label=m_label,
                init_state=bundle["init_state"],
                x_train=bundle["x_tr"],
                y_train=y_tr,
                client_partitions=partitions_by_dist[spec["distribution"]],
                x_probe=x_probe,
                y_probe=y_probe,
                x_test=bundle["x_te"],
                y_test=y_te,
                init_test_snapshot=bundle["init_snap"],
                temperature=float(bundle["temperature"]),
                num_rounds=num_rounds,
                min_fit_clients=2,
                trim_k=trim_k,
                lr=1e-4,
                batch_size=64,
                seed=seed,
                require_real_simulator=True,
                probe_record_ids=probe_ids_by_mode[p_mode],
                test_record_ids=test_record_ids,
            )
            all_results.append(res)
            for pt in res.trajectory:
                trajectory_rows.append(
                    {
                        "scenario_id": res.scenario_id,
                        "scenario_group": res.scenario_group,
                        "model_label": res.model_label,
                        "distribution": res.distribution,
                        "policy": res.policy,
                        "probe_mode": res.probe_mode,
                        "round_id": pt.round_id,
                        "round_status": pt.round_status,
                        "submitted_clients": pt.submitted_clients,
                        "accepted_clients": pt.accepted_clients,
                        "rejected_l1_clients": pt.rejected_l1_clients,
                        "quarantined_l23_clients": pt.quarantined_l23_clients,
                        "honest_false_rejected": pt.honest_false_rejected,
                        "malicious_accepted": pt.malicious_accepted,
                        "malicious_blocked_or_quarantined": pt.malicious_blocked_or_quarantined,
                        "total_samples_aggregated": pt.total_samples_aggregated,
                        "aggregation_method_used": pt.aggregation_method_used,
                        "accuracy": round(pt.accuracy, 6),
                        "macro_f1": round(pt.macro_f1, 6),
                        "benign_fpr": "" if pt.benign_fpr is None else round(pt.benign_fpr, 6),
                        "fnr_dos": "" if pt.fnr_dos is None else round(pt.fnr_dos, 6),
                        "fnr_fuzzy": "" if pt.fnr_fuzzy is None else round(pt.fnr_fuzzy, 6),
                        "fnr_gear": "" if pt.fnr_gear is None else round(pt.fnr_gear, 6),
                        "fnr_rpm": "" if pt.fnr_rpm is None else round(pt.fnr_rpm, 6),
                        "delta_macro_f1_vs_init": round(pt.delta_macro_f1_vs_init, 6),
                        "reject_codes": ";".join(pt.reject_codes),
                        "triggered_rules": ";".join(pt.triggered_rules),
                        "global_hash_before": pt.global_hash_before,
                        "global_hash_after": pt.global_hash_after,
                        "global_hash_changed": pt.global_hash_changed,
                    }
                )
            print(
                f"[{m_label:9s} | {res.scenario_id:42s} | {res.policy:26s}] "
                f"dF1={res.delta_macro_f1:+.4f} "
                f"dGear={res.delta_fnr_gear or 0.0:+.4f} "
                f"dRPM={res.delta_fnr_rpm or 0.0:+.4f} "
                f"mal_blk={res.total_malicious_blocked_or_quarantined}/{res.total_malicious_submissions} "
                f"hon_fr={res.total_honest_false_rejected}/{res.total_honest_submissions} "
                f"rules={list(res.triggered_rules_summary)}",
                flush=True,
            )

    out_root.mkdir(parents=True, exist_ok=True)
    matrix_path = out_root / "w10_a2_multiround_matrix.csv"
    traj_path = out_root / "w10_a2_per_round_trajectory.csv"
    summary_path = out_root / "w10_a2_stress_summary.json"
    probe_path = out_root / "w10_a2_probe_stratification.json"

    _write_csv(matrix_path, [r.to_flat_csv_row() for r in all_results])
    _write_csv(traj_path, trajectory_rows)

    probe_payload = {
        "task_id": "SGOD-P3-W10-A2",
        "module_version": MODULE_VERSION,
        "test_split_locked": True,
        "probe_source_split": "val_only",
        "val_split_total_samples": len(y_va),
        "test_split_total_samples": len(y_te),
        "stratified_5class_probe": asdict(strat5_meta),
        "legacy_w09_prefix_probe": asdict(prefix3_meta),
    }
    probe_path.write_text(json.dumps(probe_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    actual_backend = all_results[0].ledger_backend if all_results else "unknown"
    if actual_backend != "blockchain_simulator_v1":
        raise RuntimeError(f"W10_REQUIRES_BLOCKCHAIN_SIMULATOR_V1: got {actual_backend!r}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary_payload = {
        "task_id": "SGOD-P3-W10-A2",
        "req_id": "REQ-09",
        "module_version": MODULE_VERSION,
        "dataset_scope": "HCRL_100k_C1_purged_temporal_split",
        "split_sizes": {
            "train": len(y_tr),
            "val": len(y_va),
            "test": len(y_te),
        },
        "test_split_locked": True,
        "ledger_backend": actual_backend,
        "ledger_production_disclaimer": (
            "Executed on in-memory blockchain_simulator_v1 (PermissionedHashLedger); "
            "NOT a deployed Hyperledger Fabric production network."
        ),
        "security_boundary_disclaimer": (
            "Layer 1 hash/ledger verification detects transit tampering, corrupted payloads, "
            "metadata drift, and replay attacks, but CANNOT stop malicious-but-valid model poisoning updates."
        ),
        "threshold_governance": "PENDING_MENTOR",
        "experiment_config": {
            "num_rounds": num_rounds,
            "num_clients": num_clients,
            "samples_per_client": samples_per_client,
            "probe_size": probe_size,
            "min_per_class": min_per_class,
            "trim_k": trim_k,
            "min_fit_clients": 2,
            "lr": 1e-4,
            "batch_size": 64,
            "seed": seed,
        },
        "models": [b["meta"] for b in model_bundles],
        "probe_stratification": {
            "stratified_5class_probe": asdict(strat5_meta),
            "legacy_w09_prefix_probe": asdict(prefix3_meta),
        },
        "client_partitions": {
            "iid": iid_summary,
            "non_iid": non_iid_summary,
        },
        "kpi_summary": _compute_w10_kpi_summary(all_results),
        "elapsed_seconds": elapsed_s,
        "runs": [result_to_json_dict(r) for r in all_results],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SGOD-P3-W10-A2 multi-round noisy & poisoned FL stress audit."
    )
    parser.add_argument(
        "export_dir",
        type=Path,
        help="Path to real HCRL 100k C1 export directory containing train/, val/, test/ splits.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_PKG_ROOT / "results" / "w10_a2",
        help="Output directory for CSV/JSON artifacts (default: results/w10_a2).",
    )
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--num-clients", type=int, default=OFFICIAL_W10_NUM_CLIENTS)
    parser.add_argument("--samples-per-client", type=int, default=512)
    parser.add_argument("--probe-size", type=int, default=2000)
    parser.add_argument("--min-per-class", type=int, default=150)
    parser.add_argument("--trim-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_w10_a2_audit(
        args.export_dir,
        args.out_dir,
        num_rounds=args.num_rounds,
        num_clients=args.num_clients,
        samples_per_client=args.samples_per_client,
        probe_size=args.probe_size,
        min_per_class=args.min_per_class,
        trim_k=args.trim_k,
        seed=args.seed,
    )
    kpi = summary["kpi_summary"]
    print(
        f"SGOD-P3-W10-A2 OK: {kpi['total_runs']} runs, {kpi['total_fl_rounds']} FL rounds, "
        f"ledger={summary['ledger_backend']}, elapsed={summary['elapsed_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
