"""SGOD-P3-W09-A2: Reproducible Intact vs Tampered FL Round Audit on Real Frozen Checkpoints.

Executes 14 FL integrity scenarios × 2 real frozen models (W05 MLP 23f & W06 1D-CNN 23f)
= 28 runs over real HCRL 100k C1 purged temporal Train/Test splits (15,002 Test samples).

Exports (with zero personal paths, UTF-8 without BOM, LF):
  - results/w09_a2/w09_a2_fl_integrity_matrix.csv (28 rows — before/after metrics for W09-A3)
  - results/w09_a2/w09_a2_fl_integrity_summary.json (full structured summary + KPIs)
  - results/w09_a2/w09_a2_verify_audit_log.jsonl (per-submission verification & reject log)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from scripts.w08_a2.run_w08_a2_impact_audit import _load_test_split  # noqa: E402
from src.w09_a2.fl_integrity_runner import (  # noqa: E402
    DEFAULT_SCENARIOS,
    MODULE_VERSION,
    build_honest_client_updates,
    evaluate_model_snapshot,
    run_fl_integrity_scenario,
)


def _compute_kpi_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    transit_verified = [
        r for r in results
        if r["scenario_group"] == "transit_tampering" and r["defense_mode"] == "layer1_hash_ledger"
    ]
    replay_meta = [r for r in results if r["scenario_group"] == "replay_and_metadata"]
    intact_l1 = [r for r in results if r["scenario_id"] == "intact_all_honest_l1"]
    intact_l123 = [r for r in results if r["scenario_id"] == "intact_all_honest_l123"]
    poison_l1 = [
        r for r in results
        if r["scenario_group"] == "valid_hash_poisoning" and r["defense_mode"] == "layer1_hash_ledger"
    ]
    poison_l123 = [
        r for r in results
        if r["scenario_group"] == "valid_hash_poisoning" and r["defense_mode"] == "three_layer_gate"
    ]

    transit_blocked = sum(1 for r in transit_verified if r["rejected_submissions"] == 1 and r["accepted_clients"] == 2)
    replay_meta_rejected_total = sum(r["rejected_submissions"] for r in replay_meta)
    replay_meta_expected_rejects = sum(r["total_submissions"] - 2 for r in replay_meta)
    intact_false_rejects = sum(r["rejected_submissions"] for r in (intact_l1 + intact_l123))
    poison_l1_bypassed = sum(1 for r in poison_l1 if r["accepted_clients"] == 3 and r["rejected_submissions"] == 0)
    poison_l123_quarantined = sum(1 for r in poison_l123 if r["quarantined_submissions"] == 1 and r["accepted_clients"] == 2)

    return {
        "total_runs": len(results),
        "intact_benign_false_rejections": intact_false_rejects,
        "transit_tampering_l1_blocked": f"{transit_blocked}/{len(transit_verified)}",
        "replay_and_metadata_l1_blocked": f"{replay_meta_rejected_total}/{replay_meta_expected_rejects}",
        "valid_hash_poisoning_l1_bypassed": f"{poison_l1_bypassed}/{len(poison_l1)}",
        "valid_hash_poisoning_l123_quarantined": f"{poison_l123_quarantined}/{len(poison_l123)}",
        "worst_delta_macro_f1_l1_only_poisoning": round(
            min((r["delta_macro_f1"] for r in poison_l1), default=0.0), 6
        ),
        "worst_delta_macro_f1_l123_poisoning": round(
            min((r["delta_macro_f1"] for r in poison_l123), default=0.0), 6
        ),
    }


def run_w09_a2_audit(
    export_dir: Path,
    out_root: Path,
    *,
    checkpoint_root: Path | None = None,
    samples_per_client: int = 512,
    probe_slice_size: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 28 intact-vs-tampered FL integrity runs on frozen MLP 23f & 1D-CNN 23f."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"INVALID_SEED: seed must be int, got {seed!r}")
    if isinstance(samples_per_client, bool) or not isinstance(samples_per_client, int):
        raise TypeError(f"INVALID_SAMPLES_PER_CLIENT: {samples_per_client!r}")
    if samples_per_client <= 0:
        raise ValueError(f"INVALID_SAMPLES_PER_CLIENT: {samples_per_client!r}")
    if isinstance(probe_slice_size, bool) or not isinstance(probe_slice_size, int):
        raise TypeError(f"INVALID_PROBE_SLICE_SIZE: {probe_slice_size!r}")
    if probe_slice_size <= 0:
        raise ValueError(f"INVALID_PROBE_SLICE_SIZE: {probe_slice_size!r}")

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

    x18_tr, y_tr, ts_tr, sf_tr, sl_tr = _load_test_split(export_dir / "train", require_all_classes=True)
    x18_te, y_te, ts_te, sf_te, sl_te = _load_test_split(export_dir / "test", require_all_classes=True)
    val_dir = export_dir / "val"
    has_val_probe = (val_dir / "X.npy").is_file()
    if has_val_probe:
        x18_va, y_va, ts_va, sf_va, sl_va = _load_test_split(val_dir, require_all_classes=True)
        probe_split_label = f"validation_only ({min(probe_slice_size, len(y_va)):,} of {len(y_va):,} val samples; Test 100% locked)"
    else:
        x18_va, y_va, ts_va, sf_va, sl_va = x18_tr, y_tr, ts_tr, sf_tr, sl_tr
        probe_split_label = f"train_fallback ({min(probe_slice_size, len(y_va)):,} samples; Test 100% locked)"

    all_results: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    models_meta: list[dict[str, Any]] = []

    # 1. W05 MLP 23f (fallback baseline — loaded via exact FLServer verifier)
    w05_pt = ckpt_base / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt"
    mlp_model, mlp_meta = verify_w04_mlp_checkpoint(w05_pt, require_frozen=True, verify_sha256=True, map_location="cpu")
    mlp_scaler = ScalerStats.from_dict(mlp_meta["scaler_stats"])
    x23_tr_mlp = apply_scaler(build_causal_23_and_22_features(x18_tr, ts_tr, sf_tr)[0], mlp_scaler)
    x23_va_mlp = apply_scaler(build_causal_23_and_22_features(x18_va, ts_va, sf_va)[0], mlp_scaler)
    x23_te_mlp = apply_scaler(build_causal_23_and_22_features(x18_te, ts_te, sf_te)[0], mlp_scaler)
    mlp_x_tr_t = torch.from_numpy(x23_tr_mlp)
    mlp_x_va_t = torch.from_numpy(x23_va_mlp)
    mlp_x_te_t = torch.from_numpy(x23_te_mlp)

    mlp_before, mlp_before_logits = evaluate_model_snapshot(mlp_model, mlp_x_te_t, y_te, temperature=1.0)
    _, mlp_probe_ref_logits = evaluate_model_snapshot(
        mlp_model, mlp_x_va_t[: min(probe_slice_size, len(y_va))], y_va[: min(probe_slice_size, len(y_va))], temperature=1.0
    )
    mlp_honest = build_honest_client_updates(
        mlp_model,
        mlp_x_tr_t,
        y_tr,
        num_clients=3,
        samples_per_client=samples_per_client,
        lr=1e-4,
        seed=seed,
    )
    models_meta.append(
        {
            "label": "mlp_23f",
            "checkpoint_file": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
            "model_id": mlp_meta["model_id"],
            "model_version": mlp_meta["model_version"],
            "model_signature": mlp_meta["model_signature"],
            "state_dict_sha256": mlp_meta["state_dict_sha256"],
            "calibration_temperature": 1.0,
        }
    )

    for sc_id, sc_group, mode in DEFAULT_SCENARIOS:
        res, evs = run_fl_integrity_scenario(
            model_label="mlp_23f",
            base_model=mlp_model,
            honest_updates=mlp_honest,
            x_eval=mlp_x_te_t,
            y_eval=y_te,
            before_snapshot=mlp_before,
            before_logits=mlp_before_logits,
            scenario_id=sc_id,
            scenario_group=sc_group,
            defense_mode=mode,
            probe_x=mlp_x_va_t,
            probe_y=y_va,
            probe_ref_logits=mlp_probe_ref_logits,
            probe_slice_size=probe_slice_size,
            temperature=1.0,
        )
        all_results.append(res.to_dict())
        all_events.extend(e.to_dict() for e in evs)
        print(
            f"[mlp_23f   | {sc_id:38s} | {mode:18s}] "
            f"acc={res.accepted_clients}/{res.total_submissions} "
            f"F1={res.before.macro_f1:.4f}->{res.after.macro_f1:.4f} (dF1={res.delta_macro_f1:+.4f}) "
            f"rejects={list(res.reject_codes)}",
            flush=True,
        )

    # 2. W06 1D-CNN 23f (primary Demo model)
    w06_pt = ckpt_base / "checkpoints" / "w06_a2" / "cnn1d_b2_baseline_a_23_best.pt"
    cnn_model, cnn_meta = verify_w06_checkpoint(w06_pt, require_frozen=True, verify_sha256=True)
    cnn_scaler = SequenceScalerStats.from_dict(cnn_meta["scaler_stats"])
    seq_len = int(cnn_meta["sequence_length"])
    cnn_temp = float(cnn_meta.get("calibration_temperature", 1.0))

    x23_tr_raw, _, seg_tr = build_causal_23_and_22_with_segments(x18_tr, ts_tr, sf_tr, sl_tr)
    x_seq_tr_cnn = materialize_causal_sequences(apply_sequence_scaler(x23_tr_raw, cnn_scaler), seg_tr, sequence_length=seq_len)
    x23_va_raw, _, seg_va = build_causal_23_and_22_with_segments(x18_va, ts_va, sf_va, sl_va)
    x_seq_va_cnn = materialize_causal_sequences(apply_sequence_scaler(x23_va_raw, cnn_scaler), seg_va, sequence_length=seq_len)
    x23_te_raw, _, seg_te = build_causal_23_and_22_with_segments(x18_te, ts_te, sf_te, sl_te)
    x_seq_te_cnn = materialize_causal_sequences(apply_sequence_scaler(x23_te_raw, cnn_scaler), seg_te, sequence_length=seq_len)
    cnn_x_tr_t = torch.from_numpy(x_seq_tr_cnn)
    cnn_x_va_t = torch.from_numpy(x_seq_va_cnn)
    cnn_x_te_t = torch.from_numpy(x_seq_te_cnn)

    cnn_before, cnn_before_logits = evaluate_model_snapshot(cnn_model, cnn_x_te_t, y_te, temperature=cnn_temp)
    _, cnn_probe_ref_logits = evaluate_model_snapshot(
        cnn_model, cnn_x_va_t[: min(probe_slice_size, len(y_va))], y_va[: min(probe_slice_size, len(y_va))], temperature=cnn_temp
    )
    cnn_honest = build_honest_client_updates(
        cnn_model,
        cnn_x_tr_t,
        y_tr,
        num_clients=3,
        samples_per_client=samples_per_client,
        lr=1e-4,
        seed=seed,
    )
    models_meta.append(
        {
            "label": "cnn1d_23f",
            "checkpoint_file": "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
            "model_id": cnn_meta["model_id"],
            "model_version": cnn_meta["model_version"],
            "model_signature": cnn_meta["model_signature"],
            "state_dict_sha256": cnn_meta["state_dict_sha256"],
            "calibration_temperature": cnn_temp,
        }
    )

    for sc_id, sc_group, mode in DEFAULT_SCENARIOS:
        res, evs = run_fl_integrity_scenario(
            model_label="cnn1d_23f",
            base_model=cnn_model,
            honest_updates=cnn_honest,
            x_eval=cnn_x_te_t,
            y_eval=y_te,
            before_snapshot=cnn_before,
            before_logits=cnn_before_logits,
            scenario_id=sc_id,
            scenario_group=sc_group,
            defense_mode=mode,
            probe_x=cnn_x_va_t,
            probe_y=y_va,
            probe_ref_logits=cnn_probe_ref_logits,
            probe_slice_size=probe_slice_size,
            temperature=cnn_temp,
        )
        all_results.append(res.to_dict())
        all_events.extend(e.to_dict() for e in evs)
        print(
            f"[cnn1d_23f | {sc_id:38s} | {mode:18s}] "
            f"acc={res.accepted_clients}/{res.total_submissions} "
            f"F1={res.before.macro_f1:.4f}->{res.after.macro_f1:.4f} (dF1={res.delta_macro_f1:+.4f}) "
            f"rejects={list(res.reject_codes)}",
            flush=True,
        )

    res_dir = out_root / "results" / "w09_a2"
    res_dir.mkdir(parents=True, exist_ok=True)

    csv_path = res_dir / "w09_a2_fl_integrity_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "model_label",
                "model_id",
                "model_version",
                "scenario_id",
                "scenario_group",
                "defense_mode",
                "ledger_backend",
                "round_status",
                "total_submissions",
                "accepted_clients",
                "rejected_submissions",
                "quarantined_submissions",
                "total_samples_aggregated",
                "global_hash_changed",
                "before_accuracy",
                "after_accuracy",
                "delta_accuracy",
                "before_macro_f1",
                "after_macro_f1",
                "delta_macro_f1",
                "before_benign_fpr",
                "after_benign_fpr",
                "delta_benign_fpr",
                "delta_fnr_dos",
                "delta_fnr_fuzzy",
                "delta_fnr_gear",
                "delta_fnr_rpm",
                "reject_codes",
            ]
        )
        for r in all_results:
            bf = r["before"]
            af = r["after"]
            dfnr = r["delta_per_class_fnr"]
            writer.writerow(
                [
                    r["model_label"],
                    r["model_id"],
                    r["model_version"],
                    r["scenario_id"],
                    r["scenario_group"],
                    r["defense_mode"],
                    r["ledger_backend"],
                    r["round_status"],
                    r["total_submissions"],
                    r["accepted_clients"],
                    r["rejected_submissions"],
                    r["quarantined_submissions"],
                    r["total_samples_aggregated"],
                    r["global_hash_changed"],
                    f"{bf['accuracy']:.6f}",
                    f"{af['accuracy']:.6f}",
                    f"{r['delta_accuracy']:.6f}",
                    f"{bf['macro_f1']:.6f}",
                    f"{af['macro_f1']:.6f}",
                    f"{r['delta_macro_f1']:.6f}",
                    f"{bf['benign_fpr']:.6f}",
                    f"{af['benign_fpr']:.6f}",
                    f"{r['delta_benign_fpr']:.6f}",
                    f"{dfnr['dos']:.6f}",
                    f"{dfnr['fuzzy']:.6f}",
                    f"{dfnr['gear']:.6f}",
                    f"{dfnr['rpm']:.6f}",
                    "|".join(r["reject_codes"]),
                ]
            )

    jsonl_path = res_dir / "w09_a2_verify_audit_log.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for ev in all_events:
            fh.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")

    summary: dict[str, Any] = {
        "task": "SGOD-P3-W09-A2",
        "requirement": "REQ-09",
        "version": MODULE_VERSION,
        "owner": "A2 (Truong Trong Tan)",
        "reviewer_proposed": "A3 (Nguyen Thi Truc Ngan)",
        "dataset_scope": (
            f"HCRL Car-Hacking 100k C1 purged temporal split "
            f"(train={len(y_tr):,} samples -> 3 disjoint clients x {samples_per_client} samples/client; "
            f"test={len(y_te):,} samples locked evaluation)"
        ),
        "client_update_origin": "real_hcrl_local_fit_disjoint_slices",
        "ledger_backend": all_results[0]["ledger_backend"] if all_results else "unknown",
        "security_boundary_disclaimer": (
            "Cryptographic hash/ledger verification (Layer 1) detects transit tampering, corrupted payloads, "
            "metadata drift, and replay attacks, but does NOT guarantee benign weights; valid-hash model "
            "poisoning requires separate Layer 2/Layer 3 behavioral screening."
        ),
        "seed": seed,
        "layer3_probe_split": probe_split_label,
        "probe_slice_size": min(probe_slice_size, len(y_va)),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "models_audited": models_meta,
        "kpi_summary": _compute_kpi_summary(all_results),
        "runs": all_results,
    }
    (res_dir / "w09_a2_fl_integrity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGOD-P3-W09-A2 intact vs tampered FL integrity audit runner.")
    parser.add_argument("export_dir", type=Path, help="Path to C1 exported HCRL split dir (containing train/ and test/).")
    parser.add_argument("--out-root", type=Path, default=_PKG_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--samples-per-client", type=int, default=512)
    parser.add_argument("--probe-slice-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_w09_a2_audit(
        args.export_dir,
        args.out_root,
        checkpoint_root=args.checkpoint_root,
        samples_per_client=args.samples_per_client,
        probe_slice_size=args.probe_slice_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
