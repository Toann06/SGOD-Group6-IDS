"""Unit and integration tests for SGOD-P2-W07-A3 Phase 2 Final Metrics (v1.2)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.w07_a3.phase2_metrics_summary import (
    DEFAULT_REQUIRED_CENTRALIZED_METRICS,
    MODEL_ORDER,
    MissingArtifactError,
    NonFiniteMetricError,
    SchemaValidationError,
    aggregate_phase2_metrics,
    build_centralized_table,
    build_demo_readiness_table,
    render_markdown_report,
    write_sha256sums,
)


def _create_synthetic_upstream(root: Path, cnn23_f1: float = 0.98) -> Path:
    """Create minimal schema-valid upstream artifacts for deterministic isolated testing."""
    w06_a3 = root / "results/w06_a3/model_comparison_summary.csv"
    w06_a3.parent.mkdir(parents=True, exist_ok=True)
    with w06_a3.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "model_id",
                "display_name",
                "profile",
                "metric",
                "seed_42",
                "seed_43",
                "seed_44",
                "mean",
                "std_ddof1",
                "ddof",
                "observation_type",
                "status",
            ]
        )
        for model_id, profile, label in MODEL_ORDER:
            base = 0.98 if model_id == "cnn1d" else 0.95
            for metric in DEFAULT_REQUIRED_CENTRALIZED_METRICS:
                if model_id == "cnn1d" and profile == "b2_baseline_a_23" and metric == "f1_macro":
                    val = cnn23_f1
                else:
                    val = 0.005 if ("fpr" in metric or "fnr" in metric) else base
                writer.writerow(
                    [
                        model_id,
                        label,
                        profile,
                        metric,
                        val,
                        val,
                        val,
                        val,
                        0.0,
                        1,
                        "observed",
                        "COMPLETE (3/3 seeds)",
                    ]
                )

    w07_dir = root / "results/w07_a2"
    w07_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "release_status": "DEMO_RELEASE_CANDIDATE_PENDING_MENTOR",
        "canonical_split_verification": {
            "train_samples": 70923,
            "val_samples": 12011,
            "test_samples": 15002,
        },
        "models": {
            key: {
                "role": "PRIMARY_DEMO_CANDIDATE" if key == "cnn1d_23f" else "FALLBACK_BASELINE",
                "model_id": "cnn1d_seq" if "cnn" in key else "mlp_baseline",
                "model_version": "2.0.0" if "cnn" in key else "1.0.0",
                "input_mode": "sequence_3d" if "cnn" in key else "frame_2d",
                "param_count": 25797 if "cnn" in key else 12037,
                "latency_batch256": {"mean_batch_ms": 2.2, "ms_per_frame": 0.0086},
                "c3_c2_fl_check": {"status": "PASS", "wire_kib": 101.89},
            }
            for key in ("cnn1d_23f", "cnn1d_22f", "mlp_23f")
        },
        "validation_calibration_sweeps": {
            "cnn1d_23f": {
                "grid_min": 0.15,
                "grid_max": 2.0,
                "val_nll_optimal_temperature": 0.35,
                "val_nll_optimal_hits_boundary": False,
            },
        },
    }
    (w07_dir / "w07_a2_demo_release_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    with (w07_dir / "w07_a2_calibration_sweep.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "model_label",
                "policy_name",
                "temperature",
                "val_ece_10",
                "test_accuracy",
                "test_macro_f1",
                "test_benign_fpr",
                "test_ece_10",
                "test_high_conf_errors",
            ]
        )
        for model_label in ("cnn1d_23f", "cnn1d_22f"):
            writer.writerow([model_label, "uncalibrated_t1_00", 1.0, 0.145, 0.994, 0.979, 0.004, 0.150, 31])
            writer.writerow([model_label, "w06_boundary_t0_40", 0.4, 0.002, 0.994, 0.979, 0.004, 0.002, 55])
            writer.writerow([model_label, "val_nll_optimal", 0.35, 0.001, 0.994, 0.979, 0.004, 0.004, 56])

    with (w07_dir / "w07_a2_input_perturbation_stress.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "model_label",
                "scenario",
                "perturbed_frames",
                "accuracy",
                "macro_f1",
                "benign_fpr",
                "dos_fnr",
                "fuzzy_fnr",
                "ece_10",
                "high_conf_errors",
                "prediction_flip_rate",
            ]
        )
        for model_label in ("cnn1d_23f", "cnn1d_22f"):
            for scen, f1 in (
                ("clean_baseline", 0.979),
                ("payload_jitter_pm1_5pct", 0.979),
                ("payload_jitter_pm5_5pct", 0.979),
                ("can_id_spoof_11bit_5pct", 0.893),
            ):
                writer.writerow([model_label, scen, 750, 0.99, f1, 0.004, 0.01, 0.0, 0.002, 55, 0.01])

    fl_dir = root / "results/w06_prelim_scaled"
    fl_dir.mkdir(parents=True, exist_ok=True)
    with (fl_dir / "fl_comparison_scaled.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "scenario",
                "rounds_done_mean",
                "failed_rounds_mean",
                "best_round_mean",
                "macro_f1_round0_mean",
                "macro_f1_best_mean",
                "macro_f1_best_std",
                "delta_best_vs_round0_mean",
                "accuracy_best_mean",
                "attack_recall_best_mean",
                "fpr_best_mean",
                "f1_normal_best_mean",
                "f1_dos_best_mean",
                "f1_fuzzy_best_mean",
                "f1_gear_best_mean",
                "f1_rpm_best_mean",
                "rejected_client_updates_mean",
                "mean_round_seconds_mean",
                "n_seeds",
            ]
        )
        for scen in ("iid_K5_seed42", "label_K5_a0.5_nsiid_seed42"):
            writer.writerow(
                [scen, 25.0, 0.0, 20.0, 0.9538, 0.985, 0.001, 0.031, 0.995, 0.996, 0.005, 0.997, 0.98, 0.98, 0.98, 0.99, 0.0, 2.5, 3]
            )
    return root


def test_end_to_end_aggregation_figures_and_lf_only(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    out = tmp_path / "out"
    summary = aggregate_phase2_metrics(repo_root=repo, out_root=out)

    assert summary["task_id"] == "SGOD-P2-W07-A3"
    assert summary["version"] == "1.2"
    assert len(summary["centralized_comparison"]) == 6
    assert len(summary["fl_scaled_prelim"]) == 2
    assert all(not r["is_official_full_scale"] for r in summary["fl_scaled_prelim"])
    assert len(summary["figures"]) == 4

    for fig_rel in summary["figures"]:
        fig_file = out / fig_rel
        assert fig_file.is_file()
        assert fig_file.stat().st_size > 5000

    for csv_name in (
        "w07_a3_centralized_metrics_summary.csv",
        "w07_a3_demo_calibration_summary.csv",
        "w07_a3_demo_stress_summary.csv",
        "w07_a3_fl_scaled_convergence_summary.csv",
    ):
        raw = (out / "results/w07_a3" / csv_name).read_bytes()
        assert b"\r\n" not in raw, f"Unexpected CRLF in {csv_name}"

    report_path = out / "reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md"
    report_text = report_path.read_text(encoding="utf-8")
    assert "PENDING_W06_B2_FULL_SCALE" in report_text
    assert "9 lượt full-scale" in report_text
    assert "không chạm biên" in report_text

    sha_map = write_sha256sums(
        out_root=out,
        tracked_rel_paths=[
            "results/w07_a3/w07_a3_phase2_final_summary.json",
            "reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md",
            *summary["figures"],
        ],
        sha_path=out / "results/w07_a3/SHA256SUMS.txt",
    )
    assert len(sha_map) == 6


def test_report_values_are_dynamic_not_hardcoded(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo", cnn23_f1=0.90)
    out = tmp_path / "out"
    aggregate_phase2_metrics(repo_root=repo, out_root=out)
    report_text = (out / "reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md").read_text(
        encoding="utf-8"
    )
    assert "90.00%" in report_text
    assert "-5.00" in report_text
    assert "+-" not in report_text
    assert "97.84%" not in report_text


def test_cli_runs_directly_without_pythonpath(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    out = tmp_path / "out"
    script_path = Path(__file__).resolve().parents[2] / "scripts/w07_a3/run_w07_a3_phase2_metrics.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script_path), "--repo-root", str(repo), "--out-root", str(out)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "results/w07_a3/SHA256SUMS.txt").is_file()


def test_missing_artifact_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(MissingArtifactError):
        aggregate_phase2_metrics(repo_root=tmp_path, out_root=tmp_path / "out")


def test_non_finite_metric_fails_closed(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    csv_path = repo / "results/w06_a3/model_comparison_summary.csv"
    text = csv_path.read_text(encoding="utf-8").replace("0.98", "nan", 1)
    csv_path.write_text(text, encoding="utf-8")
    with pytest.raises(NonFiniteMetricError):
        build_centralized_table(csv_path)


@pytest.mark.parametrize("status", ["PENDING", "COMPLETE (2/3 seeds)", "COMPLETE"])
def test_incomplete_status_fails_closed(tmp_path: Path, status: str) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    csv_path = repo / "results/w06_a3/model_comparison_summary.csv"
    original = csv_path.read_text(encoding="utf-8")

    csv_path.write_text(original.replace("COMPLETE (3/3 seeds)", status, 1), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="INCOMPLETE_ROW_STATUS"):
        build_centralized_table(csv_path)


def test_empty_seed_fails_closed(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    csv_path = repo / "results/w06_a3/model_comparison_summary.csv"
    original = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(original.replace(",0.95,0.95,0.95,", ",,0.95,0.95,", 1), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_centralized_table(csv_path)


def test_nested_manifest_missing_key_fails_closed(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    manifest_path = repo / "results/w07_a2/w07_a2_demo_release_manifest.json"
    cal_path = repo / "results/w07_a2/w07_a2_calibration_sweep.csv"
    stress_path = repo / "results/w07_a2/w07_a2_input_perturbation_stress.csv"

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    del data["models"]["cnn1d_23f"]["param_count"]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_demo_readiness_table(manifest_path, cal_path, stress_path)

    repo2 = _create_synthetic_upstream(tmp_path / "repo2")
    manifest_path2 = repo2 / "results/w07_a2/w07_a2_demo_release_manifest.json"
    data2 = json.loads(manifest_path2.read_text(encoding="utf-8"))
    del data2["canonical_split_verification"]["test_samples"]
    manifest_path2.write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_demo_readiness_table(
            manifest_path2,
            repo2 / "results/w07_a2/w07_a2_calibration_sweep.csv",
            repo2 / "results/w07_a2/w07_a2_input_perturbation_stress.csv",
        )


@pytest.mark.parametrize(
    "key",
    ["grid_min", "grid_max", "val_nll_optimal_temperature", "val_nll_optimal_hits_boundary"],
)
def test_missing_calibration_evidence_fails_closed(tmp_path: Path, key: str) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    path = repo / "results/w07_a2/w07_a2_demo_release_manifest.json"
    data = json.loads(path.read_bytes())
    del data["validation_calibration_sweeps"]["cnn1d_23f"][key]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaValidationError, match=key):
        aggregate_phase2_metrics(repo, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"val_nll_optimal_hits_boundary": "false"},
        {"val_nll_optimal_hits_boundary": True},
        {"grid_max": 0.1},
        {"val_nll_optimal_temperature": 0.36},
    ],
)
def test_inconsistent_calibration_evidence_fails_closed(tmp_path: Path, changes: dict) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    path = repo / "results/w07_a2/w07_a2_demo_release_manifest.json"
    data = json.loads(path.read_bytes())
    data["validation_calibration_sweeps"]["cnn1d_23f"].update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        aggregate_phase2_metrics(repo, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_report_shows_boundary_optimum(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    path = repo / "results/w07_a2/w07_a2_demo_release_manifest.json"
    data = json.loads(path.read_bytes())
    data["validation_calibration_sweeps"]["cnn1d_23f"].update(
        grid_min=0.35, val_nll_optimal_hits_boundary=True
    )
    path.write_text(json.dumps(data), encoding="utf-8")
    summary = aggregate_phase2_metrics(repo, tmp_path / "out")
    original = render_markdown_report(summary)
    assert "chạm biên" in original and "không chạm biên" not in original


def test_report_updates_fl_counts_and_payload_rates_per_model(tmp_path: Path) -> None:
    repo = _create_synthetic_upstream(tmp_path / "repo")
    summary = aggregate_phase2_metrics(repo, tmp_path / "out")
    original = render_markdown_report(summary)
    assert "`0` vòng lỗi và `0` cập nhật bị từ chối" in original

    summary["fl_scaled_prelim"][0].update(failed_rounds_mean=1, rejected_updates_mean=2)
    for row in summary["demo_readiness"]["stress"]:
        if row["model_label"] == "cnn1d_22f":
            if row["scenario"] == "payload_jitter_pm1_5pct":
                row["prediction_flip_rate"] = 0.02
            elif row["scenario"] == "payload_jitter_pm5_5pct":
                row["prediction_flip_rate"] = 0.03

    report = render_markdown_report(summary)
    executive = report.split("## 2.")[0]
    assert "`3` vòng lỗi và `6` cập nhật bị từ chối" in executive
    assert "`0.50` vòng lỗi và `1.00` cập nhật bị từ chối" in executive
    assert "`23f` là `1.00%` và `1.00%`" in report
    assert "`22f` là `2.00%` và `3.00%`" in report


def test_missing_required_column_fails_closed(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("model_id,profile\ncnn1d,b2_baseline_a_23\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_centralized_table(bad_csv)
