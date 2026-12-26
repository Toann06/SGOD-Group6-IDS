"""Unit and integration tests for W06-B2 class distribution and experiment runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from src.federated.w06_class_distribution import (
    audit_b1_client_stats,
    export_w06_distribution_artifacts,
)
from src.federated.w06_experiment_runner import (
    build_experiment_matrix,
    run_bounded_fl_smoke_on_scenario,
)


def test_audit_b1_client_stats_8_scenarios(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    csv_p = repo / "results" / "client_stats" / "v1" / "client_summary.csv"
    exp_p = repo / "results" / "client_stats" / "v1" / "expected_num_samples.json"
    w05_p = repo / "reports" / "b2" / "week05" / "phase4_scenarios_summary.json"

    audit = audit_b1_client_stats(
        csv_p,
        expected_num_samples_json=exp_p,
        w05_full_summary_json=w05_p,
    )
    assert audit["total_scenarios"] == 8
    assert audit["core3_full_verified_count"] == 3
    assert audit["stats_only_count"] == 5

    by_sc = {s["scenario"]: s for s in audit["scenarios"]}
    assert by_sc["iid_K5_seed42"]["mean_tv_to_global"] < 0.001
    assert by_sc["label_K5_a0.5_nsiid_seed42"]["missing_class_clients"] == ["label-04"]
    assert all(s["total_train_rows"] == 9_777_415 for s in audit["scenarios"])
    assert all(s["nk_mismatches_vs_expected"] == 0 for s in audit["scenarios"])

    files = export_w06_distribution_artifacts(audit, tmp_path / "w06_out")
    for fp in files.values():
        assert Path(fp).is_file()
    assert "<svg" in Path(files["svg"]).read_text(encoding="utf-8")


def test_build_experiment_matrix_preserves_pending_decisions() -> None:
    repo = Path(__file__).resolve().parents[2]
    cfg_p = repo / "configs" / "w04_a3" / "experiment_config.json"
    mat = build_experiment_matrix(experiment_config_path=cfg_p)
    assert mat["total_planned_runs"] == 18  # 3 scenarios x 2 profiles x 3 seeds
    assert "DEC-007" in mat["pending_decisions"]
    assert mat["experiment_config_version"] == "v1.0-locked"
    assert all(r["status"] == "CONFIGURED_PENDING_OFFICIAL_LOCK" for r in mat["runs"])


def test_w06_missing_input_and_python310_smoke_blocker(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit_b1_client_stats(tmp_path / "missing_client_summary.csv")

    if sys.version_info < (3, 11):
        smoke = run_bounded_fl_smoke_on_scenario(
            scenario="iid_K5_seed42",
            b2_full_scenario_dir=tmp_path,
            b1_materialized_scenario_dir=tmp_path,
            checkpoint_pt=tmp_path / "missing.pt",
        )
        assert smoke["is_smoke_only"] is True
        assert smoke["official_experiment"] is False
        assert smoke["status"] == "BLOCKED_UPSTREAM_PYTHON_VERSION"
    else:
        with pytest.raises(FileNotFoundError):
            run_bounded_fl_smoke_on_scenario(
                scenario="iid_K5_seed42",
                b2_full_scenario_dir=tmp_path,
                b1_materialized_scenario_dir=tmp_path,
                checkpoint_pt=tmp_path / "missing.pt",
            )
