"""Automated tests for SGOD-P2-W07-A3 Phase 2 final metrics & FL convergence parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.w07_a3.fl_convergence import (
    aggregate_fl_convergence,
    parse_fl_log_file,
    plot_fl_convergence,
    run_w07_a3_pipeline,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")


def test_fl_log_parser_valid_three_rounds_iid_and_non_iid_and_chart(tmp_path: Path) -> None:
    log_path = tmp_path / "synthetic_fl_rounds.jsonl"
    rows: list[dict[str, object]] = []
    for cond, base in (("IID", 0.91), ("Non-IID", 0.85)):
        for rnd in (1, 2, 3):
            rows.append(
                {
                    "round_id": rnd,
                    "client_id": "global",
                    "metric_name": "macro_f1",
                    "metric_value": base + 0.02 * rnd,
                    "timestamp": f"2026-12-25T10:0{rnd}:00Z",
                    "model_version": "1.0.0",
                    "condition": cond,
                    "observation_type": "synthetic",
                }
            )
    _write_jsonl(log_path, rows)

    parsed = parse_fl_log_file(log_path)
    assert len(parsed) == 6

    conv = aggregate_fl_convergence(parsed, expected_rounds=(1, 2, 3), ddof=1)
    assert conv["status"] == "COMPLETE_3_ROUNDS"
    assert conv["missing_rounds_by_condition"] == {"IID": [], "Non-IID": []}
    assert conv["model_versions"] == ["1.0.0"]

    chart_path = plot_fl_convergence(conv, fig_dir=tmp_path / "figs", metric_name="macro_f1", require_png=True)
    assert chart_path is not None and chart_path.is_file()


def test_fl_log_parser_flags_partial_rounds_and_never_claims_three_rounds(tmp_path: Path) -> None:
    csv_path = tmp_path / "partial_fl.csv"
    csv_path.write_text(
        "round_id,client_id,metric_name,metric_value,timestamp,model_version,condition\n"
        "1,client_00,macro_f1,0.88,2026-12-25T09:00:00Z,1.0.0,IID\n"
        "2,client_00,macro_f1,0.92,2026-12-25T09:05:00Z,1.0.0,IID\n",
        encoding="utf-8",
        newline="\n",
    )
    parsed = parse_fl_log_file(csv_path)
    conv = aggregate_fl_convergence(parsed, expected_rounds=(1, 2, 3))
    assert conv["status"] == "PARTIAL_ROUNDS"
    assert conv["missing_rounds_by_condition"]["IID"] == [3]
    assert conv["missing_rounds_by_condition"]["Non-IID"] == [1, 2, 3]


def test_fl_log_parser_rejects_invalid_fields(tmp_path: Path) -> None:
    bad_round = tmp_path / "bad_round.jsonl"
    _write_jsonl(
        bad_round,
        [
            {
                "round_id": True,
                "client_id": "global",
                "metric_name": "macro_f1",
                "metric_value": 0.9,
                "timestamp": "2026-12-25T09:00:00Z",
                "model_version": "1.0.0",
                "condition": "IID",
            }
        ],
    )
    with pytest.raises(TypeError, match="INVALID_ROUND_ID"):
        parse_fl_log_file(bad_round)

    bad_cond = tmp_path / "bad_cond.jsonl"
    _write_jsonl(
        bad_cond,
        [
            {
                "round_id": 1,
                "client_id": "global",
                "metric_name": "macro_f1",
                "metric_value": 0.9,
                "timestamp": "2026-12-25T09:00:00Z",
                "model_version": "1.0.0",
                "condition": "RANDOM_UNKNOWN",
            }
        ],
    )
    with pytest.raises(ValueError, match="INVALID_CONDITION"):
        parse_fl_log_file(bad_cond)


def test_w07_a3_real_repo_baseline_without_fl_logs_reports_pending(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    summary = run_w07_a3_pipeline(
        repo_root / "results" / "w05_a3",
        None,
        None,
        tmp_path / "out_w07",
    )
    assert summary["w05_cfg0_status"] == "OBSERVED_FROM_W05_A3"
    assert summary["w06_comparison_status"] == "PENDING_W06_A3"
    assert summary["fl_convergence_status"] == "PENDING_B3_C2_FL_LOGS"
    assert summary["fl_records_parsed"] == 0
    assert (tmp_path / "out_w07" / "phase2_per_class_attack_metrics.csv").is_file()
    assert (tmp_path / "out_w07" / "phase2_overall_metrics.csv").is_file()


def test_fl_log_parser_supports_wide_round_metrics_csv(tmp_path: Path) -> None:
    wide_csv = tmp_path / "round_metrics.csv"
    wide_csv.write_text(
        "round_id,client_id,timestamp,model_version,condition,macro_f1,accuracy,benign_fpr,fnr_dos\n"
        "1,global,2026-12-25T10:01:00Z,1.0.0,IID,0.910,0.970,0.015,0.020\n"
        "2,global,2026-12-25T10:02:00Z,1.0.0,IID,0.935,0.982,0.012,0.010\n"
        "3,global,2026-12-25T10:03:00Z,1.0.0,IID,0.948,0.987,0.010,0.005\n"
        "1,global,2026-12-25T11:01:00Z,1.0.0,Non-IID,0.870,0.955,0.025,0.045\n"
        "2,global,2026-12-25T11:02:00Z,1.0.0,Non-IID,0.902,0.971,0.018,0.022\n"
        "3,global,2026-12-25T11:03:00Z,1.0.0,Non-IID,0.921,0.979,0.014,0.012\n",
        encoding="utf-8",
        newline="\n",
    )
    parsed = parse_fl_log_file(wide_csv)
    assert len(parsed) == 24
    conv = aggregate_fl_convergence(parsed, expected_rounds=(1, 2, 3), ddof=1)
    assert conv["status"] == "COMPLETE_3_ROUNDS"
    assert conv["conditions_present"] == ["IID", "Non-IID"]
    assert conv["missing_rounds_by_condition"] == {"IID": [], "Non-IID": []}
