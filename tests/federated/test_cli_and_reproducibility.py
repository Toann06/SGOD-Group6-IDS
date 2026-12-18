"""Tests for mock reproducibility and CLI execution (SGOD-P2-W04-B2)."""

from __future__ import annotations

import json
import subprocess
import sys

from src.federated.cli import EXIT_FAIL, EXIT_INPUT_ERROR, EXIT_NOT_VERIFIABLE, EXIT_OK, main
from src.federated.mock_fixtures import build_clean_mock_scenario


def test_mock_fixture_reproducibility():
    b1, e1, _ = build_clean_mock_scenario(seed=42)
    b2, e2, _ = build_clean_mock_scenario(seed=42)
    assert b1.clients == b2.clients
    assert e1.train_ids == e2.train_ids
    assert e1.val_ids == e2.val_ids
    assert e1.test_ids == e2.test_ids
    assert e1.purged_ids == e2.purged_ids
    assert e1.excluded_ids == e2.excluded_ids


def test_cli_mock_mode_success(tmp_path):
    code = main(["--mode", "mock", "--seed", "42", "--output-dir", str(tmp_path)])
    assert code == EXIT_OK
    assert (tmp_path / "partition_audit.json").exists()
    assert (tmp_path / "leakage_audit.json").exists()
    assert (tmp_path / "client_distribution.json").exists()
    assert (tmp_path / "client_distribution.csv").exists()
    assert (tmp_path / "class_distribution.svg").exists()
    assert (tmp_path / "sample_count_per_client.svg").exists()

    pa = json.loads((tmp_path / "partition_audit.json").read_text(encoding="utf-8"))
    assert pa["overall_status"] == "PASS"
    assert pa["data_source_type"] == "MOCK"


def test_cli_real_mode_missing_membership_returns_not_verifiable(tmp_path):
    part_file = tmp_path / "real_partitions.json"
    part_file.write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "schema_version": "v1",
                "clients": [
                    {
                        "client_id": "c1",
                        "samples": [
                            {"source_file": "DoS_dataset.csv", "source_line": 1, "label": 0}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    code = main(["--mode", "real", "--partition-file", str(part_file), "--output-dir", str(out_dir)])
    assert code == EXIT_NOT_VERIFIABLE


def test_cli_real_mode_missing_partition_file_returns_input_error(tmp_path):
    code = main(["--mode", "real", "--output-dir", str(tmp_path)])
    assert code == EXIT_INPUT_ERROR


def test_cli_help_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "src.federated.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Exit codes:" in proc.stdout


def test_cli_real_mode_test_leakage_returns_exit_fail(tmp_path):
    part_file = tmp_path / "real_partitions.json"
    mem_file = tmp_path / "membership.json"
    part_file.write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "schema_version": "v1",
                "clients": [
                    {
                        "client_id": "c1",
                        "samples": [
                            {"source_file": "DoS_dataset.csv", "source_line": 1, "label": 0},
                            {"source_file": "DoS_dataset.csv", "source_line": 2, "label": 0},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    mem_file.write_text(
        json.dumps(
            {
                "dataset_version": "v1",
                "schema_version": "v1",
                "train_ids": [["DoS_dataset.csv", 1]],
                "test_ids": [["DoS_dataset.csv", 2]],
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "--mode",
            "real",
            "--partition-file",
            str(part_file),
            "--membership-file",
            str(mem_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == EXIT_FAIL
