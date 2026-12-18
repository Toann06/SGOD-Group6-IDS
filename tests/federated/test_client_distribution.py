"""Tests for FL client distribution analysis and artifact export (SGOD-P2-W04-B2)."""

from __future__ import annotations

import csv
import json

from src.federated.client_distribution import (
    analyze_client_distribution,
    export_distribution_artifacts,
)
from src.federated.contracts import PartitionBundle, PartitionContract
from src.federated.mock_fixtures import build_clean_mock_scenario


def test_distribution_stats_and_exports(tmp_path):
    bundle, _, contract = build_clean_mock_scenario(seed=42, num_clients=4)
    dist = analyze_client_distribution(bundle, contract)

    assert dist["data_source_type"] == "MOCK"
    assert dist["aggregate"]["total_clients"] == 4
    assert dist["aggregate"]["total_samples"] == 120
    assert (
        dist["aggregate"]["total_normal"] + dist["aggregate"]["total_attack"]
        == dist["aggregate"]["total_samples"]
    )

    paths = export_distribution_artifacts(dist, tmp_path)
    loaded_json = json.loads((tmp_path / "client_distribution.json").read_text(encoding="utf-8"))
    assert loaded_json["aggregate"]["total_samples"] == 120

    with (tmp_path / "client_distribution.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert sum(int(r["total_samples"]) for r in rows) == 120

    class_svg = (tmp_path / "class_distribution.svg").read_text(encoding="utf-8")
    count_svg = (tmp_path / "sample_count_per_client.svg").read_text(encoding="utf-8")
    assert "[MOCK]" in class_svg
    assert "[MOCK]" in count_svg
    assert "<svg" in class_svg and "<svg" in count_svg
    assert "json" in paths and "csv" in paths


def test_single_class_client_and_class_imbalance():
    bundle = PartitionBundle(
        dataset_version="v1",
        schema_version="v1",
        data_source_type="MOCK",
        clients=[
            {
                "client_id": "single-class-client",
                "samples": [
                    {"source_file": "normal_run_data.txt", "source_line": 1, "label": 0, "attack_type": "normal"},
                    {"source_file": "normal_run_data.txt", "source_line": 2, "label": 0, "attack_type": "normal"},
                ],
            },
            {
                "client_id": "imbalanced-client",
                "samples": [
                    {"source_file": "DoS_dataset.csv", "source_line": i, "label": 0 if i < 10 else 1, "attack_type": "normal" if i < 10 else "dos"}
                    for i in range(1, 11)
                ],
            },
        ],
    )
    dist = analyze_client_distribution(bundle, PartitionContract(data_source_type="MOCK"))
    c0, c1 = dist["clients"][0], dist["clients"][1]
    assert c0["missing_classes"] == [1]
    assert c0["class_imbalance_ratio"] == "SINGLE_CLASS_ONLY"
    assert c1["class_imbalance_ratio"] == 9.0


def test_empty_client_and_unknown_missing_label_accounting():
    bundle = PartitionBundle(
        dataset_version="v1",
        schema_version="v1",
        data_source_type="MOCK",
        clients=[
            {"client_id": "empty-c", "samples": []},
            {
                "client_id": "mixed-c",
                "samples": [
                    {"source_file": "DoS_dataset.csv", "source_line": 1, "label": 0, "attack_type": "normal"},
                    {"source_file": "DoS_dataset.csv", "source_line": 2, "label": 1, "attack_type": "dos"},
                    {"source_file": "DoS_dataset.csv", "source_line": 3, "label": 99, "attack_type": "dos"},
                    {"source_file": "DoS_dataset.csv", "source_line": 4, "label": None, "attack_type": "normal"},
                ],
            },
        ],
    )
    dist = analyze_client_distribution(bundle, PartitionContract(data_source_type="MOCK"))
    empty_c, mixed_c = dist["clients"][0], dist["clients"][1]
    assert empty_c["total_samples"] == 0
    assert empty_c["class_imbalance_ratio"] == "NO_VALID_LABELS"
    assert mixed_c["unknown_label_count"] == 1
    assert mixed_c["missing_label_count"] == 1
    assert (
        mixed_c["normal_count"]
        + mixed_c["attack_count"]
        + mixed_c["unknown_label_count"]
        + mixed_c["missing_label_count"]
        == mixed_c["total_samples"]
    )
    assert dist["aggregate"]["total_unknown_labels"] == 1
    assert dist["aggregate"]["total_missing_labels"] == 1
