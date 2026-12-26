"""Unit and integration tests for SGOD-P3-W08-A3 Security Deviation Metrics & Matrix."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from src.w08_a3.security_test_matrix import (
    EXPECTED_MODELS,
    EXPECTED_SCENARIOS,
    MissingArtifactError,
    NonFiniteMetricError,
    SchemaValidationError,
    build_security_test_matrix,
    run_w08_a3_pipeline,
)


def _create_synthetic_w08_upstream(root: Path, cnn_head_cos: float = 0.944685) -> Path:
    w08_dir = root / "results/w08_a2"
    w08_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "task": "SGOD-P3-W08-A2",
        "dataset_slice": "HCRL 100k Test (15,002 samples)",
        "seed": 42,
        "models_audited": [
            {
                "label": "mlp_23f",
                "checkpoint_file": "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt",
                "model_id": "mlp_baseline",
                "model_version": "1.0.0",
                "state_dict_sha256": "a" * 64,
            },
            {
                "label": "cnn1d_23f",
                "checkpoint_file": "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt",
                "model_id": "cnn1d_seq",
                "model_version": "2.0.0",
                "state_dict_sha256": "b" * 64,
            },
        ],
        "recommended_thresholds": {
            "layer1_hash": "Exact SHA-256 match",
            "layer2_max_relative_l2": 0.25,
            "layer2_min_cosine_similarity": 0.85,
            "layer2_max_layer_rel_l2": 0.5,
            "layer3_max_flip_rate": 0.02,
            "layer3_max_macro_f1_drop": 0.02,
            "layer3_max_js_divergence": 0.02,
        },
    }
    evaluations = []
    summary["evaluations"] = evaluations

    header = [
        "model_label",
        "model_version",
        "scenario",
        "attack_class",
        "hash_match",
        "changed_param_ratio",
        "relative_l2",
        "linf_distance",
        "cosine_similarity",
        "max_layer_rel_l2",
        "prediction_flip_rate",
        "mean_logit_l2",
        "mean_prob_l1",
        "mean_js_divergence",
        "cand_macro_f1",
        "delta_macro_f1",
        "delta_benign_fpr",
        "delta_dos_fnr",
        "delta_fuzzy_fnr",
        "layer1_hash_rejected",
        "layer2_weight_flagged",
        "layer3_output_flagged",
        "recommended_action",
    ]
    with (w08_dir / "w08_a2_impact_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for model_label in EXPECTED_MODELS:
            ver = "1.0.0" if model_label == "mlp_23f" else "2.0.0"
            for scen in EXPECTED_SCENARIOS:
                if scen == "clean_identity":
                    row = [model_label, ver, scen, "clean", "True", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.97, 0.0, 0.0, 0.0, 0.0, "False", "False", "False", "ACCEPT_UPDATE"]
                elif scen.startswith("single_bit_flip"):
                    row = [model_label, ver, scen, "transit_tampering", "False", 0.0001, 0.001, 0.01, 0.9999, 0.01, 0.0, 0.01, 0.001, 0.0, 0.97, 0.0, 0.0, 0.0, 0.0, "True", "False", "False", "REJECT_TRANSIT_TAMPERING"]
                elif scen == "gaussian_noise_sigma_0.01":
                    row = [model_label, ver, scen, "compromised_client_poisoning", "False", 1.0, 0.08, 0.04, 0.996, 0.25, 0.001, 0.2, 0.002, 0.0001, 0.97, 0.0, 0.0, 0.0, 0.0, "False", "False", "False", "ACCEPT_UPDATE"]
                elif scen == "classifier_head_poison":
                    cos_v = cnn_head_cos if model_label == "cnn1d_23f" else 0.891092
                    row = [model_label, ver, scen, "compromised_client_poisoning", "False", 0.0126, 0.3362, 0.85, cos_v, 3.0, 1.0, 22.9, 1.99, 0.68, 0.0004, -0.9789, 0.99, 1.0, 1.0, "False", "True", "True", "QUARANTINE_SUSPECTED_POISONING"]
                else:
                    row = [model_label, ver, scen, "compromised_client_poisoning", "False", 1.0, 1.5, 1.2, 0.2, 3.0, 0.8, 10.0, 1.5, 0.4, 0.1, -0.85, 0.5, 0.9, 0.8, "False", "True", "True", "QUARANTINE_SUSPECTED_POISONING"]
                writer.writerow(row)
                fields = dict(zip(header, row, strict=True))
                evaluations.append({
                    "model_label": model_label,
                    "model_version": ver,
                    "scenario": scen,
                    "attack_class": fields["attack_class"],
                    "weight_metrics": {
                        "hash_match": fields["hash_match"] == "True",
                        **{k: fields[k] for k in header[5:10]},
                    },
                    "output_metrics": {
                        **{k: fields[k] for k in header[10:17]},
                        "delta_per_class_fnr": {
                            "dos": fields["delta_dos_fnr"], "fuzzy": fields["delta_fuzzy_fnr"]
                        },
                    },
                    "decision": {
                        **{k: fields[k] == "True" for k in header[19:22]},
                        "recommended_action": fields["recommended_action"],
                    },
                })
    (w08_dir / "w08_a2_impact_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return root


def test_end_to_end_w08_a3_pipeline_and_lf_only(tmp_path: Path) -> None:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo")
    out = tmp_path / "out"
    summary = run_w08_a3_pipeline(repo_root=repo, out_root=out)

    assert summary["task_id"] == "SGOD-P3-W08-A3"
    assert summary["version"] == "1.1"
    assert summary["report_status"] == "W08_SECURITY_MATRIX_VERIFIED_PENDING_W09_BLOCKCHAIN_DECISION"
    assert len(summary["security_test_matrix"]) == 18
    assert len(summary["figures"]) == 2

    overall = next(k for k in summary["security_kpis"] if k["scope"] == "all_models")
    assert overall["cases_passed"] == 18
    assert overall["l1_hash_mismatch_detection_rate"] == 1.0
    assert overall["l1_poisoning_detection_rate"] == 0.0
    assert overall["l2_l3_severe_poisoning_detection_rate"] == 1.0
    assert overall["severe_poisoning_quarantine_rate"] == 1.0
    assert overall["benign_false_rejection_rate"] == 0.0
    assert overall["cosine_only_bypass_cases"] == 2

    for csv_name in ("w08_a3_security_metrics_summary.csv", "w08_a3_security_test_matrix.csv"):
        raw = (out / "results/w08_a3" / csv_name).read_bytes()
        assert b"\r\n" not in raw

    for fig_rel in summary["figures"]:
        fig_path = out / fig_rel
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 5000

    md_text = (out / "reports/a3/week08/A3_W08_Security_Metrics_and_Test_Matrix.md").read_text(encoding="utf-8")
    assert "KHÔNG ngăn được Model Poisoning" in md_text
    assert "0.944685" in md_text


def test_dynamic_report_updates_on_cosine_change(tmp_path: Path) -> None:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo", cnn_head_cos=0.500000)
    out = tmp_path / "out"
    summary = run_w08_a3_pipeline(repo_root=repo, out_root=out)
    overall = next(k for k in summary["security_kpis"] if k["scope"] == "all_models")
    assert overall["cosine_only_bypass_cases"] == 1
    md_text = (out / "reports/a3/week08/A3_W08_Security_Metrics_and_Test_Matrix.md").read_text(encoding="utf-8")
    assert "0.944685" not in md_text


def test_cli_runs_directly_without_pythonpath(tmp_path: Path) -> None:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo")
    out = tmp_path / "out"
    script_path = Path(__file__).resolve().parents[2] / "scripts/w08_a3/run_w08_a3_security_matrix.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(script_path), "--repo-root", str(repo), "--out-root", str(out)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "results/w08_a3/SHA256SUMS.txt").is_file()


def test_missing_artifact_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(MissingArtifactError):
        run_w08_a3_pipeline(repo_root=tmp_path, out_root=tmp_path / "out")


def test_non_finite_and_invalid_bool_fail_closed(tmp_path: Path) -> None:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo")
    csv_path = repo / "results/w08_a2/w08_a2_impact_matrix.csv"
    json_path = repo / "results/w08_a2/w08_a2_impact_summary.json"
    orig = csv_path.read_text(encoding="utf-8")

    csv_path.write_text(orig.replace("0.944685", "nan", 1), encoding="utf-8")
    with pytest.raises(NonFiniteMetricError):
        build_security_test_matrix(csv_path, json_path)

    csv_path.write_text(orig.replace(",True,", ",MAYBE,", 1), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_security_test_matrix(csv_path, json_path)


def test_missing_nested_threshold_key_fails_closed(tmp_path: Path) -> None:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo")
    csv_path = repo / "results/w08_a2/w08_a2_impact_matrix.csv"
    json_path = repo / "results/w08_a2/w08_a2_impact_summary.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    del data["recommended_thresholds"]["layer2_min_cosine_similarity"]
    json_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        build_security_test_matrix(csv_path, json_path)


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, list[dict[str, str]], dict]:
    repo = _create_synthetic_w08_upstream(tmp_path / "repo")
    folder = repo / "results/w08_a2"
    with (folder / "w08_a2_impact_matrix.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return repo, rows, json.loads((folder / "w08_a2_impact_summary.json").read_bytes())


def _write_inputs(repo: Path, rows: list[dict[str, str]], data: dict) -> tuple[Path, Path]:
    folder = repo / "results/w08_a2"
    csv_path = folder / "w08_a2_impact_matrix.csv"
    json_path = folder / "w08_a2_impact_summary.json"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(data), encoding="utf-8")
    return csv_path, json_path


def _set_decision(inputs, index: int, **fields) -> None:
    _, rows, data = inputs
    rows[index].update({k: str(v) for k, v in fields.items()})
    data["evaluations"][index]["decision"].update(fields)


def test_detection_and_quarantine_are_independent(inputs, tmp_path: Path) -> None:
    # Both sources agree, but the action conflicts with the flags in each case.
    _set_decision(inputs, 4, layer2_weight_flagged=False, layer3_output_flagged=False)
    _set_decision(inputs, 1, layer1_hash_rejected=False)
    _set_decision(inputs, 0, layer2_weight_flagged=True)
    _write_inputs(*inputs)
    result = run_w08_a3_pipeline(inputs[0], tmp_path / "out")
    for i in (0, 1, 4):
        assert result["security_test_matrix"][i]["verdict"] == "FAIL"
    overall = result["security_kpis"][-1]
    assert overall["l2_l3_severe_poisoning_detection_rate"] == 0.9
    assert overall["severe_poisoning_quarantine_rate"] == 1.0
    assert result["report_status"] == "W08_SECURITY_MATRIX_FAILED_VERIFICATION"
    report = next((tmp_path / "out").rglob("*.md")).read_text(encoding="utf-8")
    assert "9/10" in report and "10/10" in report
    assert result["report_status"] in report


def test_changed_outcomes_and_numerators(inputs, tmp_path: Path) -> None:
    _set_decision(inputs, 0, layer3_output_flagged=True, recommended_action="QUARANTINE_SUSPECTED_POISONING")
    _set_decision(inputs, 1, layer1_hash_rejected=False, recommended_action="ACCEPT_UPDATE")
    _set_decision(inputs, 3, layer1_hash_rejected=True, recommended_action="REJECT_TRANSIT_TAMPERING")
    _set_decision(inputs, 4, layer2_weight_flagged=False)  # L3 alone still counts.
    _write_inputs(*inputs)
    result = run_w08_a3_pipeline(inputs[0], tmp_path / "out")
    overall = result["security_kpis"][-1]
    assert overall["severe_flagged"] == 10
    assert overall["cases_passed"] == 15
    assert result["report_status"] == "W08_SECURITY_MATRIX_FAILED_VERIFICATION"
    text = next((tmp_path / "out").rglob("*.md")).read_text(encoding="utf-8")
    for count, rate in [("15/18", "83.3"), ("3/4", "75.0"), ("1/2", "50.0"), ("1/12", "8.3")]:
        assert any(f"`{count}`" in line and f"{rate}%" in line for line in text.splitlines())


@pytest.mark.parametrize("source", ["csv", "json"])
@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "class", "blank_version", "version"])
def test_exact_cases_and_metadata(inputs, source, fault) -> None:
    _, rows, data = inputs
    cases = rows if source == "csv" else data["evaluations"]
    if fault == "missing":
        cases.pop()
    elif fault == "extra":
        cases.append(dict(cases[0], scenario="extra_case"))
    elif fault == "duplicate":
        cases[-1] = cases[0].copy()
    elif fault == "class":
        cases[0]["attack_class"] = "transit_tampering"
    else:
        cases[0]["model_version"] = " " if fault == "blank_version" else "4.0.0"
    with pytest.raises(SchemaValidationError):
        build_security_test_matrix(*_write_inputs(*inputs))


@pytest.mark.parametrize("key", [
    "layer1_hash_rejected", "layer2_weight_flagged", "layer3_output_flagged", "recommended_action",
])
@pytest.mark.parametrize("fault", ["missing", "mismatch"])
def test_every_decision_field_matches_csv(inputs, key, fault) -> None:
    decision = inputs[2]["evaluations"][0]["decision"]
    if fault == "missing":
        del decision[key]
    else:
        decision[key] = "REJECT_TRANSIT_TAMPERING" if key == "recommended_action" else True
    with pytest.raises(SchemaValidationError, match=key if fault == "missing" else "MISMATCH"):
        build_security_test_matrix(*_write_inputs(*inputs))


@pytest.mark.parametrize("key", ["evaluations", "decision", "model_version", "metric", "bool"])
def test_missing_or_inconsistent_evidence(inputs, key) -> None:
    data = inputs[2]
    evaluation = data["evaluations"][0]
    if key == "evaluations":
        del data[key]
    elif key == "decision":
        del evaluation[key]
    elif key == "model_version":
        data["models_audited"][0][key] = "2.0.3"
    elif key == "metric":
        evaluation["output_metrics"]["delta_macro_f1"] = 0.2
    else:
        evaluation["decision"]["layer1_hash_rejected"] = 0
    with pytest.raises(SchemaValidationError):
        build_security_test_matrix(*_write_inputs(*inputs))


@pytest.mark.parametrize("width", [1, 2, 4, 19, 22])
def test_truncated_csv_names_line_and_column(inputs, width: int) -> None:
    csv_path, json_path = _write_inputs(*inputs)
    columns = list(inputs[1][0])
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(list(inputs[1][0].values())[:width])
    with pytest.raises(SchemaValidationError, match=f"line 20.*{columns[width]}"):
        build_security_test_matrix(csv_path, json_path)


def test_thresholds_versions_and_single_rounding(inputs, tmp_path: Path, monkeypatch) -> None:
    repo, rows, data = inputs
    data["models_audited"][0]["model_version"] = "1.2.3"
    for row, ev in zip(rows, data["evaluations"], strict=True):
        if row["model_label"] == "mlp_23f":
            ev["model_version"] = row["model_version"] = "1.2.3"
    data["recommended_thresholds"]["layer3_max_macro_f1_drop"] = 0.035
    data["evaluations"][5]["weight_metrics"]["max_layer_rel_l2"] = 12.810250426663002
    rows[5]["max_layer_rel_l2"] = "12.810250"
    data["evaluations"][7]["weight_metrics"]["cosine_similarity"] = 0.85
    rows[7]["cosine_similarity"] = "0.850000"
    data["evaluations"].reverse()  # Join by model and scenario, independent of file order.
    _write_inputs(*inputs)
    labels = []

    def capture(figure, *args, **kwargs):
        labels.extend(text.get_text() for text in figure.texts)
        for ax in figure.axes:
            labels.append(ax.get_title())
            labels.extend(ax.get_legend_handles_labels()[1])

    monkeypatch.setattr(Figure, "savefig", capture)
    result = run_w08_a3_pipeline(repo, tmp_path / "out")
    assert result["security_test_matrix"][7]["cosine_only_bypassed"] is True
    assert result["security_test_matrix"][5]["max_layer_rel_l2"] == 12.810250426663002
    text = next((tmp_path / "out").rglob("*.md")).read_text(encoding="utf-8")
    assert "12.8103" in text and "v1.2.3" in text
    assert any("v1.2.3" in s for s in labels)
    assert any("18 Cases" in s for s in labels)
    assert "L3 Drop Threshold (3.5 pp)" in labels
    for metric, threshold in [
        ("Relative L2", "> 0.25"), ("Cosine Similarity", "< 0.85"),
        ("Max Layer Rel-L2", "> 0.5"), ("Prediction Flip Rate", "> 0.02"),
        ("ΔMacro-F1", "< -0.035"), ("Mean JS Divergence", "> 0.02"),
    ]:
        assert any(f"`{metric}`" in line and f"`{threshold}`" in line for line in text.splitlines())
