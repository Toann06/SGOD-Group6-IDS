"""Tests for W07-B2 dataset, checkpoint, multi-seed, and FL-log reproducibility."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.federated.w07_reproducibility import (
    compare_fl_round_logs,
    verify_a2_a3_multiseed_reproducibility,
    verify_dataset_and_partition_reproducibility,
    verify_preliminary_upstream_artifacts,
    verify_w07_release_candidates,
)


def test_dataset_and_partition_reproducibility() -> None:
    repo = Path(__file__).resolve().parents[2]
    res = verify_dataset_and_partition_reproducibility(
        dataset_manifest_path=repo / "results/preprocessing/week03/dataset_manifest.json",
        split_manifest_path=repo / "results/preprocessing/week03/split_manifest.json",
        w05_summary_path=repo / "reports/b2/week05/phase4_scenarios_summary.json",
    )
    assert res["status"] == "PASS"
    assert res["dataset_identity_match"] is True
    assert res["split_sample_reproducible"] is True
    assert len(res["core3_scenarios"]) == 3


def test_a2_a3_multiseed_reproducibility() -> None:
    repo = Path(__file__).resolve().parents[2]
    res = verify_a2_a3_multiseed_reproducibility(repo_root=repo, metric_atol=1e-6)
    assert res["status"] == "PASS"
    assert len(res["checkpoints"]) == 2
    assert all(c["checkpoint_frozen"] and c["state_dict_sha256_match"] for c in res["checkpoints"])
    assert "b2_baseline_a_23" in res["cross_seed_variability"]


def test_compare_fl_round_logs_same_vs_diff_seed() -> None:
    r1 = {
        "feature_profile": "b2_baseline_a_23",
        "total_samples": 5000,
        "accepted_clients": 5,
        "global_model_hash_after": "abc123",
        "avg_train_loss": 0.123456,
    }
    r2_same = dict(r1)
    r3_tampered = dict(r1, global_model_hash_after="def456")

    assert compare_fl_round_logs(r1, r2_same, require_same_seed_exact_hash=True)["status"] == "PASS"
    assert compare_fl_round_logs(r1, r3_tampered, require_same_seed_exact_hash=True)["status"] == "FAIL"
    r4_loss_drift = dict(r1, avg_train_loss=0.13)
    assert compare_fl_round_logs(r1, r4_loss_drift, require_same_seed_exact_hash=True, metric_atol=1e-5)["status"] == "FAIL"


def test_w07_missing_input_and_independent_process_determinism(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_dataset_and_partition_reproducibility(
            dataset_manifest_path=tmp_path / "missing.json",
            split_manifest_path=tmp_path / "missing2.json",
            w05_summary_path=tmp_path / "missing3.json",
        )

    repo = Path(__file__).resolve().parents[2]
    script = (
        "import torch; from pathlib import Path; "
        "from models.w05_a2.mlp_model import verify_checkpoint, compute_state_dict_sha256; "
        "torch.manual_seed(42); "
        "m, _ = verify_checkpoint(Path('checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt'), require_frozen=True); "
        "x = torch.randn(8, 23); y = torch.randint(0, 5, (8,)); "
        "loss = torch.nn.functional.cross_entropy(m(x), y); loss.backward(); "
        "print(compute_state_dict_sha256(m.export_canonical_state_dict()), f'{loss.item():.8f}')"
    )
    out1 = subprocess.check_output([sys.executable, "-c", script], cwd=str(repo), text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", script], cwd=str(repo), text=True).strip()
    assert out1 == out2 and len(out1.split()[0]) == 64


def test_verify_preliminary_upstream_artifacts_contract() -> None:
    b1_rows = [
        {"scenario": sc, "seed": s, "failed_rounds": 0, "rejected_client_updates": 0, "macro_f1_best": 0.98 + 0.001 * i}
        for sc in ("iid_K5_seed42", "label_K5_a0.1_nsiid_seed42", "label_K5_a0.5_nsiid_seed42", "label_K5_a0.5_seed42")
        for i, s in enumerate((42, 43, 44))
    ]
    res = verify_preliminary_upstream_artifacts(
        c3_multiround={
            "all_global_checksums_verified": True,
            "all_client_update_checksums_verified": True,
            "round_log": [{"global_roundtrip_exact": True}, {"global_roundtrip_exact": True}],
        },
        c4_smoke={
            "round_result": {"status": "completed", "accepted_clients": 3},
            "global_model_hash_before": "aaa",
            "global_model_hash_after": "bbb",
        },
        b1_scaled_runs=b1_rows,
        a2_w06_summary={
            "split_manifest_sha256": "68e21aa393f3ecd007fade35b91a533341445b8d5d08bcb999874aa63f634619",
            "hyperparameters": {"seeds": [42, 43, 44]},
            "checkpoints": {"cnn1d_23f": {}},
        },
    )
    assert res["status"] == "PASS"
    assert res["acceptance_scope"] == "PRELIMINARY_NOT_GD2_ACCEPTANCE"
    assert len(res["b1_cross_seed_variation"]) == 4


def test_verify_w07_release_candidates_contract() -> None:
    res = verify_w07_release_candidates(
        b1_partition_manifest={"manifest_version": "w07-1.0.0-rc1", "status": "RELEASE_CANDIDATE_PENDING_A3", "K": 5, "seed": 42, "source_commit": None},
        a2_demo_release_manifest={
            "release_status": "DEMO_RELEASE_CANDIDATE_PENDING_MENTOR",
            "canonical_split_verification": {"train_samples": 70923, "val_samples": 12011, "test_samples": 15002, "disjoint_canonical_ids_verified": True},
            "models": {"cnn1d_23f": {}},
        },
        a3_model_comparison_report={"total_runs": 18},
    )
    assert res["status"] == "PASS"
    assert res["acceptance_scope"] == "PRELIMINARY_NOT_GD2_ACCEPTANCE"
    assert res["b1_is_release_candidate_not_frozen"] is True
    assert res["a2_is_release_candidate_not_frozen"] is True
