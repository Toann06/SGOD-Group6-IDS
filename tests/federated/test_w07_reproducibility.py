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
