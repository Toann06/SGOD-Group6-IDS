"""Tests for SGOD-P3-W09-B2: canonical hash round-trip consistency & malformed format handling."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from src.federated.w09_hash_roundtrip_audit import (
    CONTRACT_ASSUMPTIONS,
    audit_checkpoint_roundtrip,
    audit_malformed_formats,
    audit_state_dict_roundtrip,
    run_w09_b2_offline_audit,
)


def test_w09_b2_roundtrip_frozen_mlp_and_cnn1d_checkpoints() -> None:
    repo = Path(__file__).resolve().parents[2]
    targets = [
        ("mlp", repo / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"),
        ("mlp", repo / "checkpoints/w05_a2/mlp_b2_baseline_b_22_best.pt"),
        ("sequence", repo / "checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"),
        ("sequence", repo / "checkpoints/w06_a2/cnn1d_b2_baseline_b_22_best.pt"),
    ]
    for family, ckpt in targets:
        res = audit_checkpoint_roundtrip(ckpt, model_family=family)
        assert res["status"] == "PASS"
        assert res["weights_hash_before"] == res["weights_hash_after"] == res["expected_weights_sha256"]
        assert res["distinct_hash_layers"] is True
        assert res["deterministic_bytes_across_key_order"] is True
        assert res["tensors_exact"] is True
        assert res["metadata_roundtrip_valid"] is True


def test_w09_b2_roundtrip_synthetic_multi_dtype_and_hash_layer_separation() -> None:
    sd = OrderedDict([
        ("conv.weight", torch.tensor([[[1.5, -0.25], [0.0, 3.75]]], dtype=torch.float32)),
        ("conv.bias", torch.tensor([0.125], dtype=torch.float16)),
        ("step_counter", torch.tensor([7, 11], dtype=torch.int64)),
        ("mask", torch.tensor([True, False], dtype=torch.bool)),
    ])
    res = audit_state_dict_roundtrip(sd, model_id="synthetic_multi_dtype", model_version="1.0.0")
    assert res["status"] == "PASS"
    assert res["weights_hash_before"] == res["weights_hash_after"]
    assert res["distinct_hash_layers"] is True
    assert res["deterministic_bytes_across_key_order"] is True
    assert res["tensors_exact"] is True
    assert res["metadata_roundtrip_valid"] is True


def test_w09_b2_malformed_binary_semantic_and_metadata_formats() -> None:
    res = audit_malformed_formats()
    assert res["status"] == "PASS"
    assert res["binary_cases_passed"] == res["binary_cases_total"] >= 20
    assert res["metadata_cases_passed"] == res["metadata_cases_total"] >= 8
    assert any(
        r["case"] == "weight_tensor_hash_mismatch_after_roundtrip" and r["passed"] is True
        for r in res["metadata_results"]
    )
    assert res["semantic_gates"] == {
        "reorder_mismatch_caught": True,
        "nan_rejected_by_semantic_gate": True,
        "inf_rejected_by_semantic_gate": True,
    }


def test_w09_b2_offline_audit_summary_and_explicit_assumptions() -> None:
    repo = Path(__file__).resolve().parents[2]
    report = run_w09_b2_offline_audit(repo)
    assert report["task_id"] == "SGOD-P3-W09-B2"
    assert report["req"] == "REQ-08"
    assert report["status"] == "PASS"
    assert report["assumptions"]["hash_contract_status"] == CONTRACT_ASSUMPTIONS["hash_contract_status"]
    assert report["assumptions"]["integration_scope"] == "BOUNDED_OFFLINE_FIXTURES_ONLY"
    assert len(report["roundtrip_checkpoints"]) == 4
