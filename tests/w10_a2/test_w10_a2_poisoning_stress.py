"""Unit, E2E, fault-injection, and artifact verification tests for SGOD-P3-W10-A2."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

from models.w04_a2 import MLPBaseline, MLPConfig
from scripts.w10_a2.run_w10_a2_poisoning_stress import (
    _validate_cli_config,
    _verify_split_disjointness,
)
from src.w09_a2.fl_integrity_runner import _make_package
from src.w10_a2 import poisoning_stress_runner as runner_mod
from src.w10_a2.poisoning_stress_runner import (
    CLASS_NAMES,
    DEFAULT_W10_SCENARIOS,
    aggregate_coordinate_trimmed_mean,
    build_client_partitions,
    build_prefix_val_probe,
    build_stratified_val_probe,
    run_multiround_stress_scenario,
)

_PKG_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_dataset(seed: int = 123, n_train: int = 600, n_val: int = 400, n_test: int = 300):
    rng = np.random.default_rng(seed)

    def _gen(n: int, ordered_prefix_missing_gear_rpm: bool = False):
        if ordered_prefix_missing_gear_rpm:
            y1 = rng.choice([0, 1, 2], size=n // 2, p=[0.6, 0.3, 0.1])
            y2 = rng.choice([3, 4], size=n - n // 2, p=[0.5, 0.5])
            y = np.concatenate([y1, y2]).astype(np.int64)
        else:
            y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.50, 0.15, 0.11, 0.12, 0.12]).astype(np.int64)
        x = rng.normal(0.0, 0.4, size=(n, 23)).astype(np.float32)
        for cls in range(5):
            mask = y == cls
            x[mask, cls * 4 : cls * 4 + 4] += 2.5
        return torch.from_numpy(x), y

    x_tr, y_tr = _gen(n_train, ordered_prefix_missing_gear_rpm=False)
    x_va, y_va = _gen(n_val, ordered_prefix_missing_gear_rpm=True)
    x_te, y_te = _gen(n_test, ordered_prefix_missing_gear_rpm=False)
    return x_tr, y_tr, x_va, y_va, x_te, y_te


def _make_trained_synthetic_mlp(x_tr: torch.Tensor, y_tr: np.ndarray, seed: int = 7) -> MLPBaseline:
    torch.manual_seed(seed)
    cfg = MLPConfig(in_features=23, num_classes=5, hidden_dims=(32, 16), dropout=0.0)
    model = MLPBaseline(cfg)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    y_t = torch.from_numpy(y_tr)
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_tr), y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def test_stratified_val_probe_covers_all_5_classes_and_is_deterministic() -> None:
    _, _, _, y_va, _, _ = _make_synthetic_dataset(n_val=400)
    idx_a, meta_a = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)
    idx_b, meta_b = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)

    assert np.array_equal(idx_a, idx_b)
    assert meta_a == meta_b
    assert meta_a.actual_size == 150
    assert meta_a.all_classes_covered is True
    for cls_idx, cname in enumerate(CLASS_NAMES):
        expected_floor = min(20, int(np.sum(y_va == cls_idx)))
        assert meta_a.class_counts[cname] >= expected_floor

    _, prefix_meta = build_prefix_val_probe(y_va, target_size=150)
    assert prefix_meta.all_classes_covered is False
    assert prefix_meta.class_counts["gear"] == 0
    assert prefix_meta.class_counts["rpm"] == 0


def test_p1_02_and_p1_04_probe_and_partition_reject_invalid_domains_and_small_targets() -> None:
    y_all5 = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    y_missing = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)

    with pytest.raises(ValueError, match="STRATIFIED_PROBE_MISSING_CLASS:rpm"):
        build_stratified_val_probe(y_missing, target_size=8, min_per_class=1, require_all_classes=True)

    # P1-02: target_size < 5 or min_per_class=0 when require_all_classes=True MUST fail closed
    with pytest.raises(ValueError, match="TARGET_SIZE_BELOW_NUM_CLASSES"):
        build_stratified_val_probe(y_all5, target_size=4, min_per_class=1, require_all_classes=True)
    with pytest.raises(ValueError, match="MIN_PER_CLASS_MUST_BE_POSITIVE"):
        build_stratified_val_probe(y_all5, target_size=10, min_per_class=0, require_all_classes=True)

    # P1-04: Out-of-domain labels and invalid dtypes rejected across stratified, prefix, and partitions
    for bad_y in (
        np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64),
        np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        np.array([0, 1, 2, 3, 4, 99], dtype=np.int64),
        np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        np.array([True, False, True, False, True]),
        np.array([], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            build_stratified_val_probe(bad_y, target_size=5, min_per_class=1)
        with pytest.raises(ValueError):
            build_prefix_val_probe(bad_y, target_size=5)
        with pytest.raises(ValueError):
            build_client_partitions(bad_y, num_clients=2, samples_per_client=2, distribution="iid")

    with pytest.raises(ValueError):
        build_stratified_val_probe(y_all5, target_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_stratified_val_probe(y_all5, target_size=5, min_per_class=1, seed=-1)


def test_client_partitions_iid_and_non_iid_are_strictly_disjoint_and_warn_on_pool_shortfall() -> None:
    _, y_tr, _, _, _, _ = _make_synthetic_dataset(n_train=1000)

    iid_parts, iid_summary = build_client_partitions(
        y_tr, num_clients=5, samples_per_client=100, distribution="iid", seed=42
    )
    non_iid_parts, non_iid_summary = build_client_partitions(
        y_tr, num_clients=5, samples_per_client=100, distribution="non_iid", seed=42
    )

    for parts, summary in ((iid_parts, iid_summary), (non_iid_parts, non_iid_summary)):
        assert len(parts) == 5
        assert summary["disjoint_verified"] is True
        concat = np.concatenate(parts)
        assert len(concat) == 500
        assert len(np.unique(concat)) == 500

    # P2-09: Non-IID pool shortfall emits explicit warning and records flag
    y_skew = np.array([0] * 195 + [1, 2, 3, 4, 1], dtype=np.int64)
    with pytest.warns(UserWarning, match="Non-IID client_"):
        _, fb_summary = build_client_partitions(
            y_skew, num_clients=2, samples_per_client=50, distribution="non_iid", seed=42
        )
    assert fb_summary.get("pool_fallback_used") is True

    with pytest.raises(ValueError):
        build_client_partitions(y_tr, distribution="unknown")


def test_p1_05_coordinate_trimmed_mean_exact_math_outlier_immunity_and_num_samples_guards() -> None:
    model = MLPBaseline(MLPConfig(in_features=23, num_classes=5, hidden_dims=(8,), dropout=0.0))
    ref_state = OrderedDict(
        (k, torch.zeros_like(v, dtype=torch.float32)) for k, v in model.state_dict().items()
    )

    def _pkg(cid: str, fill_val: float, n_samples: object = 50):
        sd = OrderedDict(
            (k, torch.full_like(v, fill_val, dtype=torch.float32).contiguous())
            for k, v in ref_state.items()
        )
        return _make_package(
            task_id="T",
            round_id=1,
            client_id=cid,
            update_id=f"u-{cid}",
            nonce=f"n-{cid}",
            model=model,
            state_dict=sd,
            num_samples=n_samples,  # type: ignore[arg-type]
            submitted_at_utc="2027-01-01T00:01:00Z",
        )

    pkgs_5 = [_pkg("c1", -1000.0), _pkg("c2", 1.0), _pkg("c3", 1.0), _pkg("c4", 1.0), _pkg("c5", 2.0)]
    out, tot, method = aggregate_coordinate_trimmed_mean(pkgs_5, ref_state, trim_k=1, min_clients=2)
    assert method == "coord_trimmed_mean_k1"
    assert tot == 250
    for tensor in out.values():
        assert torch.allclose(tensor, torch.full_like(tensor, 1.0), atol=1e-6)

    pkgs_2 = [_pkg("c1", 1.0), _pkg("c2", 3.0)]
    _, _, method_2 = aggregate_coordinate_trimmed_mean(pkgs_2, ref_state, trim_k=1, min_clients=2)
    assert method_2 == "coord_median_fallback"

    # P1-05: Strict num_samples validation rejects bool, 0, negative, float
    for bad_n in (True, False, 0, -5, 1.5):
        bad_pkg = _pkg("badn", 1.0, n_samples=bad_n)
        with pytest.raises(ValueError, match="INVALID_NUM_SAMPLES"):
            aggregate_coordinate_trimmed_mean([pkgs_5[1], bad_pkg], ref_state, trim_k=1)

    bad_nan = _pkg("bad", float("nan"))
    with pytest.raises(ValueError, match="NON_FINITE_TENSOR"):
        aggregate_coordinate_trimmed_mean([pkgs_5[1], bad_nan], ref_state, trim_k=1)

    with pytest.raises(ValueError, match="INSUFFICIENT_CLIENTS_FOR_TRIMMED_MEAN"):
        aggregate_coordinate_trimmed_mean([pkgs_5[1]], ref_state, trim_k=1, min_clients=2)


def test_p1_01_p1_03_p1_04_p2_01_p2_02_runner_hardening_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    x_tr, y_tr, x_va, y_va, x_te, y_te = _make_synthetic_dataset(seed=77, n_train=400, n_val=200, n_test=200)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=13)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=3, samples_per_client=100, distribution="iid", seed=42)
    s_idx, _ = build_stratified_val_probe(y_va, target_size=100, min_per_class=10, seed=42)

    base_spec = {
        "scenario_id": "test_guard",
        "scenario_group": "clean_baseline",
        "distribution": "iid",
        "policy": "l1_l2_l3_quarantine_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 0,
        "perturbation": "none",
    }

    # P1-01, P1-01B & P1-01C: Default fail-closed API requires canonical provenance IDs for
    # three_layer_gate (blocking even 1 Test sample when IDs are missing or overlapping), AND
    # content/alias guards still block forged-ID Test copies (alias, views, clones, strided,
    # reversed, shuffled, non-contiguous subsets, and >=10% mixed leaks).
    rng = np.random.default_rng(7)
    perm_idx = rng.permutation(len(y_te))
    subset_idx = rng.choice(len(y_te), size=50, replace=False)
    test_ids = [("test.csv", i) for i in range(len(y_te))]
    val_ids = [("val.csv", i) for i in range(len(s_idx))]

    # P1-01C: Missing provenance IDs (even on 1 Test + (N-1) Val or valid Val) MUST fail closed
    mixed_1_test_x = torch.cat([x_va[s_idx][:-1], x_te[:1].clone()], dim=0)
    mixed_1_test_y = np.concatenate([y_va[s_idx][:-1], y_te[:1].copy()])
    for probe_x_cand, probe_y_cand in (
        (mixed_1_test_x, mixed_1_test_y),
        (x_va[s_idx], y_va[s_idx]),
    ):
        with pytest.raises(ValueError, match="THREE_LAYER_GATE_REQUIRES_PROBE_AND_TEST_RECORD_IDS"):
            run_multiround_stress_scenario(
                scenario_spec=base_spec,
                model=model,
                model_label="synth_mlp",
                init_state=init_state,
                x_train=x_tr,
                y_train=y_tr,
                client_partitions=parts,
                x_probe=probe_x_cand,
                y_probe=probe_y_cand,
                x_test=x_te,
                y_test=y_te,
                num_rounds=1,
            )

    # P1-01B: Even with forged distinct IDs, alias/memory/subset/reordered/mixed Test copies fail closed
    for bad_x_probe, bad_y_probe, expected_err in (
        (None, None, "THREE_LAYER_GATE_REQUIRES_PROBE_DATA"),
        (x_va[s_idx][:-1], y_va[s_idx], "PROBE_LENGTH_MISMATCH"),
        (x_te, y_te, "PROBE_TEST_ALIAS_FORBIDDEN"),
        (x_te[:50], y_te[:50], "PROBE_TEST_MEMORY_ALIAS_FORBIDDEN"),
        (x_te.clone(), y_te.copy(), "PROBE_IDENTICAL_TO_TEST_FORBIDDEN"),
        (x_te[20:70].clone(), y_te[20:70].copy(), "PROBE_TEST_CONTENT_SUBSET_FORBIDDEN"),
        (x_te[::2].clone(), y_te[::2].copy(), "PROBE_TEST_CONTENT_SUBSET_FORBIDDEN"),
        (torch.flip(x_te, dims=[0]).clone(), y_te[::-1].copy(), "PROBE_TEST_CONTENT_SUBSET_FORBIDDEN"),
        (x_te[perm_idx].clone(), y_te[perm_idx].copy(), "PROBE_TEST_CONTENT_SUBSET_FORBIDDEN"),
        (x_te[subset_idx].clone(), y_te[subset_idx].copy(), "PROBE_TEST_CONTENT_SUBSET_FORBIDDEN"),
        (
            torch.cat([x_va[s_idx][:80], x_te[:20].clone()], dim=0),
            np.concatenate([y_va[s_idx][:80], y_te[:20].copy()]),
            "PROBE_TEST_CONTENT_OVERLAP_FORBIDDEN",
        ),
    ):
        forged_ids = (
            [("forged_val.csv", i) for i in range(len(bad_x_probe))]
            if bad_x_probe is not None
            else None
        )
        with pytest.raises(ValueError, match=expected_err):
            run_multiround_stress_scenario(
                scenario_spec=base_spec,
                model=model,
                model_label="synth_mlp",
                init_state=init_state,
                x_train=x_tr,
                y_train=y_tr,
                client_partitions=parts,
                x_probe=bad_x_probe,
                y_probe=bad_y_probe,
                x_test=x_te,
                y_test=y_te,
                num_rounds=1,
                probe_record_ids=forged_ids,
                test_record_ids=test_ids,
            )

    # P1-01B & P1-01C: Canonical record-ID overlap (1 Test + 99 Val) & duplicate/blank IDs rejected
    leaked_val_ids = [*val_ids[:-1], test_ids[0]]
    with pytest.raises(ValueError, match="PROBE_TEST_RECORD_ID_OVERLAP:1"):
        run_multiround_stress_scenario(
            scenario_spec=base_spec,
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=mixed_1_test_x,
            y_probe=mixed_1_test_y,
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
            probe_record_ids=leaked_val_ids,
            test_record_ids=test_ids,
        )
    dup_val_ids = [*val_ids[:-1], val_ids[0]]
    with pytest.raises(ValueError, match="DUPLICATE_RECORD_IDS:probe_record_ids"):
        run_multiround_stress_scenario(
            scenario_spec=base_spec,
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=x_va[s_idx],
            y_probe=y_va[s_idx],
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
            probe_record_ids=dup_val_ids,
            test_record_ids=test_ids,
        )

    # P1-02B: Runner enforces 5-class coverage for stratified_5class_val, allows legacy_w09_prefix_val
    prefix_mask = np.isin(y_va, [0, 1, 2])
    prefix_ids = [("val_prefix.csv", i) for i in range(100)]
    with pytest.raises(ValueError, match="STRATIFIED_PROBE_MISSING_CLASSES:gear,rpm"):
        run_multiround_stress_scenario(
            scenario_spec=base_spec,
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=x_va[prefix_mask][:100],
            y_probe=y_va[prefix_mask][:100],
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
            probe_record_ids=prefix_ids,
            test_record_ids=test_ids,
        )
    res_legacy_ok = run_multiround_stress_scenario(
        scenario_spec={**base_spec, "probe_mode": "legacy_w09_prefix_val"},
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_va[prefix_mask][:100],
        y_probe=y_va[prefix_mask][:100],
        x_test=x_te,
        y_test=y_te,
        num_rounds=1,
        probe_record_ids=prefix_ids,
        test_record_ids=test_ids,
    )
    assert res_legacy_ok.rounds_completed == 1

    # P1-04: Overlapping or negative client partitions rejected upfront
    with pytest.raises(ValueError, match="OVERLAPPING_CLIENT_PARTITIONS"):
        run_multiround_stress_scenario(
            scenario_spec={**base_spec, "policy": "l1_only_fedavg"},
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=[np.array([0, 1, 2]), np.array([2, 3, 4])],
            x_probe=None,
            y_probe=None,
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
        )
    with pytest.raises(ValueError, match="INVALID_PARTITION_INDEX"):
        run_multiround_stress_scenario(
            scenario_spec={**base_spec, "policy": "l1_only_fedavg"},
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=[np.array([-1, 0, 1]), np.array([2, 3, 4])],
            x_probe=None,
            y_probe=None,
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
        )

    # P2-02: Missing scenario keys, unknown probe_mode, negative seed raise ValueError
    with pytest.raises(ValueError, match="MISSING_SCENARIO_KEYS"):
        run_multiround_stress_scenario(
            scenario_spec={"scenario_id": "incomplete"},
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=x_va[s_idx],
            y_probe=y_va[s_idx],
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
        )
    with pytest.raises(ValueError, match="Unsupported probe_mode"):
        run_multiround_stress_scenario(
            scenario_spec={**base_spec, "probe_mode": "bogus_probe"},
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=x_va[s_idx],
            y_probe=y_va[s_idx],
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
        )
    with pytest.raises(ValueError, match="seed must be a non-negative int"):
        run_multiround_stress_scenario(
            scenario_spec=base_spec,
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=x_va[s_idx],
            y_probe=y_va[s_idx],
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
            seed=-1,
        )

    # P1-03: Simulator unavailable -> fail-closed when require_real_simulator=True
    monkeypatch.setattr(runner_mod, "create_ledger", lambda **_: (object(), "marked_local_mock_v2"))
    with pytest.raises(RuntimeError, match="W10_REQUIRES_BLOCKCHAIN_SIMULATOR_V1"):
        run_multiround_stress_scenario(
            scenario_spec={**base_spec, "policy": "l1_only_fedavg"},
            model=model,
            model_label="synth_mlp",
            init_state=init_state,
            x_train=x_tr,
            y_train=y_tr,
            client_partitions=parts,
            x_probe=None,
            y_probe=None,
            x_test=x_te,
            y_test=y_te,
            num_rounds=1,
            require_real_simulator=True,
        )


def test_p1_01_and_p2_03_cli_split_disjointness_and_config_validation(tmp_path: Path) -> None:
    # P1-01: Canonical (source_file, source_line) overlap between Val and Test MUST be rejected
    _verify_split_disjointness(
        ["a.csv", "a.csv"], [1, 2],
        ["b.csv", "b.csv"], [1, 2],
        ["c.csv", "c.csv"], [1, 2],
    )
    with pytest.raises(ValueError, match="SPLIT_LEAKAGE:val_test_overlap=1"):
        _verify_split_disjointness(
            ["a.csv"], [1],
            ["b.csv", "c.csv"], [1, 2],
            ["c.csv"], [2],
        )

    # P2-03 & P2-09: CLI upfront config checks reject num_clients != 5, probe_size < 5, min_per_class=0
    for sub in ("train", "val", "test"):
        (tmp_path / sub).mkdir()
    _validate_cli_config(
        export_dir=tmp_path,
        num_rounds=3,
        num_clients=5,
        samples_per_client=10,
        probe_size=20,
        min_per_class=2,
        trim_k=1,
        seed=42,
    )
    with pytest.raises(ValueError, match="DEFAULT_W10_SCENARIOS_REQUIRES_NUM_CLIENTS_5"):
        _validate_cli_config(
            export_dir=tmp_path,
            num_rounds=3,
            num_clients=4,
            samples_per_client=10,
            probe_size=20,
            min_per_class=2,
            trim_k=1,
            seed=42,
        )
    with pytest.raises(ValueError, match="PROBE_SIZE_BELOW_NUM_CLASSES"):
        _validate_cli_config(
            export_dir=tmp_path,
            num_rounds=3,
            num_clients=5,
            samples_per_client=10,
            probe_size=4,
            min_per_class=1,
            trim_k=1,
            seed=42,
        )


def test_p2_01_timestamp_rollover_supports_61_clients() -> None:
    x_tr, y_tr, _, _, x_te, y_te = _make_synthetic_dataset(seed=55, n_train=200, n_val=100, n_test=100)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=19)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # 61 disjoint clients (2 samples each = 122 <= 200)
    parts = [np.array([2 * i, 2 * i + 1], dtype=np.int64) for i in range(61)]
    spec = {
        "scenario_id": "test_61_clients",
        "scenario_group": "clean_baseline",
        "distribution": "iid",
        "policy": "l1_only_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 0,
        "perturbation": "none",
    }
    res = run_multiround_stress_scenario(
        scenario_spec=spec,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=None,
        y_probe=None,
        x_test=x_te,
        y_test=y_te,
        num_rounds=1,
    )
    assert res.rounds_completed == 1
    assert res.trajectory[0].accepted_clients == 61


def test_p2_04_no_verify_transport_error_not_counted_as_l1_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_tr, y_tr, _, _, x_te, y_te = _make_synthetic_dataset(seed=61, n_train=300, n_val=100, n_test=100)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=23)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=3, samples_per_client=50, distribution="iid", seed=42)

    orig_serialize = runner_mod.serialize_weights
    calls = {"n": 0}

    def _corrupt_first(sd):
        calls["n"] += 1
        if calls["n"] == 1:
            return b"corrupted-payload"
        return orig_serialize(sd)

    monkeypatch.setattr(runner_mod, "serialize_weights", _corrupt_first)
    spec = {
        "scenario_id": "test_no_verify_corrupt",
        "scenario_group": "clean_baseline",
        "distribution": "iid",
        "policy": "no_verify_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 0,
        "perturbation": "none",
    }
    res = run_multiround_stress_scenario(
        scenario_spec=spec,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=None,
        y_probe=None,
        x_test=x_te,
        y_test=y_te,
        num_rounds=1,
    )
    pt = res.trajectory[0]
    assert pt.round_status == "completed"
    assert pt.accepted_clients == 2
    assert pt.rejected_l1_clients == 0
    assert "PAYLOAD_CORRUPTED" in pt.reject_codes


def test_multiround_policies_l1_bypass_vs_l123_quarantine_and_trimmed_mean() -> None:
    x_tr, y_tr, x_va, y_va, x_te, y_te = _make_synthetic_dataset(seed=99, n_train=600, n_val=400, n_test=300)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=11)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=5, samples_per_client=100, distribution="iid", seed=42)
    s_idx, _ = build_stratified_val_probe(y_va, target_size=150, min_per_class=20, seed=42)
    x_probe, y_probe = x_va[s_idx], y_va[s_idx]
    probe_ids = [("val.csv", int(i)) for i in s_idx]
    test_ids = [("test.csv", i) for i in range(len(y_te))]

    spec_clean = {
        "scenario_id": "test_clean_l123",
        "scenario_group": "clean_baseline",
        "distribution": "iid",
        "policy": "l1_l2_l3_quarantine_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 0,
        "perturbation": "none",
    }
    res_clean = run_multiround_stress_scenario(
        scenario_spec=spec_clean,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
        probe_record_ids=probe_ids,
        test_record_ids=test_ids,
    )
    assert res_clean.ledger_backend == "blockchain_simulator_v1"
    assert res_clean.rounds_completed == 2
    assert res_clean.total_honest_false_rejected == 0

    spec_transit = {
        "scenario_id": "test_transit_l1",
        "scenario_group": "transit_tampering",
        "distribution": "iid",
        "policy": "l1_only_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 1,
        "perturbation": "transit_bit_flip_exp",
    }
    res_transit = run_multiround_stress_scenario(
        scenario_spec=spec_transit,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_transit.total_malicious_blocked_or_quarantined == 2
    assert all("WEIGHTS_HASH_MISMATCH" in pt.reject_codes for pt in res_transit.trajectory)

    spec_poison_l1 = {
        "scenario_id": "test_poison_l1",
        "scenario_group": "poisoning_valid_hash",
        "distribution": "iid",
        "policy": "l1_only_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 1,
        "perturbation": "sign_flip",
    }
    res_poison_l1 = run_multiround_stress_scenario(
        scenario_spec=spec_poison_l1,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_poison_l1.total_malicious_blocked_or_quarantined == 0

    spec_poison_l123 = {**spec_poison_l1, "scenario_id": "test_poison_l123", "policy": "l1_l2_l3_quarantine_fedavg"}
    res_poison_l123 = run_multiround_stress_scenario(
        scenario_spec=spec_poison_l123,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
        probe_record_ids=probe_ids,
        test_record_ids=test_ids,
    )
    assert res_poison_l123.total_malicious_blocked_or_quarantined == 2
    assert res_poison_l123.final_macro_f1 > res_poison_l1.final_macro_f1

    spec_poison_tm = {**spec_poison_l1, "scenario_id": "test_poison_tm", "policy": "l1_coord_trimmed_mean"}
    res_poison_tm = run_multiround_stress_scenario(
        scenario_spec=spec_poison_tm,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_probe,
        y_probe=y_probe,
        x_test=x_te,
        y_test=y_te,
        num_rounds=2,
    )
    assert res_poison_tm.final_macro_f1 > res_poison_l1.final_macro_f1
    assert all(pt.aggregation_method_used == "coord_trimmed_mean_k1" for pt in res_poison_tm.trajectory)


def test_round_failed_preserves_state_and_skips_aggregation() -> None:
    x_tr, y_tr, x_va, y_va, x_te, y_te = _make_synthetic_dataset(seed=77, n_train=400, n_val=200, n_test=200)
    model = _make_trained_synthetic_mlp(x_tr, y_tr, seed=13)
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    parts, _ = build_client_partitions(y_tr, num_clients=3, samples_per_client=100, distribution="iid", seed=42)
    s_idx, _ = build_stratified_val_probe(y_va, target_size=100, min_per_class=10, seed=42)

    spec = {
        "scenario_id": "test_fail_closed",
        "scenario_group": "poisoning_valid_hash",
        "distribution": "iid",
        "policy": "l1_l2_l3_quarantine_fedavg",
        "probe_mode": "stratified_5class_val",
        "num_malicious": 2,
        "perturbation": "sign_flip",
    }
    res = run_multiround_stress_scenario(
        scenario_spec=spec,
        model=model,
        model_label="synth_mlp",
        init_state=init_state,
        x_train=x_tr,
        y_train=y_tr,
        client_partitions=parts,
        x_probe=x_va[s_idx],
        y_probe=y_va[s_idx],
        x_test=x_te,
        y_test=y_te,
        num_rounds=1,
        min_fit_clients=2,
        probe_record_ids=[("val.csv", int(i)) for i in s_idx],
        test_record_ids=[("test.csv", i) for i in range(len(y_te))],
    )
    assert res.rounds_failed == 1
    assert res.rounds_completed == 0
    assert res.init_global_hash == res.final_global_hash
    assert res.trajectory[0].total_samples_aggregated == 0
    assert res.trajectory[0].global_hash_changed is False


def test_real_exported_w10_a2_artifacts_and_sha256sums() -> None:
    res_dir = _PKG_ROOT / "results" / "w10_a2"
    sha_path = res_dir / "SHA256SUMS.txt"
    if not sha_path.is_file():
        pytest.skip("Real HCRL W10-A2 artifacts not yet generated.")

    matrix_path = res_dir / "w10_a2_multiround_matrix.csv"
    traj_path = res_dir / "w10_a2_per_round_trajectory.csv"
    summary_path = res_dir / "w10_a2_stress_summary.json"
    probe_path = res_dir / "w10_a2_probe_stratification.json"

    with matrix_path.open("r", encoding="utf-8") as fh:
        matrix_rows = list(csv.DictReader(fh))
    assert len(matrix_rows) == 2 * len(DEFAULT_W10_SCENARIOS)

    with traj_path.open("r", encoding="utf-8") as fh:
        traj_rows = list(csv.DictReader(fh))
    assert len(traj_rows) == 2 * len(DEFAULT_W10_SCENARIOS) * 3

    probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
    assert probe_data["test_split_locked"] is True
    assert probe_data["stratified_5class_probe"]["all_classes_covered"] is True
    assert probe_data["legacy_w09_prefix_probe"]["class_counts"]["gear"] == 0
    assert probe_data["legacy_w09_prefix_probe"]["class_counts"]["rpm"] == 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["ledger_backend"] == "blockchain_simulator_v1"
    assert summary["test_split_locked"] is True
    assert summary["threshold_governance"] == "PENDING_MENTOR"
    kpi = summary["kpi_summary"]
    assert kpi["total_runs"] == 50
    assert kpi["total_fl_rounds"] == 150
    assert kpi["non_iid_poison_1of5_l1_blocked"] == "0/6"
    assert kpi["non_iid_poison_1of5_l123_quarantined"] == "6/6"
    assert kpi["non_iid_poison_1of5_l123_benign_false_rejections"] == "0/24"

    lines = [ln.strip() for ln in sha_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12
    for line in lines:
        expected_hash, rel_path = line.split("  ", 1)
        fp = _PKG_ROOT / rel_path
        assert fp.is_file(), f"Missing artifact listed in SHA256SUMS.txt: {rel_path}"
        raw = fp.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {rel_path}"
        assert b"\r\n" not in raw, f"CRLF detected in {rel_path}"
        assert hashlib.sha256(raw).hexdigest() == expected_hash
        text = raw.decode("utf-8")
        forbidden_tokens = ("C:" + "\\Users\\", "D:" + "\\SGOD", "C:" + "/Users/", "D:" + "/SGOD")
        for token in forbidden_tokens:
            assert token not in text, f"Personal path token leaked in {rel_path}"
