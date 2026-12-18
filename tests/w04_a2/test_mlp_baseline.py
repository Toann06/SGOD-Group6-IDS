"""Comprehensive unit and smoke tests for SGOD-P2-W04-A2 MLPBaseline (A1 v1.0.2 aligned)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from models.w04_a2 import (
    WEIGHT_SERIALIZATION_FORMAT,
    MLPBaseline,
    MLPConfig,
    compute_state_dict_sha256,
    default_meta_path,
    save_checkpoint,
    verify_checkpoint,
)
from training.w04_a2 import (
    DatasetSplit,
    compute_class_weights,
    evaluate_model,
    generate_synthetic_smoke_dataset,
    load_c1_c2_run_dir,
    load_npz_dataset,
    run_smoke_training,
    set_seed,
    train_one_epoch,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "w04_a2" / "mlp_baseline_config.json"


@pytest.mark.parametrize("in_features", [10, 18, 22, 23])
@pytest.mark.parametrize("num_classes", [2, 5, 6])
def test_dynamic_shapes_and_probabilities(in_features: int, num_classes: int) -> None:
    set_seed(42)
    cfg = MLPConfig(in_features=in_features, num_classes=num_classes)
    model = MLPBaseline(cfg)

    assert model.model_id == "mlp_baseline"
    assert model.input_mode == "frame_2d"
    assert model.n_features == in_features
    assert model.num_classes == num_classes

    x = torch.randn(16, in_features, dtype=torch.float32)
    logits = model(x)
    probs = model.predict_proba(x)
    preds = model.predict(x)

    assert logits.shape == (16, num_classes)
    assert probs.shape == (16, num_classes)
    assert preds.shape == (16,)
    assert torch.isfinite(logits).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert int(preds.min()) >= 0 and int(preds.max()) < num_classes


def test_state_dict_prefixes_and_no_batchnorm() -> None:
    cfg = MLPConfig(in_features=18, num_classes=5)
    model = MLPBaseline(cfg)
    keys = list(model.state_dict().keys())
    assert any(k.startswith("backbone.") for k in keys)
    assert "classifier.weight" in keys and "classifier.bias" in keys
    assert not any(k.startswith("head.") for k in keys)
    has_bn = any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert not has_bn


def test_input_guards_reject_bad_shape_and_non_finite() -> None:
    cfg = MLPConfig(in_features=18, num_classes=5)
    model = MLPBaseline(cfg)

    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        model(torch.zeros(4, 22, dtype=torch.float32))

    with pytest.raises(ValueError, match="Expected 2D input tensor"):
        model(torch.zeros(4, 4, 18, dtype=torch.float32))

    x_nan = torch.zeros(4, 18, dtype=torch.float32)
    x_nan[0, 3] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(x_nan)

    x_inf = torch.zeros(4, 18, dtype=torch.float32)
    x_inf[1, 2] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        model(x_inf)


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="in_features"):
        MLPConfig(in_features=0, num_classes=2)
    with pytest.raises(ValueError, match="num_classes"):
        MLPConfig(in_features=18, num_classes=1)
    with pytest.raises(ValueError, match="class_order"):
        MLPConfig(in_features=18, num_classes=5, class_order=("normal", "attack"))
    with pytest.raises(ValueError, match="norm_type"):
        MLPConfig(in_features=18, num_classes=2, norm_type="batchnorm")


def test_compute_class_weights_preserves_raw_nk_and_handles_missing_class() -> None:
    y = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    w = compute_class_weights(y, num_classes=3, strategy="inverse_freq")
    assert w.dtype == torch.float32
    assert torch.isfinite(w).all()
    assert pytest.approx(float(w[0]), rel=1e-5) == 0.75
    assert pytest.approx(float(w[1]), rel=1e-5) == 1.5
    assert pytest.approx(float(w[2]), abs=1e-7) == 0.0

    with pytest.raises(ValueError, match="out of range"):
        compute_class_weights(np.array([0, 5], dtype=np.int64), num_classes=5)


def test_flower_ndarrays_round_trip() -> None:
    set_seed(42)
    cfg = MLPConfig(in_features=18, num_classes=5)
    model_a = MLPBaseline(cfg)
    model_b = MLPBaseline(cfg)

    arrays = model_a.get_ndarrays()
    assert all(a.dtype == np.float32 for a in arrays)
    model_b.set_ndarrays(arrays)

    sha_a = compute_state_dict_sha256(model_a.export_cpu_state_dict())
    sha_b = compute_state_dict_sha256(model_b.export_cpu_state_dict())
    assert sha_a == sha_b

    with pytest.raises(ValueError, match="Expected"):
        model_b.set_ndarrays(arrays[:-1])


def test_model_signature_changes_on_architecture_or_feature_change() -> None:
    m_18 = MLPBaseline(MLPConfig(in_features=18, num_classes=5, feature_profile="hcrl_frame_18"))
    m_18_dup = MLPBaseline(MLPConfig(in_features=18, num_classes=5, feature_profile="hcrl_frame_18"))
    m_22 = MLPBaseline(MLPConfig(in_features=22, num_classes=5, feature_profile="b2_baseline_b_22"))

    assert m_18.compute_model_signature() == m_18_dup.compute_model_signature()
    assert m_18.compute_model_signature() != m_22.compute_model_signature()


def test_pure_state_dict_checkpoint_6step_verify_and_tamper_detection(tmp_path: Path) -> None:
    set_seed(42)
    cfg = MLPConfig(
        in_features=18,
        num_classes=5,
        class_order=("normal", "dos", "fuzzy", "gear", "rpm"),
    )
    model = MLPBaseline(cfg)
    ckpt_path = tmp_path / "mlp_test.pt"
    meta_path = default_meta_path(ckpt_path)
    assert meta_path.name == "mlp_test.meta.json"

    meta = save_checkpoint(
        model,
        ckpt_path,
        training_origin="SYNTHETIC",
        checkpoint_frozen=True,
    )
    assert meta["weight_serialization_format"] == WEIGHT_SERIALIZATION_FORMAT
    assert meta["training_origin"] == "SYNTHETIC"
    assert meta["is_mock_or_sample"] is True
    assert meta["model_signature"] == model.compute_model_signature()
    assert ckpt_path.is_file() and meta_path.is_file()

    # Verify .pt contains PURE state_dict (OrderedDict of tensors, no wrapper dict)
    raw_loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert list(raw_loaded.keys()) == list(model.state_dict().keys())

    loaded_model, loaded_meta = verify_checkpoint(
        ckpt_path,
        expected_signature=model.compute_model_signature(),
        require_frozen=True,
        verify_sha256=True,
    )
    assert loaded_meta["state_dict_sha256"] == meta["state_dict_sha256"]
    x = torch.randn(8, 18, dtype=torch.float32)
    assert torch.allclose(model.predict_proba(x), loaded_model.predict_proba(x), atol=1e-6)

    # Signature mismatch guard
    with pytest.raises(ValueError, match="ERR_SIGNATURE_MISMATCH"):
        verify_checkpoint(ckpt_path, expected_signature="0" * 64)

    # Tamper with state_dict_sha256 -> CHECKPOINT_HASH_MISMATCH
    tampered = json.loads(meta_path.read_text(encoding="utf-8"))
    tampered["state_dict_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="CHECKPOINT_HASH_MISMATCH"):
        verify_checkpoint(ckpt_path, verify_sha256=True)

    # Missing sidecar -> CHECKPOINT_INCOMPLETE
    meta_path.unlink()
    with pytest.raises(FileNotFoundError, match="CHECKPOINT_INCOMPLETE"):
        verify_checkpoint(ckpt_path)


def test_deterministic_smoke_training_reproducibility(tmp_path: Path) -> None:
    dataset = generate_synthetic_smoke_dataset(in_features=18, num_classes=5, seed=42)
    cfg = MLPConfig(
        in_features=18,
        num_classes=5,
        class_order=("normal", "dos", "fuzzy", "gear", "rpm"),
    )

    s1 = run_smoke_training(
        dataset=dataset,
        model_config=cfg,
        epochs=2,
        batch_size=32,
        seed=42,
        checkpoint_path=tmp_path / "run1.pt",
        is_mock_or_sample=True,
    )
    s2 = run_smoke_training(
        dataset=dataset,
        model_config=cfg,
        epochs=2,
        batch_size=32,
        seed=42,
        checkpoint_path=tmp_path / "run2.pt",
        is_mock_or_sample=True,
    )

    assert s1["is_mock_or_sample"] is True
    assert s1["checkpoint_metadata"]["state_dict_sha256"] == s2["checkpoint_metadata"]["state_dict_sha256"]
    assert pytest.approx(s1["epoch_history"][-1]["train_loss"], abs=1e-7) == s2["epoch_history"][-1]["train_loss"]
    assert s1["test_metrics"] is not None
    assert s1["test_metrics"]["macro_f1"] is not None


def test_single_class_val_test_split_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    dataset = DatasetSplit(
        X_train=rng.normal(size=(40, 22)).astype(np.float32),
        y_train=np.array([0] * 30 + [1] * 10, dtype=np.int64),
        X_val=rng.normal(size=(15, 22)).astype(np.float32),
        y_val=np.zeros(15, dtype=np.int64),
        X_test=rng.normal(size=(18, 22)).astype(np.float32),
        y_test=np.zeros(18, dtype=np.int64),
        source_name="single_class_val_test_fixture",
    )
    cfg = MLPConfig(
        in_features=22,
        num_classes=2,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        class_order=("normal", "attack"),
    )
    summary = run_smoke_training(
        dataset=dataset,
        model_config=cfg,
        epochs=1,
        batch_size=16,
        seed=42,
        summary_path=tmp_path / "summary.json",
        is_mock_or_sample=True,
    )
    assert summary["epoch_history"][0]["val"]["single_class_split"] is True
    assert summary["epoch_history"][0]["val"]["macro_f1"] is None
    assert summary["test_metrics"]["single_class_split"] is True
    assert summary["test_metrics"]["macro_f1"] is None


def test_npz_loader_round_trip(tmp_path: Path) -> None:
    npz_file = tmp_path / "sample.npz"
    np.savez(
        npz_file,
        X_train=np.ones((10, 18), dtype=np.float32),
        y_train=np.array([0, 1] * 5, dtype=np.int64),
    )
    ds = load_npz_dataset(npz_file)
    assert ds.X_train.shape == (10, 18)
    assert ds.y_train.shape == (10,)
    assert ds.X_val is None and ds.X_test is None


def test_default_config_json_aligned_with_a1_and_a2() -> None:
    raw = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert raw["model_id"] == "mlp_baseline"
    assert raw["input_mode"] == "frame_2d"
    assert raw["active_feature_profile"] in raw["feature_profiles"]
    assert raw["active_label_contract"] in raw["label_contracts"]
    assert raw["training"]["class_imbalance_policy"] == "weighted_loss_preserve_raw_nk"
    for prof_name, prof in raw["feature_profiles"].items():
        assert len(prof["feature_order"]) == prof["n_features"], prof_name
    assert "global_iat" in raw["feature_profiles"]["b2_baseline_a_23"]["feature_order"]
    assert "global_iat" in raw["feature_profiles"]["b2_baseline_b_22"]["feature_order"]
    assert "can_id_int" not in raw["feature_profiles"]["b2_baseline_b_22"]["feature_order"]


def test_c1_c2_run_dir_loader_and_end_to_end_training(tmp_path: Path) -> None:
    """Verify A2 loads C1/C2 W3 export layout ({train,val,test}/{X.npy,y.npy,report.json})."""
    raw_cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    feat_order = raw_cfg["feature_profiles"]["hcrl_frame_18"]["feature_order"]
    rng = np.random.default_rng(42)
    run_dir = tmp_path / "c1_c2_hcrl_export"

    for split_name, n_rows in (("train", 50), ("val", 20), ("test", 20)):
        split_dir = run_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        X = rng.normal(size=(n_rows, 18)).astype(np.float32)
        y = (np.arange(n_rows, dtype=np.int64) % 5)
        np.save(split_dir / "X.npy", X)
        np.save(split_dir / "y.npy", y)
        report = {
            "schema_version": "1.0.0",
            "profile": "hcrl_frame_18",
            "rows": n_rows,
            "feature_order": feat_order,
            "n_features": 18,
            "label_mode": "multiclass",
            "label_mapping": {
                "mode": "multiclass",
                "source_column": "attack_type",
                "mapping": {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4},
            },
            "label_counts": {str(c): int((y == c).sum()) for c in range(5)},
            "X_dtype": "float32",
            "X_shape": [n_rows, 18],
            "y_dtype": "int64",
            "y_shape": [n_rows],
        }
        (split_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    ds = load_c1_c2_run_dir(run_dir)
    assert ds.X_train.shape == (50, 18) and ds.X_train.dtype == np.float32
    assert ds.y_train.shape == (50,) and ds.y_train.dtype == np.int64
    assert ds.X_val is not None and ds.X_test is not None

    cfg = MLPConfig(
        in_features=18,
        num_classes=5,
        feature_profile="hcrl_frame_18",
        feature_order=tuple(feat_order),
        class_order=("normal", "dos", "fuzzy", "gear", "rpm"),
    )
    ckpt_path = tmp_path / "mlp_c1_c2_smoke.pt"
    summary = run_smoke_training(
        dataset=ds,
        model_config=cfg,
        epochs=1,
        batch_size=16,
        seed=42,
        checkpoint_path=ckpt_path,
        is_mock_or_sample=True,
    )
    assert summary["epoch_history"][0]["train_loss"] > 0.0
    assert summary["test_metrics"]["macro_f1"] is not None
    loaded_model, loaded_meta = verify_checkpoint(ckpt_path, require_frozen=True, verify_sha256=True)
    assert loaded_meta["model_signature"] == loaded_model.compute_model_signature()


def test_c2_w3_dataset_batch_contract_with_mlp_baseline() -> None:
    """Verify W3Dataset-style (float32 (B,18), int64 (B,)) DataLoader batches train & eval cleanly."""
    set_seed(42)
    X = torch.randn(32, 18, dtype=torch.float32)
    y = torch.arange(32, dtype=torch.long) % 5
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y), batch_size=8, shuffle=False
    )
    model = MLPBaseline(MLPConfig(in_features=18, num_classes=5))
    criterion = torch.nn.CrossEntropyLoss(weight=compute_class_weights(y.numpy(), 5))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tr = train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
    ev = evaluate_model(model, loader, criterion, torch.device("cpu"), num_classes=5)
    assert tr["num_samples"] == 32 and np.isfinite(tr["train_loss"])
    assert ev["num_samples"] == 32 and ev["macro_f1"] is not None

