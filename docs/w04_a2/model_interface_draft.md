# A2 Alignment Note — `model_interface.md` (`v1.0.2-draft-aligned`)

- **Canonical Contract:** Maintained by **A1 (Trúc Ngân)** at `SGOD_Tuan_4/P2-W4-A1/model_interface.md` (`v1.0.2`).
- **A2 Implementation Status:** `models/w04_a2/mlp_baseline.py`, `training/w04_a2/train_mlp_baseline.py`, and `configs/w04_a2/mlp_baseline_config.json` are **100% aligned** with `model_interface.md v1.0.2`:
  - `SGODIDSModel` attributes: `model_id = "mlp_baseline"`, `model_version = "1.0.0"`, `input_mode = "frame_2d"`, `n_features`, `num_classes`.
  - Parameter prefixes: `backbone.*` and `classifier.*` (zero `BatchNorm` layers; `LayerNorm` default for FL Non-IID stability).
  - Feature order: exact `18f`, `23f` (with `global_iat`), `22f` (with `global_iat`, no `can_id_int`), and `10f` mock.
  - Checkpoint pair: pure CPU `float32` `state_dict` in `<name>.pt` + `<name>.meta.json` with `model_signature`, `state_dict_keys`, `state_dict_shapes`, `state_dict_sha256`, `training_origin`, `checkpoint_frozen`, and `val_metrics`, verified by 6-step `verify_checkpoint()` (`torch.load(..., weights_only=True)`).
  - Imbalance policy: `weighted_loss_preserve_raw_nk` (inverse-frequency `CrossEntropyLoss`, no SMOTE/resampling).
