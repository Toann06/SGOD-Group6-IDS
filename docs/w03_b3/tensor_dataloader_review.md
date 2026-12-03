# Tensor and dataloader review — W03 B3

The C2 W02 default export is `hcrl_frame_18`: `X` is float32 with shape `(18, 18)`; `y` is int64 with shape `(18,)`; batch size 8 produces `(8, 8, 2)` rows. Its feature order is `can_id_int`, `dlc`, `data_0..data_7`, and `payload_mask_0..payload_mask_7`. Binary labels map normal to 0 and attack to 1. The report records labels/metadata excluded from `X`.

The review script checks those assertions against exported `.npy`, `metadata.csv`, `report.json`, and every batch file. It verifies concatenated batches reconstruct `X` and `y`, metadata mapped labels align with `y`, values are finite, and observation identities `(source_file, source_line)` are unique within this smoke sample.

The C2 artifact is suitable as a **dataloader/interface smoke-test input**. It is not suitable to declare partition-ready: it contains only 18 stratified records, has no approved train/validation/test assignment, has no train-fitted scaler, and must not validate temporal quality or model performance.

`hcrl_frame_18` remains proposed by A2. Baseline-A/B temporal profiles remain pending; they require chronology and split-boundary reset, so B3 does not approve them from this stratified sample.
