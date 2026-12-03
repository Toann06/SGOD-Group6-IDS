# SGOD-P1-W03-B3 — Tensor/dataloader review for FL partition readiness

Status: **Ready for Review**. This artifact reviews the C2 Week 2 tensor and batch export before Week 4 client partitioning. It does not create FL partitions, declare a feature profile final, or train an FL model.

## Run

Python 3.10+ with NumPy is required.

```powershell
python scripts/w03_b3/review_tensor_dataloader.py --input-dir <C2-results-dir> --output outputs/w03_b3/tensor_dataloader_review.json
python -m unittest discover -s tests/w03_b3 -v
```

`tensor_batch_contract_pass` means the exported sample has consistent shape, dtype, feature order, labels, metadata, and batches. `partition_ready` deliberately remains false until a full approved split, shared-tail policy, train-only scaling policy, and client-partition decision exist.
