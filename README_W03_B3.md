# SGOD-P1-W03-B3 — Rà soát tensor/dataloader để sẵn sàng chia FL client

Trạng thái: **Ready for Review**. Artifact này rà soát tensor và batch export của C2 trước khi chia client ở tuần 4. Artifact không tạo FL partition, không tuyên bố feature profile đã chốt và không huấn luyện mô hình FL.

## Chạy lại

Cần Python 3.10+ và NumPy.

```powershell
python scripts/w03_b3/review_tensor_dataloader.py --input-dir <thu-muc-ket-qua-C2> --output outputs/w03_b3/tensor_dataloader_review.json
python -m unittest discover -s tests/w03_b3 -v
```

`tensor_batch_contract_pass` nghĩa là sample export có shape, dtype, thứ tự feature, nhãn, metadata và batch nhất quán. `partition_ready` được giữ `false` cho đến khi có full split đã phê duyệt, shared-tail policy, scaling policy chỉ fit train và quyết định chia client.
