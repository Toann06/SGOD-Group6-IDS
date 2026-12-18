# SGOD-P2-W05-A1 — Biên bản review tích hợp v1.0

Owner: Nguyễn Quốc Việt (A1). Phạm vi: snapshot main được cung cấp ngày 15/12/2026. Trạng thái: READY_FOR_REVIEW, chưa có xác nhận Mentor/B3/C2.

| Hạng mục | Kết quả | Bằng chứng / hành động |
|---|---|---|
| A2 checkpoint 18f, 23f, 22f | PASS | test_contract.py: xác thực checkpoint và forward tổng hợp; không phải đánh giá lại HCRL |
| A2 → C2 | PASS phạm vi khởi tạo | FLServer tải cả hai checkpoint W05 và tạo G3; chưa chạy vòng FL thật |
| A2 → B3 | BLOCKED | LocalSoftmaxClient chỉ nhận W,b, mặc định 18f/2 lớp; MLP có 10 tensor. Cần adapter MLP đồng nhất signature, key order, scaler, class order |
| B3 ↔ C2 | BLOCKED end-to-end | B3 prototype NumPyClient khác G3/G4 state_dict; cần kiểm thử transport, round, hash và n_k |
| B2 → A2 | PARTIAL | B2 W05 materialized 18f; cần adapter causal 23f/22f, scaler train-only |
| A3 predictions | PASS alignment | 6 NPZ cùng 15.002 ID duy nhất, cùng nhãn, xác suất hữu hạn và argmax khớp |
| Leakage | PARTIAL | training/w05_a2/train_w05_a2_ablation.py kiểm tra duplicate/overlap, build riêng từng split, fit scaler train-only, chọn checkpoint theo validation. Không có full train/val metadata trong ZIP để tái kiểm chứng zero overlap |
| source_line | OPEN | builder W05 nhận timestamp/source_file, không nhận source_line; chưa bảo đảm reset khi dòng không liên tiếp. Cần A2/B2/C2 xác nhận hoặc sửa adapter |
| Runtime | OPEN | reports/b2/week05/dataloader_contract_compatibility.md ghi nhận datetime.UTC không tương thích Python 3.10; cần thống nhất runtime >=3.11 hoặc sửa import |

## Cổng nghiệm thu
- B3/C2: cùng model signature, feature profile, class order, scaler, state_dict keys/shapes; từ chối mismatch trước FedAvg; không trộn 22f/23f.
- B2/C2: giữ identity source_file/source_line, train-only partition, không dùng test cho fit, scaler hay checkpoint selection. Đối chiếu manifest và disjoint sets trên dữ liệu đầy đủ.
- A2: xác nhận reset temporal tại source_line gap và segment boundary; A3 đối chiếu sample IDs và split hash.
- Chạy một round thật A2–B3–C2, kiểm tra G3/G4 hash và accounting n_k; ghi bằng chứng trước khi đóng blocker.
- Kiểm thử trong snapshot: xem test_results.txt. Ruff/Pyrefly chưa chạy vì không có executable trong môi trường. Không tuyên bố full suite hay integration PASS.

## Quyết định
Khóa contract kỹ thuật đa profile, không tự chọn profile/kiến trúc cuối cùng hoặc binary/multiclass thay Mentor. Không sửa code của A2/B3/C2 trong PR này. Không commit raw HCRL.
