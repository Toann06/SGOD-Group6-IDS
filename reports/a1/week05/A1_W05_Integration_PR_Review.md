# SGOD-P2-W05-A1 · BIÊN BẢN REVIEW TÍCH HỢP & KHÓA GIAO DIỆN TUẦN 5 (v1.0)

| Thuộc tính | Thông tin |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W05-A1` *(Giai đoạn 2 — Tuần 5, hạn cổng 1: `17/12/2026`, cổng FL: `19/12/2026`)* |
| **Owner (A1)** | Nguyễn Quốc Việt |
| **Đối chiếu kỹ thuật** | Trương Trọng Tấn (A2) · Trúc Ngân (A3) · Phân nhóm B (`B1/B2/B3`) · Phân nhóm C (`C1/C2/C3/C4`) |
| **Ngày rà soát** | `15/12/2026` *(đối chiếu trực tiếp nhánh `main` tại `147d3a0` và các PR mở Tuần 4–5)* |
| **Trạng thái tổng thể** | **`READY_FOR_REVIEW_WITH_BLOCKERS`** *(Khóa kỹ thuật `docs/model_interface.md v1.0` hoàn tất; luồng FL E2E `A2 ↔ B3 ↔ C2` còn bị chặn bởi prototype `B3`)* |

---

## 1. Phạm vi các Pull Request và Thành phần đã Rà soát

| PR / Nguồn | Mã Task | Tác giả | Commit | Trạng thái trên GitHub (`15/12/2026`) | Phạm vi kiểm tra A1 |
|---|---|---|---|---|---|
| **`main`** | W4 Base (`A1/A2/A3/A4/B1/B2/B3/C1/C2/C4`) | Nhóm 6 | `147d3a0` | `MERGED` | Checkpoint W04 `18f`, `FLServer` C2, `LocalSoftmaxClient` B3, `docs/model_interface.md` cũ |
| **`PR #35`** | `P2-W5-A2` | `trongtan0079` | `e41061f` | `OPEN (clean)` | Checkpoint `23f/22f`, `verify_checkpoint()`, `6` tệp `.npz`, cầu nối `C3 → C2` & `B2 → A2`, chống rò rỉ |
| **`PR #34`** | `P2-W5-A3` | `trucngan1612` | `445aa24` | `OPEN (APPROVED)` | Khớp `7/7` lượt thật, `require_comparable=True`, tách `observed` vs `inferred`, bảng FNR từng lớp |
| **`PR #33`** | `P2-W5-B2` | `nhathuy1945` | `9f3eebc` | `OPEN` | `LocalClientDataset` (`18f`), kiểm định tương thích Python `3.10.11`, ánh xạ `source_id` |
| **`PR #32`** | `P2-W4-C3` | `Anh19205` | `1874bdc` | `OPEN` | Tuần tự hóa `sgod-torch-bin-v1`, thứ tự khóa `state_dict` khi giải mã sang `C2` |
| **`PR #30`** | `P2-W5-B1` | `hiep018` | `d2fe75f` | `OPEN` | Thống kê dữ liệu `Train-only` theo từng Client (`IID / Non-IID`) |

> [!NOTE]
> **Phụ thuộc khi chạy kiểm thử hợp đồng (`tests/w05_a1/test_contract.py`):** Bộ test kiểm định trực tiếp các checkpoint và dự đoán của `PR #35 (P2-W5-A2)`. Nếu merge PR này lên `main` **trước** `PR #35`, các test phụ thuộc `models.w05_a2` sẽ tự động bỏ qua an toàn (`pytest.importorskip`) để không làm đỏ CI; khi chạy cùng `PR #35`, toàn bộ test hợp đồng chạy thực tế `100%`. Khuyến nghị thứ tự merge: **`PR #35` → `PR #34` → `PR #32` → `PR #33` → PR `P2-W5-A1`**.

---

## 2. Bảng Kết quả Rà soát Tích hợp (`A ↔ B ↔ C`)

| Hạng mục tích hợp | Kết quả | Bằng chứng kiểm chứng & Hành động tiếp theo |
|---|---|---|
| **1. `A2` Checkpoints (`18f`, `23f`, `22f`)** | **`PASS` (kèm lưu ý verifier A2)** | `tests/w05_a1/test_contract.py` xác thực đủ 3 checkpoint (`require_frozen=True`, `weights_only=True`) và forward tạo logits `float32` `(2, 5)` hữu hạn. Riêng `scaler_stats` (`train_only_standard_scaler`, độ dài khớp, hữu hạn, `std > 0`) áp dụng cho 2 checkpoint W05 (`23f`, `22f`); checkpoint legacy W04 (`18f`) có `scaler_policy = "PENDING_MENTOR"` và `scaler_stats = None`. **Lưu ý mở ở `W05-A2`:** `verify_checkpoint()` hiện chưa tự chặn 3 ca metadata sai (`scaler_stats=None`, sai `scaler_stats.feature_profile`, sai `scaler_policy`) — cần siết thêm ở vòng A2 tiếp theo. *(Kiểm tra hợp đồng, không thay thế đánh giá lại HCRL.)* |
| **2. `A2 → C2` (`FLServer`)** | **`PASS` (phạm vi khởi tạo G3)** | `FLServer` của `C2` nạp thành công cả 2 checkpoint `W05-A2` (`23f`, `22f`), gọi `create_global_package()` khớp tuyệt đối `model_signature`. Chưa chứng minh vòng FL nhiều Client thật end-to-end. |
| **3. `C3 → C2` (`sgod-torch-bin-v1` → `FLServer`)** | **`PASS` (có điều kiện: cầu nối + hash chuẩn A2/C2)** | `C3` giải mã `state_dict` theo thứ tự bảng chữ cái trong khi `C2` yêu cầu thứ tự đăng ký PyTorch (`STATE_DICT_KEYS_MISMATCH` nếu gọi trực tiếp). Ngoài ra, nếu truyền SHA-256 của payload `C3` làm `weights_sha256`, `C2` từ chối với `WEIGHTS_HASH_MISMATCH`. Luồng `C3 → C2` chỉ `PASS` khi: (a) gọi `reorder_state_dict_for_model()` để khôi phục thứ tự khóa và (b) giữ nguyên/tính `weights_sha256` theo hàm băm chuẩn hóa `A2/C2`. |
| **4. `B2 → A2` (Tensor `18f` → `23f/22f`)** | **`PARTIAL` (đã có cầu nối phía A2)** | `B2 W05` (`PR #33`) hiện materialize tensor `18f`. Phía `W05-A2` đã cung cấp sẵn hàm `transform_18f_stream_to_profile()` (đã kiểm chứng trên luồng `18f` trong `test_contract.py`). Cần `B2/B3` truyền kèm `timestamps` và `source_files` đúng thứ tự hàng trước khi nạp vào mô hình `23f/22f`. |
| **5. `A2 → B3` (`Flower Client`)** | **`BLOCKED`** | `src/w04_b3/local_client.py` (`LocalSoftmaxClient`) là prototype tuyến tính mặc định `18f / 2` lớp (cấu hình được kích thước nhưng vẫn chỉ nhận đúng `2` mảng `[W, b]`), trong khi `MLPBaseline` có `10` tensor (`23f/22f`, `5` lớp). `test_contract.py` xác nhận `set_parameters()` ném `ValueError`. Cần `B3` nâng cấp lên adapter PyTorch `MLPBaseline` giữ đúng `model_signature`, thứ tự khóa, `scaler_stats` và `class_order` `5` lớp. |
| **6. `B3 ↔ C2` (Vòng FL E2E `19/12`)** | **`BLOCKED` (chờ B3)** | Chưa có bài kiểm thử chạy thông 1 vòng FL thật (`G3 → local fit trên dữ liệu thật → G4 hash + n_k → C2 FedAvg`). Chỉ đóng blocker sau khi `B3` cập nhật adapter MLP và chạy thành công tối thiểu 1 round với `C2`. |
| **7. `A2 → A3` (Alignment dự đoán)** | **`PASS`** | Toàn bộ `6/6` tệp `results/w05_a2/predictions_*.npz` có cùng `15.002` `sample_ids` duy nhất, cùng `y_true`, `y_prob` hữu hạn nằm trong `[0, 1]`, tổng xác suất hàng `≈ 1.0` (`atol=1e-5`) và `argmax(y_prob) == y_pred`. |
| **8. Chống rò rỉ dữ liệu (`Leakage`)** | **`PARTIAL` (đạt ở mức mã nguồn)** | `training/w05_a2/train_w05_a2_ablation.py` kiểm tra trùng/giao nhau theo `(source_file, source_line)`, bắt buộc đủ 4 tệp manifest cho `REAL`, dựng đặc trưng độc lập từng split, fit `StandardScaler` thuần trên Train và khóa `checkpoint_frozen=True` trước khi chấm Test. Dữ liệu HCRL thô nằm ngoài Git nên không tái kiểm chứng full train/val metadata trực tiếp từ kho mã. |
| **9. Reset thời gian theo `source_line` gap** | **`OPEN` (Tuần 6)** | `build_causal_23_and_22_features()` của `W05-A2` hiện nhận `(x_18, timestamps, source_files)` — đã reset tại ranh giới `source_file` và `gap > 1.0s`, phù hợp lát cắt 100k liên tục vật lý của W05. Tuy nhiên chưa nhận tham số `source_line` để tự reset khi dòng bị gián đoạn trong `<= 1.0s` trên phân vùng Client; cần `A2/B2/C2` bổ sung khi chạy phân mảnh ở Tuần 6. |
| **10. Tương thích Runtime Python `3.10`** | **`OPEN` (legacy W04 & chưa chạy runtime 3.10)** | Riêng gói `W05-A1` (`tests/w05_a1/test_contract.py`) đạt AST Python `3.10` và `ruff --target-version py310` (`0` lỗi). `W05-A2` và `W05-A3` đã bỏ `datetime.UTC` sang `timezone.utc`, nhưng kiểm tra mở rộng Ruff ghi nhận còn 3 cảnh báo nhỏ ngoài phạm vi A1 (`W05-A2 mlp_model.py:292 RUF100`, `W05-A3 confusion_matrix.py:3 I001`, `phase2_evaluator.py:3 I001`), và kiểm tra AST không thay thế chạy thực tế trên Python `3.10.11`. Tệp legacy `models/w04_a2/mlp_baseline.py` (dòng `23`) vẫn còn `from datetime import UTC` (cần Python `>= 3.11`), như `B2` đã báo cáo trong `dataloader_contract_compatibility.md`; cần thống nhất runtime `>= 3.11` hoặc vá `timezone.utc` ở W04. |

---

## 3. Cổng Nghiệm thu Bắt buộc trước Mốc `19/12/2026`

1. **`B3` & `C2`:** Đồng bộ `model_signature`, `feature_profile` (`23f` hoặc `22f`, cấm trộn), `class_order` (`5` lớp), `scaler_stats` và thứ tự khóa `state_dict`; từ chối mọi mismatch trước `FedAvg`.
2. **`C3` & `C2`:** Áp dụng `reorder_state_dict_for_model()` sau giải mã G4 để vượt `STATE_DICT_KEYS_MISMATCH`, đồng thời giữ/tính `weights_sha256` theo hàm băm chuẩn hóa `A2/C2` (không dùng SHA-256 của payload vận chuyển C3) để tránh `WEIGHTS_HASH_MISMATCH`.
3. **`B2` & `B3`:** Dùng `transform_18f_stream_to_profile()` (hoặc xuất trực tiếp `23f/22f` đúng quy tắc `(t-1.0, t]`, `gap > 1.0s`, `ddof=1`), giữ nguyên identity `(source_file, source_line)`, phân vùng `Train-only` và tuyệt đối không dùng Test để fit scaler hay chọn checkpoint.
4. **Nghiệm thu E2E `19/12`:** Chạy thông tối thiểu **1 vòng FL thật** `A2 ↔ B3 ↔ C2` (`2–3` Client), xác minh `G3/G4` hash, `n_k` bảo toàn số mẫu thực và lưu log kiểm chứng trước khi đóng blocker.
5. **Tuần 6 (`A2/B2/C2`):** Chốt bổ sung cơ chế reset trạng thái thời gian theo `source_line` gap cho phân mảnh Client không liên tiếp và thống nhất phiên bản Python toàn nhóm.

---

## 4. Kết quả Kiểm định Kỹ thuật Gói `P2-W5-A1`

- **Kiểm thử hợp đồng (`tests/w05_a1/test_contract.py`):** Chạy trên tổ hợp `main (147d3a0) + PR #35 (e41061f)` đạt **`8/8 PASSED`** (xác thực `18f`, `23f`, `22f`, `6` `.npz` alignment, `FLServer` C2 load, `B3` incompatibility, cầu nối `C3 → C2` và cầu nối `B2 → A2`).
- **Kiểm tra tĩnh:** `ruff check --target-version py310` đạt `0` lỗi; cú pháp AST Python `3.10` hợp lệ; `pyrefly check` đạt `0` lỗi trên môi trường dự án; `0` CRLF, `0` BOM, `0` đường dẫn máy cá nhân.
- **Toàn vẹn:** Khóa đầy đủ mã băm tại `reports/a1/week05/SHA256SUMS.txt`.

---

## 5. Quyết định của A1
Khóa kỹ thuật `docs/model_interface.md` phiên bản **`v1.0`** theo mô hình đa hồ sơ (`18f/23f/22f`), giữ nguyên mọi mục `PENDING_MENTOR` chờ Giảng viên hướng dẫn phê duyệt. PR này **không** sửa mã nguồn của `A2/B2/B3/C2/C3` và **không** chứa dữ liệu HCRL thô.
