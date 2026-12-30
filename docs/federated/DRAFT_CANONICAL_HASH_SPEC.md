# DRAFT Canonical Serialization & Hash Contract Specification (B+C Alignment — 23/12)

> **Status:** `DRAFT` — Tài liệu đề xuất phục vụ buổi thống nhất B+C ngày `23/12/2026`. Không tự ý thay thế code hiện tại của A2/B1/C1/C2/C3/C4 trước khi có phê duyệt chính thức. Tham chiếu kèm: `docs/blockchain/hash_contract.md` (`Draft v0.2`), `src/w08_b1/hash_metadata.py`, và `docs/federated/W08_BC_MEETING_BRIEF_23_12.md`.

---

## 1. Phân tách 3 định danh Hash & Tham chiếu mã nguồn

| Tên trường (theo `w05_c3_real_multiround.json`) | Chuẩn / Hàm thực thi | Tầng & Mục đích | Dữ liệu / Byte đầu vào chính xác |
| :--- | :--- | :--- | :--- |
| **`weights_sha256`** | `models/w05_a2/mlp_model.py::compute_state_dict_sha256()` (và `src/w08_a2/weight_impact_probe.py::compute_canonical_weights_sha256()`) | **Semantic `state_dict` Identity** (`sgod-torch-bin-v1`) | `weights_sha256` băm `sgod-torch-bin-v1\|` + từng tensor theo thứ tự khóa (`mlp_model` giữ thứ tự đăng ký PyTorch; `w08_a2` dùng `sorted(keys)`) gồm `{key}\|{ndim}\|{shape}\|float32\|` + raw little-endian `<f4` C-order bytes. |
| **`serializer_checksum_sha256`** | `src/federated/serialization.py::serialize_weights()` (nhúng ở bytes `8..39`) | **C3 Binary Payload Integrity** (`MAGIC_HEADER = b"SGOD"`, `FORMAT_VERSION = 1`) | SHA-256 trên `[Metadata Length (4B big-endian uint32)][Metadata JSON (UTF-8, sorted keys, compact separators, không NaN/Inf)][Canonical little-endian CPU tensor bytes nối theo thứ tự alphabet của tên tensor]`. |
| **`payload_sha256`** | `scripts/w05_c3/run_real_multiround_audit.py` (SHA-256 trên toàn bộ gói tin transport `encode_global_package` / `encode_client_update`) | **Transport Envelope Identity** | SHA-256 trên toàn bộ byte envelope đã đóng gói (gồm header/metadata gói FL G3/G4 và payload C3 bên trong). |

---

## 2. Yêu cầu chuẩn hóa Tensor & Ranh giới `C3 -> C2`

1. **Thứ tự khóa & `reorder_state_dict_for_model`:**
   - C3 (`src/federated/serialization.py`) tuần tự hóa và giải tuần tự hóa tensor theo **thứ tự alphabet** (`backbone.0.bias` đứng trước `backbone.0.weight`).
   - FL Server C2 (`src/fl/server.py`, `src/fl/validation.py`) và A2 (`docs/W5-C1.md`) yêu cầu **10 tensors** theo **thứ tự đăng ký PyTorch** (`backbone.0.weight`, `backbone.0.bias`, ..., `classifier.bias`).
   - **Bắt buộc tại ranh giới `C3 -> C2`:** Gọi `reorder_state_dict_for_model(decoded_sd, expected_keys)` trước khi tính `compute_state_dict_sha256()` hoặc nạp vào `FLServer.submit_update()`.
2. **Ràng buộc dtype, shape, endianness & tính hữu hạn:**
   - Mọi tensor cập nhật phải là CPU contiguous `torch.float32` (`is_contiguous() == True`), khớp shape của model profile (`18`, `22`, hoặc `23` features đầu vào), biểu diễn little-endian `<f4`.
   - `torch.isfinite(t).all() == True` (cấm `NaN`, `+Inf`, `-Inf`): lưu ý C3 ở tầng transport vẫn tuần tự hóa raw bytes của `NaN` nếu không chặn trước, nên cổng semantic `UpdateValidator` của C2 và L1/L2 của A2 bắt buộc kiểm tra `isfinite()`.
3. **Tính xác định & Round-trip:**
   - Với cùng `state_dict` (bất kể thứ tự chèn khóa đầu vào), `serialize_weights()` tạo ra chuỗi byte giống hệt nhau giữa các lần chạy và giữa các tiến trình Python độc lập (`tests/federated/test_w08_canonical_serialization.py`).

---

## 3. Liên kết với A2 L1/L2/L3 & Giới hạn bảo mật

- Tương thích hoàn toàn với khung kiểm định 3 lớp của `SGOD-P3-W08-A2` (`src/w08_a2/weight_impact_probe.py`):
  - **Layer 1 (`weights_sha256` / C3 checksum):** Phát hiện 100% sai lệch bit trên đường truyền (transit tampering, truncated payload, wrong magic/version).
  - **Layer 2 (Weight-Space) & Layer 3 (Output-Space):** Phát hiện cập nhật độc hại / model poisoning.
- **Khẳng định bắt buộc:** Một bản cập nhật bị đầu độc (`poison_scale = -100.0` trong `hash_vs_poisoning_demo.json`) vẫn tạo được `serializer_checksum_sha256` và `weights_sha256` hợp lệ 100% sau round-trip. Do đó **Hash Integrity != Model Poisoning Detection**.

---

## 4. Các điểm mở cần B+C thống nhất ngày 23/12/2026

1. **Trường hash ghi lên Blockchain:** Thống nhất ghi `weights_sha256` (semantic identity), `serializer_checksum_sha256` (C3 payload), hay cặp `(weights_sha256, payload_sha256)` kèm `(task_id, round_id, client_id, model_signature)`.
2. **Thứ tự khóa trong `compute_state_dict_sha256` vs `compute_canonical_weights_sha256`:** Đồng bộ giữa `mlp_model.py` (registration order) và `w08_a2` (`sorted(keys)`) khi cần tái tính độc lập ngoài PyTorch `Module`.
3. **Xử lý lỗi mismatch ở FL Server (`W08-C2`):** Quy định mã lỗi reject và cơ chế ghi log audit khi lệch hash giữa C3 transport và blockchain record.

---

## 5. Đề xuất Acceptance Tests cho Group C (Blockchain Read/Write — 26/12/2026)

1. **Round-trip Write/Read Exactness:** Ghi `(task_id, round_id, client_id, hash)` lên smart contract và đọc lại khớp 100% chuỗi hex 64 ký tự (lowercase).
2. **Tamper Rejection:** Sửa 1 bit ở payload hoặc hash đọc từ blockchain -> FL Server từ chối cập nhật và giữ nguyên `global_model_hash`.
3. **Replay / Duplicate Protection:** Gửi lại cùng `(task_id, round_id, client_id, nonce)` ở vòng khác hoặc trùng vòng -> bị chặn.
4. **Cross-Process Determinism:** Client (tạo hash) và Blockchain Verifier (tái tính hash) chạy ở 2 tiến trình độc lập cho kết quả khớp tuyệt đối.
