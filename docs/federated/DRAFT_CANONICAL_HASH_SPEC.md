# DRAFT Canonical Serialization & Hash Contract Specification (B+C Alignment — 23/12)

> **Status:** `DRAFT` — Đề xuất phục vụ buổi thống nhất B+C ngày 23/12/2026. Không tự ý thay thế code hiện tại của A2/C2/C3 trước khi được chốt.

## 1. Phân tách 3 tầng Hash

| Tầng | Chuẩn hiện hành | Mục đích | Đầu vào băm |
| :--- | :--- | :--- | :--- |
| **Layer 1: Transport / Payload Hash (C3)** | `src/federated/serialization.py` (`SGOD` v1) | Chống hỏng bit / cắt xén gói tin khi truyền tải | `[Metadata Len][Sorted Metadata JSON][Little-Endian Tensor Bytes]` |
| **Layer 2: Model State Identity Hash (A2/C2)** | `compute_state_dict_sha256` (`sgod-torch-bin-v1`) | Định danh ngữ nghĩa `state_dict` theo thứ tự đăng ký PyTorch | `[Domain Tag][Key Order][Shape/Dtype][Raw Tensor Bytes]` |
| **Layer 3: Blockchain Audit Record (Group C)** | `hash_contract.md` (chờ chốt 23/12) | Lưu vết bất biến trên chuỗi | Nên ghi rõ cả `payload_sha256` (Layer 1) hoặc `model_state_sha256` (Layer 2) kèm `round_id`, `client_id` |

## 2. Quy tắc chuyển đổi tại ranh giới `C3 -> C2`
- Khi `deserialize_weights()` trả về dict theo thứ tự alphabet của C3, bên nhận **bắt buộc** gọi `reorder_state_dict_for_model(state_dict, expected_keys)` trước khi tính `compute_state_dict_sha256()` hoặc nạp vào `MLPBaseline`.

## 3. Giới hạn bảo mật (Hash Integrity != Poisoning Resistance)
- Một cập nhật bị đầu độc (`poison_scale = -100.0`) vẫn tạo ra C3 payload và `sgod-torch-bin-v1` hash hoàn toàn hợp lệ sau round-trip.
- Do đó, hash chỉ xác thực **tính toàn vẹn (integrity)** và **nguồn gốc gói tin**, không thay thế các cơ chế phát hiện model poisoning (A4 / robust aggregation).
