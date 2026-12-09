# SGOD-P2-W4-A1 · FEDERATED LEARNING CONTRACT (`fl_contract.md`)

| Thuộc tính | Giá trị đặc tả |
|---|---|
| **Mã nhiệm vụ** | `P2-W4-A1` *(Giai đoạn 2 — Tuần 4, cổng khóa nội bộ `09–11/12/2026`, hạn ClickUp `13/12/2026`)* |
| **Phiên bản tài liệu** | `v1.0.2-draft-aligned` (`05/12/2026`) |
| **Chủ sở hữu & Phối hợp** | Kiến trúc & Hợp đồng: **A1** · FL Server & FedAvg: **C2** (`P2-W4-C2`) · FL Client: **B3** (`P2-W4-B3`) · Partition: **B1/B2** · Đánh giá: **A3** · Integrity/Blockchain: **C3** |
| **Trạng thái chung** | **READY_FOR_REVIEW_WITH_OPEN_DECISIONS** *(Hợp đồng giao tiếp, vòng đời Round, FedAvg & xử lý lỗi đã hoàn thiện; giao thức truyền `D-05`, số client `K`, tham số Non-IID & bộ lọc Lớp 2 còn gắn `PENDING_MENTOR` / `PENDING_C2_B3`)* |
| **Tài liệu nền kế thừa** | [model_interface.md](model_interface.md), `A1-W2-01 V2.2` (`G3–G6`, `DF-01..06`, `WF-01..08`), `A1-W3-02 V1.1`, `A3 fedavg_demo.py` (`PR #17`), `B1 W04` (`PR #18`), `B3 review_report_v1.md` (`PR #15`), `C3 hash_contract.md` (`Draft v0.2`, `PR #16`) |

---

## 1. Mục đích, Phạm vi và Phân tách Quyết định Mở

Hợp đồng `fl_contract.md` chuẩn hóa giao thức trao đổi giữa **FL Server (`C2`)** và **FL Client (`B3`)** qua cổng **`G3` (`Server → Client`)** và **`G4` (`Client → Server`)**, bảo đảm tính nhất quán với [model_interface.md](model_interface.md) và sẵn sàng tích hợp cổng **`G5–G6` (`Blockchain Integrity`)** ở Giai đoạn 3 mà không phải sửa lại cấu trúc gói tin.

| Hạng mục | Trạng thái | Căn cứ & Ghi chú |
|---|---|---|
| Vòng đời 1 Round FL (`Broadcast → Local Train → Validate → FedAvg → Eval Val`) | **LOCKED_CONTRACT** | Kế thừa `A1-W2-01` (`WF-01..08`), `A3 fedavg_demo.py`, `C3 hash_contract.md Draft v0.2`. |
| Định danh `task_id`, `round_id`, `client_id`, `update_id`, `model_version`, `model_signature` | **LOCKED_CONTRACT** | Đồng bộ trực tiếp với Metadata Model Update của `C3 hash_contract.md Draft v0.2`. |
| Giao thức truyền tải tầng mạng (`gRPC` của Flower vs `REST`) | **`PENDING_MENTOR` (`D-05`)** & **`PENDING_C2_B3`** | `A1-W3-02` khuyến nghị mặc định `Flower gRPC`; chấp nhận lớp bọc trừu tượng để C2/B3 triển khai prototype trước `11/12`. |
| Số client `K` & kịch bản `IID / Non-IID` chính thức | **`PENDING_MENTOR` (`DEC-004`)** & **`PENDING_C2_B3`** | `A1-W3-02` nêu `K = 3..5`, `Dirichlet α = 0.5`; `B1 W04` (`PR #18`) hiện tạo sẵn `8` kịch bản với giả định `K = 5`, `seed = 42`. |
| Phiên bản `python`/`flwr` chính thức trong Docker/requirements | **`PENDING_C4`** | `C4 PR #6` đang `OPEN`; `main` vẫn dùng `requirements.txt` khởi tạo chưa khai báo `flwr`. |
| Chế độ phòng thủ Lớp 2 chống đầu độc (`Krum` / `Median`) & quy trình Blockchain (`OI-08`) | **`PENDING_MENTOR` (`D-06`, `OI-08`)** *(thuộc Giai đoạn 3)* | Trong Giai đoạn 2 (`CFG-A` FL thuần), thực thi FedAvg chuẩn kèm kiểm định toàn vẹn tham số; trường `accepted` trong `fedavg()` chừa sẵn móc nối cho bộ lọc GĐ3. |

---

## 2. Giao tiếp giữa FL Client và FL Server (`G3` & `G4`)

### 2.1. Kiến trúc phân tách trách nhiệm & Ranh giới dữ liệu (`TB-1..TB-3`)
- **Ranh giới bảo mật dữ liệu gốc (`Raw Data Boundary`):** Dữ liệu CAN bus thô và tensor `(X_local, y_local)` **tuyệt đối nằm tại biên (`B3 Flower Client`)** — không gửi bất kỳ frame CAN hay mẫu tensor nào qua `G3`/`G4` về Server (`C2`) hay lên Blockchain (`C3`).
- **Tách kênh truyền:** Trọng số mô hình (`state_dict` `float32`) truyền **ngoài chuỗi (Off-chain)** giữa Server và Client. Ở chế độ có Blockchain (GĐ3, `CFG-B`), chỉ `weights_sha256` + metadata định danh đi **trên chuỗi (On-chain)** qua `G5–G6`.
- **Thống nhất định dạng trao đổi với `Flower` (`PENDING_C2_B3` chi tiết hàm serialization):**
  - Mảng trọng số trao đổi giữa Server và Client là danh sách tensor `NumPy` `float32` ánh xạ **1–1** theo thứ tự cố định `model_meta["state_dict_keys"]` (tức `ndarrays_to_parameters` / `parameters_to_ndarrays` trong `flwr`), kèm dictionary `metrics` mang metadata bắt buộc ở mục 3 và mục 4.

### 2.2. Luồng chuẩn cho 1 vòng huấn luyện (`round_id = t`, `t >= 1`)

```text
[Step 0] Khởi tạo phiên (t=0):
  Server (C2) nạp Global Checkpoint khởi tạo W_0 + verify_checkpoint(), khóa model_signature.
  │
[Step 1] Phân phối Global Model (Cổng G3: Server -> Client):
  Server gửi GlobalWeightsPackage (W_{t-1}, task_id, round_id=t, model_id, model_version, model_signature, global_model_hash, round_config).
  │
[Step 2] Kiểm định & Huấn luyện cục bộ (Client B3):
  Client kiểm tra tương thích model_signature, finiteness(W_{t-1}), round_id==t, global_model_hash.
  Client nạp W_{t-1}, huấn luyện trên phân vùng Train cục bộ (chỉ số từ B1 W04 / B3, 0 overlap Val/Test).
  │
[Step 3] Nộp Model Update (Cổng G4: Client -> Server):
  Client đóng gói ClientUpdatePackage (W_t^{(k)}, n_k, task_id, round_id=t, client_id, update_id, model_version, model_signature, nonce, weights_sha256).
  │
[Step 4] Kiểm định, (Verify G6 nếu bật BC) & Tổng hợp FedAvg (Server C2):
  Server chạy verify_client_update() cho từng gói -> xác định tập hợp lệ S(t).
  Nếu |S(t)| >= min_fit_clients (và >= 1): tính W_t = FedAvg(S(t)).
  Nếu |S(t)| == 0: giữ nguyên W_t <- W_{t-1}, gắn round_failed = True.
  │
[Step 5] Đánh giá trên Validation & Lưu Checkpoint:
  Server đánh giá W_t trên tập Val toàn cục (A3), cập nhật best checkpoint theo max macro_f1 (tie-break min val_loss).
  Tập Test bị khóa (checkpoint_frozen = True) đến khi kết thúc phiên FL.
```

---

## 3. Phân phối Global Model (`G3: Server → Client`)

### 3.1. Cấu trúc gói tin `GlobalWeightsPackage`

| Trường bắt buộc | Kiểu dữ liệu | Mô tả & Ràng buộc |
|---|---|---|
| `task_id` | `str` | Định danh duy nhất của phiên FL (vd `"sgod_p2_w5_fl_run01"`). |
| `round_id` | `int` | Chỉ số vòng hiện tại (`round_id >= 1` cho vòng train; `0` cho khởi tạo). |
| `model_id` | `str` | Định danh kiến trúc (`"mlp_baseline"`, `"cnn_1d"`, v.v. — khớp `model_interface.md`). |
| `model_version` | `str` | Phiên bản SemVer của mô hình (vd `"1.0.0"`). |
| `model_signature` | `str` | SHA-256 `64-hex` của schema cấu trúc tham số & đặc trưng (`model_interface.md` §8). |
| `global_state_dict` | `OrderedDict[str, float32]` / `List[ndarray]` | Toàn bộ trọng số `W_{t-1}` trên CPU `float32`, theo đúng thứ tự `state_dict_keys`. |
| `global_model_hash` | `str` | SHA-256 `64-hex` của `global_state_dict` theo chuẩn `sgod-torch-bin-v1` (theo `A4 DF-04/DF-05`). |
| `local_epochs` | `int` | Số epoch huấn luyện cục bộ vòng `t` (`>= 1`, khuyến nghị `1..2` ở Non-IID để giảm client drift `R2-03`). |
| `batch_size` | `int` | Kích thước mini-batch cục bộ (`>= 1`). |
| `learning_rate` | `float` | Tốc độ học cục bộ (`> 0.0`, hữu hạn). |
| `sent_at_utc` | `str` | Dấu thời gian ISO-8601 UTC phát gói tin. |

### 3.2. Kiểm tra bắt buộc tại Client trước khi Train (`G3 Gate`)
Client **tuyệt đối không** nạp `global_state_dict` nếu vi phạm bất kỳ điều kiện nào sau đây:
1. `task_id` hoặc `round_id` không khớp phiên đang tham gia / `round_id <= last_completed_round`.
2. `model_id`, `model_version`, hoặc `model_signature` khác với cấu hình cục bộ của Client (`ERR_SIGNATURE_MISMATCH`).
3. Số lượng tensor, khóa `state_dict`, hình dạng `shape` hoặc `dtype != float32` không khớp (`ERR_SHAPE_MISMATCH` / `ERR_DTYPE_NOT_FLOAT32`).
4. Có bất kỳ phần tử `NaN` hoặc `±Inf` nào trong `global_state_dict` (`ERR_NONFINITE_WEIGHTS`).
5. `SHA-256(global_state_dict) != global_model_hash` (`ERR_HASH_MISMATCH`).

---

## 4. Local Training và Model Update (`Client` & `G4: Client → Server`)

### 4.1. Quy tắc dữ liệu & Huấn luyện cục bộ tại Client (`B3` + `B1 W04`)
- **Chỉ số phân vùng bất biến (`Train-only`):** Client `k` chỉ nạp các mẫu có khóa `(source_file, source_line)` thuộc `partition_map.json` của riêng Client `k` (thuộc tập `Train`), **0 giao cắt** với `Val` và `Test`. *(Lưu ý: cần xử lý thống nhất offset `0-based` của B1 W04 vs `1-based` của C1/C2 theo mục 3 của `A1_CROSS_TEAM_ALIGNMENT.md` — `PENDING_C2_B3`).*
- **Bảo toàn không gian đầu ra `C`:** Dù tập Train cục bộ của Client Non-IID thiếu một số lớp tấn công, mô hình vẫn huấn luyện với `logits` đầu ra đầy đủ `C` lớp (`C=5` hoặc `C=2` theo `class_order` toàn cục).
- **Chụp `n_k` trung thực & chính sách mất cân bằng lớp (`weighted_loss_preserve_raw_nk`):** `num_samples` (`n_k`) phải bằng chính xác số mẫu (hoặc số cửa sổ `sequence_3d`) thực sự đã đi qua bước huấn luyện ở vòng `t`. Khi xử lý mất cân bằng lớp trên nút khách FL, sử dụng hàm mất mát `CrossEntropyLoss(weight=...)` theo trọng số nghịch đảo tần suất (lớp vắng mặt trên nút Non-IID nhận trọng số `0.0`, không phát sinh `NaN`); **cấm áp dụng SMOTE hoặc lấy mẫu lại (oversampling/undersampling)** làm thay đổi số mẫu `n_k` thực tế gửi về `FedAvg`.

### 4.2. Cấu trúc gói tin `ClientUpdatePackage` (`G4` — Đồng bộ `C3 hash_contract.md Draft v0.2`)

| Trường bắt buộc | Kiểu dữ liệu | Mô tả & Ràng buộc |
|---|---|---|
| `task_id` | `str` | Khớp `task_id` của `GlobalWeightsPackage` vòng `t`. |
| `round_id` | `int` | Khớp `round_id == t` hiện tại của Server. |
| `client_id` | `str` | Mã định danh Client duy nhất (vd `"client_00"`, ..., `"client_04"`). |
| `update_id` | `str` | Định danh duy nhất của bản cập nhật (vd `f"{task_id}_r{round_id}_{client_id}_{nonce}"`). |
| `model_id` | `str` | Khớp `model_id` của vòng `t`. |
| `model_version` | `str` | Khớp `model_version` của vòng `t`. |
| `model_signature` | `str` | Khớp `model_signature` của vòng `t`. |
| `updated_state_dict` | `OrderedDict[str, float32]` / `List[ndarray]` | Trọng số sau huấn luyện cục bộ `W_t^{(k)}` (CPU, C-contiguous, `float32`). |
| `num_samples` (`n_k`) | `int` | Số mẫu huấn luyện cục bộ thực tế (`type(n_k) is int and n_k > 0`; cấm `bool`, `float`, `<= 0`). |
| `weights_sha256` | `str` | SHA-256 `64-hex` tính trên `updated_state_dict` theo chuẩn `sgod-torch-bin-v1` *(ánh xạ sang trường `weights_hash` trong `C3 hash_contract.md Draft v0.2`)*. |
| `nonce` | `str` | Chuỗi ngẫu nhiên/chống lặp theo quy ước `hash_contract.md Draft v0.2`. |
| `local_metrics` | `dict[str, float]` | `{ "train_loss": <float hữu hạn>, "train_duration_ms": <float >= 0> }` *(tùy chọn thêm `bytes_tx`)*. |
| `submitted_at_utc` | `str` | Dấu thời gian ISO-8601 UTC khi Client hoàn tất gói cập nhật *(ánh xạ sang trường `timestamp` trong `C3 hash_contract.md`)*. |

> [!NOTE]
> **Ánh xạ trường khi băm `metadata_hash` với `C3 hash_contract.md Draft v0.2` (`contract_version: "v2"`):** Theo `docs/blockchain/hash_contract.md` §4.2.1 (`PR #16`), các trường bắt buộc đầu vào của `metadata_hash` dùng tên: `contract_version`, `task_id`, `model_id`, `model_version`, `round_id`, `update_id`, `participant_id` *(nhận từ `client_id`)*, `weights_hash` *(nhận từ `weights_sha256`)*, `hash_algorithm` (`"SHA-256"`), `serialization_version` (`"sgod-torch-bin-v1"`), `num_samples`, `nonce`, `timestamp` *(nhận từ `submitted_at_utc`)*. Việc giữ ánh xạ 1–1 này giúp `fl_contract.md` nối trực tiếp sang `C3` ở Giai đoạn 3 mà không sai lệch tên trường.

---

## 5. Aggregation và Cập nhật Global Model (`Server`)

### 5.1. Thuật toán Tổng hợp `FedAvg` Chuẩn hóa (Đồng bộ 100% với `A3 fedavg_demo.py`)
Sau khi kết thúc bước xác thực tất cả gói `ClientUpdatePackage` nhận được trước ngưỡng `round_timeout_s` (`PENDING_C2_B3` giá trị timeout cụ thể):
1. Xác định tập hợp lệ `S(t) = { k | accepted_k = True }`.
2. **Trường hợp `|S(t)| >= min_fit_clients` (và `>= 1`):**
   - Tổng số mẫu chấp nhận: `N_t = Σ_{k ∈ S(t)} n_k` (số nguyên dương `int`).
   - Với từng khóa tensor `p` trong `state_dict_keys`:
     ```text
     W_t[p] = ( Σ_{k ∈ S(t)} (n_k / N_t) * float64(W_t^(k)[p]) ).to(float32)
     ```
     *(Cộng dồn ở `float64` hoặc `math.fsum` tương đương `A3 fedavg_demo.py` trước khi ép về `float32` để tránh trôi sai số dấu phẩy động khi tổng hợp nhiều client).*
   - Kiểm tra lại `torch.isfinite(W_t[p]).all()` sau tổng hợp; tính `global_model_hash` mới cho `W_t`.
3. **Trường hợp `|S(t)| == 0` hoặc `|S(t)| < min_fit_clients` (`round_failed = True`):**
   - **Không chia cho `0`** và **không hủy toàn bộ tiến trình nếu cấu hình cho phép tiếp tục**: Server giữ nguyên trọng số vòng trước `W_t ← W_{t-1}`, ghi log `accepted_clients = 0`, `total_samples = 0`, `round_failed = True` (khớp chính xác hành vi `fedavg()` trong `P1-W3-A3/training/w03_a3/fedavg_demo.py`).
   - Nếu `round_failed = True` liên tiếp quá ngưỡng `max_consecutive_failed_rounds` (mặc định đề xuất `3`), Server dừng sớm có kiểm soát và báo lỗi `ERR_CONSECUTIVE_ROUND_FAILURES`.

### 5.2. Đánh giá sau tổng hợp, Early Stopping & Đo độ trễ tách lớp (`A3 V1.1`)
- Sau mỗi vòng hợp lệ, Server đánh giá `W_t` trên **tập `Val` toàn cục** (`A3 evaluation_metrics.py`), ghi `macro_f1`, `val_loss`, `benign_fpr`, `fnr_per_class`.
- Tiêu chí chọn `best checkpoint` theo `A3 select_best_checkpoint()`:
  - Ưu tiên **`max(val macro_f1)`**; nếu hòa nhau (`==`), chọn **`min(val_loss)`**.
  - Lưu cặp `<run_id>_best.pt` + `.meta.json` khi cải thiện; `checkpoint_frozen = True` chỉ mở khi đánh giá cuối trên `Test`.
- **Tách 3 thành phần độ trễ (`A4 P5` & `A3`):** Nhật ký vòng học phải ghi tách biệt `ids_inference_ms`, `fl_communication_ms` (gửi nhận `G3+G4` + `FedAvg`), và `blockchain_verify_ms` (`0.0` ở `CFG-A` FL thuần; đo thực tế ở `CFG-B` GĐ3), kèm `bytes_tx` và `bytes_rx`.

---

## 6. Round ID, Client ID, Model Version & Chống Trùng Lặp

1. **Tính đơn điệu của `round_id`:** Bắt đầu từ `1` (`0` chỉ dành cho snapshot khởi tạo); tăng nghiêm ngặt `+1` sau mỗi vòng kết thúc (`round_id_next == round_id_prev + 1`), không tái sử dụng `round_id` trong cùng `task_id`.
2. **Tính duy nhất của cặp `(task_id, round_id, client_id)`:** Mỗi `client_id` chỉ được phép có tối đa **1 bản cập nhật hợp lệ** trong 1 `round_id` của cùng `task_id`. Bản gửi thứ hai trùng `(task_id, round_id, client_id)` bị loại bỏ với mã `ERR_DUPLICATE_CLIENT_UPDATE` (chống *replay attack* / lỗi mạng gửi lặp, đồng bộ mục `hash_contract.md Draft v0.2`).
3. **Truy vết đa vòng & Đồng nhất `model_version`:**
   - Mọi bản cập nhật `ClientUpdatePackage` phải mang đúng `model_id`, `model_version`, `model_signature` của `GlobalWeightsPackage` vòng `t`.
   - Khóa đối chiếu cho Blockchain ở GĐ3 (`G5–G6`) là tuple 5 thành phần: `(task_id, round_id, client_id, update_id, model_version)` cùng `weights_sha256`.

---

## 7. Quy tắc Xử lý Lỗi và Dữ liệu Trao đổi Không Hợp lệ

Server (`C2`) và Client (`B3`) bắt buộc phân loại, từ chối và ghi log JSON có cấu trúc cho mọi lỗi dưới đây **trước khi đưa vào `FedAvg` hoặc nạp mô hình**:

| Mã lỗi chuẩn (`error_code`) | Vị trí phát hiện | Điều kiện kích hoạt | Hành động bắt buộc |
|---|---|---|---|
| **`ERR_NONFINITE_WEIGHTS`** | `G3` / `G4` | Có ít nhất `1` giá trị `NaN`, `+Inf`, hoặc `-Inf` trong `state_dict` | Loại bỏ gói tin/client khỏi `S(t)`; không đưa vào `FedAvg`; ghi log cảnh báo số lượng phần tử lỗi. |
| **`ERR_STATE_DICT_KEY_MISMATCH`** | `G3` / `G4` | Thiếu, dư, hoặc sai thứ tự khóa `state_dict` so với `meta["state_dict_keys"]` | Từ chối ngay (`accepted=False`), yêu cầu đồng bộ phiên bản mã nguồn mô hình. |
| **`ERR_SHAPE_MISMATCH`** | `G3` / `G4` | Kích thước bất kỳ tensor tham số nào không khớp `meta["state_dict_shapes"]` | Từ chối ngay (`accepted=False`), kiểm tra lại `n_features` / `num_classes` / `model_id`. |
| **`ERR_DTYPE_NOT_FLOAT32`** | `G3` / `G4` | Tensor trọng số không có `dtype == float32` (vd `float64`, `float16`, `int64`) | Từ chối hoặc chặn trước gửi để tránh lệch bit `weights_sha256` và tràn độ chính xác. |
| **`ERR_SIGNATURE_MISMATCH`** | `G3` / `G4` | `model_signature`, `model_id` hoặc `model_version` không khớp phiên `task_id` | Ngắt kết nối client khỏi phiên hiện tại cho đến khi nâng đúng phiên bản mô hình. |
| **`ERR_INVALID_NUM_SAMPLES`** | `G4` | `num_samples` (`n_k`) `<= 0`, không phải `int` (vd `bool`, `float`, `None`), hoặc `NaN` | Loại bỏ bản cập nhật khỏi `S(t)` (`A3 fedavg_demo.py`); không chia trọng số. |
| **`ERR_STALE_OR_WRONG_ROUND`** | `G3` / `G4` | `package.round_id != current_round_id` (gói tin trễ từ vòng cũ hoặc giả mạo vòng tương lai) | Bỏ qua gói tin trễ (*drop stale update*); không trộn vào vòng hiện tại (`FedAvg` đồng bộ). |
| **`ERR_DUPLICATE_CLIENT_UPDATE`** | `G4` | Đã ghi nhận bản cập nhật cho `(task_id, round_id, client_id)` hoặc trùng `nonce` trong cùng vòng | Từ chối bản gửi lại; giữ kết quả kiểm định bản đầu hợp lệ hoặc gắn cờ cảnh báo kiểm tra trùng. |
| **`ERR_CLIENT_TIMEOUT`** | `G4` | Client không nộp gói trước hết hạn `round_timeout_s` | Đóng vòng với tập `S(t)` hiện có nếu `|S(t)| >= min_fit_clients`; ghi nhận `client_id` bị miss vòng. |
| **`ERR_HASH_MISMATCH`** | `G3` / `G5–G6` | `SHA-256(state_dict)` tính lại không khớp `global_model_hash` / `weights_sha256` | Hủy nạp trọng số (`G3`) hoặc đánh dấu `accepted=False` không tổng hợp (`G6`), ghi audit lỗi toàn vẹn. |
| **`ERR_EMPTY_ACCEPTED_SET`** | `Server FedAvg` | Sau lọc còn `|S(t)| == 0` | Giữ nguyên `W_t ← W_{t-1}`, đặt `round_failed = True`; dừng phiên nếu vượt `max_consecutive_failed_rounds`. |
