# SGOD-P1-W03-A3 · BÁO CÁO ĐỐI CHIẾU NHÃN, ĐẶC TẢ CHIA TẬP/CHỈ SỐ VÀ KHUNG ĐÁNH GIÁ GIAI ĐOẠN 2

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Tên đề tài chính thức** | Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán *(tên gọi nội bộ: SGOD FL-BC-IDS)* |
| **Đơn vị & Nhóm thực hiện** | Trường Đại học Giao thông Vận tải TP.HCM (UTH) – Khoa Công nghệ Thông tin – Nhóm 6 |
| **Mã nhiệm vụ & Giai đoạn** | `SGOD-P1-W03-A3` · Giai đoạn 1 – Tuần 3 (`30/11/2026 – 06/12/2026`, mốc khóa pipeline `04/12/2026`) |
| **Nội dung nhiệm vụ** | Đối chiếu nhãn, đồng bộ đặc tả chia tập/chỉ số đánh giá (`split/metrics spec`), kiểm toán artifact `A2` và chuẩn bị khung đánh giá (`evaluation framework`) cho Giai đoạn 2 |
| **Tác giả** | **Nguyễn Quốc Việt** *(Thành viên Nhóm A – Phụ trách vị trí A3: Đánh giá AI / FL)* |

---

## Tóm tắt Điều hành

Tiếp nối hồ sơ nền tảng của vị trí A3 trong Tuần 1 (`v1.1` về tổng hợp lý thuyết Học liên kết, `FedAvg` và hệ chỉ số phân loại), Tuần 2 (`v0.5` về giao thức chia tập phân tầng theo nhóm, phân hoạch nút khách và quy tắc đối chứng cơ bản trên cấu hình `0.1.0-mock`), đồng thời hợp nhất trọn vẹn các cơ chế cổng kiểm định nghiêm ngặt và kiểm toán artifact `.npz` từ bản nháp Tuần 3 `v0.1`, báo cáo và gói mã nguồn Tuần 3 phiên bản **`V1.1`** (`04/12/2026`) hoàn thiện bốn hạng mục cốt lõi trước khi bước sang huấn luyện thực nghiệm Giai đoạn 2:

1. **Đối chiếu hợp đồng nhãn liên nhóm và kiểm toán trực tiếp `16` mảng `.npz` của `A2 v2.1`:** Chuyển đổi cấu hình chuẩn của A3 (`configs/w03_a3/experiment_config.json`) sang kiến trúc **hai phiên bản (`Dual-Schema`)** lấy **`Schema 1.0.0` (`HCRL Car-Hacking`)** làm trục chính — đồng bộ tuyệt đối với `A2 v2.1`, `B1 Data Dictionary v1.0`, `B2` và `A4 V1.1`. Hỗ trợ song song bài toán **đa lớp `5` lớp (`normal=0, dos=1, fuzzy=2, gear=3, rpm=4`)** và **nhị phân `2` lớp (`normal=0, attack=1`)** với kiểm định thứ tự lớp tường minh (`class_order`), chặn xung đột nhãn (`reconcile_label_value()`), tách bạch báo cáo nhãn quan sát (`observed_flag`) với `988.871` bản ghi suy diễn (`inferred_from_source`), cùng kết quả kiểm toán trực tiếp `16/16` mảng `.npz` của `A2 v2.1` (`allow_pickle=False`, `results/w03_a3/a2_artifact_audit.json`).
2. **Đóng khoảng trống kỹ thuật Tuần 2 bằng triển khai thực tế `Purged Temporal Split`:** Khắc phục triệt để hai hạng mục `NOT_IMPLEMENTED` từ bản `A3 v0.5` bằng mô-đun `purged_temporal_split()` trong `training/w03_a3/data_split_protocol.py` (`70/15/15`, khoảng đệm `1%`, bảo toàn đơn điệu thời gian `max(Train) < min(Val) <= max(Val) < min(Test)`, kiểm định phủ cửa sổ `min_gap >= 1,0 s` và `0` trùng khóa `(source_file, source_line)`). Tích hợp tham số `shared_tail_policy ∈ {"exclude", "isolate", "keep"}` kèm **cảnh báo tự động `K2_WARNING`** dựa trên phát hiện định lượng của `B1 W03`.
3. **Hoàn thiện khung đánh giá Giai đoạn 2 kèm cổng bảo vệ đối chứng công bằng (`Phase2Evaluator` & `MetricsLogger`):** Xây dựng bộ khung thuần thư viện chuẩn **Python 3.10+** trong thư mục `training/w03_a3/` (tương thích `100%` kho chung `SGOD-Group6-IDS`, không xung đột `src/`), tích hợp đầy đủ cổng bắt buộc `checkpoint_frozen=True` cho tập `test`, chặn `origin="REAL"` trong Tuần 3, kiểm định so sánh công bằng `are_runs_comparable()` (khớp chính xác `class_order`, thứ tự `sample_ids`, `y_true` và `split_manifest_sha256` 64-hex), đối chứng **Tập trung (`B0`) so với Học liên kết (`B1`)**, **loại bỏ `CAN ID` (`23f` so với `22f`)**, tổng hợp đa hạt giống (`[42, 43, 44]`), tách 3 tầng độ trễ (`IDS` / `FL` / `Blockchain`) và xuất báo cáo `JSON` + `CSV` chuẩn `LF` kèm `SHA-256`.
4. **Kết quả kiểm thử xác minh độc lập và kỷ luật minh bạch:** Toàn bộ **`41/41` ca kiểm thử đơn vị** (`tests/w03_a3/test_w03_a3_evaluation.py`) đều **Đạt** trong dưới `0,15 s`; cả hai kịch bản chạy thử đều trả `Exit 0`, xác nhận `all_strictly_comparable = true` và gắn cờ tường minh `"is_mock_or_sample": true`. Các quyết định kiến trúc/khoa học còn mở (`D-01`, `D-02`, `DEC-002..008`) giữ nguyên trạng thái **Chờ phê duyệt** trình Giảng viên hướng dẫn (Mentor **ThS. Bùi Văn Thượng**) ngày `06/12/2026`.

---

## Chương 1. Mục tiêu, Kiến trúc Khung Đánh giá và Thống nhất Quy ước

### 1.1. Mục tiêu và vị trí của A3 trong mốc khóa Giai đoạn 1

Trong tiến trình Giai đoạn 1 (`30/11–06/12/2026`), vai trò của vị trí **A3 (Đánh giá AI / FL)** là bảo đảm rằng ngay khi Nhóm C khóa đường ống dữ liệu và bước sang huấn luyện mô hình ở Tuần 4–6, toàn bộ các thành viên đều sử dụng **cùng một hợp đồng nhãn, cùng một bộ chia tập không rò rỉ, cùng một hệ chỉ số định lượng và cùng một cổng kiểm định đối chứng công bằng**. Bốn mục tiêu cụ thể của gói `SGOD-P1-W03-A3 V1.1` gồm:

- **Đối chiếu nhãn liên nhóm và kiểm toán artifact A2:** Giải quyết dứt điểm sự lệch pha giữa bộ nhãn giả lập `6` lớp (`A3 W02 v0.5`) với bộ nhãn thật `5` lớp `HCRL Car-Hacking` (`A2 v2.1`, `B1 W03`, `B2`, `B3`, `C1`), đồng thời kiểm định cấu trúc trực tiếp `16` mảng `.npz` của `A2 v2.1`.
- **Đồng bộ và triển khai đặc tả chia tập (`Split Spec`):** Thực thi `Purged Temporal Split` (`70/15/15`, đệm `1%`, `shared_tail_policy = "exclude"` mặc định) nối liền với bước phân hoạch nút khách FL trên riêng tập Huấn luyện (`Train-only`).
- **Chuẩn hóa đặc tả chỉ số (`Metrics Spec`):** Mở rộng hệ chỉ số Tuần 2 với tỷ lệ bỏ sót tấn công từng lớp (`FNR = 1 − Recall`), tách báo cáo nguồn gốc nhãn (`observed` so với `inferred`), kiểm định độ phủ lớp tối thiểu, tổng hợp đa hạt giống (`mean ± std`) và tách bạch 3 thành phần độ trễ.
- **Xây dựng khung đánh giá tái lập có cổng bảo vệ cho Giai đoạn 2:** Cung cấp bộ công cụ `Phase2Evaluator` và `MetricsLogger` kèm các chốt bảo vệ (`checkpoint_frozen`, `are_runs_comparable()`, `origin` guard) với `41/41` ca kiểm thử đơn vị xác minh.

### 1.2. Kiến trúc tổng thể khung đánh giá A3 (Hình 1.1)

![Khung đối chiếu nhãn, chia tập và đánh giá AI/FL Giai đoạn 2 SGOD A3 V1.1](../../../docs/w03_a3/SGOD_A3_W03_Eval_Framework_V1.1.png)

*Hình 1.1: Sơ đồ ba giai đoạn vận hành của khung đánh giá `SGOD-P1-W03-A3 V1.1`, nối liền Hợp đồng nhãn, `Schema 1.0.0` & kiểm toán `A2 NPZ` (`[1]–[3]`), Giao thức `Purged Temporal Split` & phân hoạch FL (`[4]–[6]`) và Khung đánh giá Giai đoạn 2 kèm cổng bảo vệ đối chứng (`[7]–[9]`).*

### 1.3. Quy ước trạng thái báo cáo thống nhất

Nhằm bảo đảm tính nhất quán với hồ sơ kiến trúc `A1 V2.2`, đặc tả đầu vào `A2 v2.1` và báo cáo kiểm soát rủi ro `A4 V1.1`, tài liệu sử dụng thống nhất hệ trạng thái tiếng Việt rõ nghĩa:

- **Đã xác minh:** Đã triển khai trong mã nguồn và kiểm chứng bằng ca kiểm thử tự động đạt `100%` trong phạm vi Giai đoạn 1.
- **Đạt một phần:** Đã xác minh trên mẫu chuẩn hoặc dữ liệu tổng hợp, còn chờ thực thi trên toàn bộ `17,55` triệu dòng HCRL thật sau khi khóa pipeline.
- **Đã kiểm soát:** Rủi ro đặc thù đã có cơ chế thiết kế/cảnh báo tự động giảm thiểu, tiếp tục theo dõi ở Giai đoạn 2–3.
- **Cần xử lý:** Điểm lệch giao diện giữa các phân hệ đã xác nhận cần đồng bộ ở mốc khóa pipeline.
- **Chưa thực hiện:** Hạng mục thuộc lộ trình Giai đoạn 2–3 (huấn luyện mô hình thật và thực nghiệm Blockchain).
- **Chờ phê duyệt:** Quyết định khoa học hoặc kiến trúc đang trình Giảng viên hướng dẫn (Mentor) chốt ngày `06/12/2026`.

---

## Chương 2. Đối chiếu Hợp đồng Nhãn và Lược đồ Đặc trưng Liên nhóm

### 2.1. Bảng đối chiếu nhãn toàn dự án (`A2`, `B1`, `B2`, `B3`, `C1`, `C2`, `A3`)

Trong Tuần 2, cấu hình `A3 v0.5` chỉ định nghĩa tập nhãn giả lập `6` lớp theo kịch bản `0.1.0-mock` (`Benign`, `DoS`, `Spoofing-GAS`, `Spoofing-RPM`, `Spoofing-SPEED`, `Spoofing-STEERING_WHEEL`). Đối chiếu trực tiếp với các gói bàn giao Tuần 3 (`A2 v2.1`, `B1 Data Dictionary v1.0`, `B2`, `B3`, `C1`) cho thấy toàn bộ chuỗi dữ liệu thực nghiệm đang thống nhất trên bộ **`HCRL Car-Hacking`** [6] gồm **`5` lớp chuẩn**. Bảng dưới đây hợp nhất ánh xạ nhãn chính thức trong `configs/w03_a3/experiment_config.json`:

| Tên lớp chuẩn (`attack_type`) | Chỉ số Đa lớp (`C = 5`) | Chỉ số Nhị phân (`C = 2`) | Cờ gốc (`flag_raw`) | Nguồn gốc nhãn (`label_provenance`) | Khối lượng đo được trên HCRL (`B1 W03`) |
|---|---:|---:|---|---|---:|
| `normal` | `0` | `0` | `R` *(4 CSV)* | `observed_flag` / `observed` | `14.237.958` dòng *(trước loại đuôi)* |
| `normal` *(tệp TXT)* | `0` | `0` | *(trống / `""`)* | `inferred_from_source` / `inferred` | `988.871` dòng *(suy ra từ tên tệp)* |
| `dos` | `1` | `1` | `T` | `observed_flag` / `observed` | `587.521` dòng (`100%` mã `CAN ID = 0000`) |
| `fuzzy` | `2` | `1` | `T` | `observed_flag` / `observed` | `491.847` dòng (`2.048` mã `CAN ID`) |
| `gear` | `3` | `1` | `T` | `observed_flag` / `observed` | `597.252` dòng (`043f` chiếm ưu thế) |
| `rpm` | `4` | `1` | `T` | `observed_flag` / `observed` | `654.897` dòng (`0316` chiếm ưu thế) |

### 2.2. Bốn quy tắc kiểm soát nhãn bắt buộc trong `training/w03_a3/config_loader.py`

1. **Cấm chuyển đổi ngầm và bắt buộc thứ tự lớp tường minh (`class_order`):** Hàm `reconcile_label_value()` yêu cầu mọi chuỗi `attack_type` phải thuộc đúng tập `{"normal", "dos", "fuzzy", "gear", "rpm"}`; nếu phát hiện nhãn ngoài danh sách hoặc mâu thuẫn giữa `attack_type` với `raw_label`, hệ thống ném ngay ngoại lệ `ValueError`. Đồng thời, `Phase2Evaluator` cấm suy luận số lớp `C` từ `max(y)` và yêu cầu `class_order` (khi khai báo) phải khớp chính xác thứ tự chuẩn.
2. **Chấp nhận song song cả hai biến thể enum `label_provenance` (`SC-02`):** Do `B1/B3/C1` đang xuất `observed_flag`/`inferred_from_source` còn `B2 pipeline.py` xuất `observed`/`inferred` (chờ chốt `DEC-005`), bộ đánh giá `A3 V1.1` chuẩn hóa nhận cả hai cặp giá trị hợp lệ và luôn từ chối mọi chuỗi provenance không xác định.
3. **Tách báo cáo nhãn quan sát và nhãn suy diễn (`B1 K4` / `A4 DQ-07`):** Vì `988.871` bản ghi trong `normal_run_data.txt` không có cờ `R/T` trực tiếp và nằm cách phiên thu CSV khoảng `10,65` ngày, hàm `compute_provenance_stratified_metrics()` bắt buộc báo cáo tách riêng ba tầng: (i) tổng hợp toàn tập, (ii) chỉ trên nhóm `observed` (`Macro-F1` và `Recall` từng lớp tấn công), và (iii) tỷ lệ báo động giả `inferred_normal_fpr` riêng trên `normal_run_data.txt` (cấm chứa nhãn tấn công `1` trong tệp TXT).
4. **Cầu nối so sánh công bằng Đa lớp ↔ Nhị phân:** Duy trì nguyên tắc từ `A3 v0.5` và `A2 v2.1`: mọi mô hình đa lớp (`C = 5`) khi đối sánh với mô hình nhị phân (`C = 2`) trên cùng tập kiểm thử đều quy đổi xác suất tấn công theo công thức `P(Attack) = 1 − P(Benign)` với `benign_class = 0`, chỉ chấp nhận xác suất đã chuẩn hóa (`sum ≈ 1`, không tự áp `softmax` lên logits).

### 2.3. Đối chiếu 4 hồ sơ đặc trưng và danh sách 12 cột cấm rò rỉ

Cấu hình `configs/w03_a3/experiment_config.json` được đồng bộ chính xác từng tên cột và thứ tự với `P1-W3-A2/src/feature_config.py` (`v1.1.1-sanity`):

| Mã hồ sơ (`profile`) | Phiên bản Schema | Số chiều `d` | Vai trò đánh giá Giai đoạn 2 | Trạng thái |
|---|---:|---:|---|---|
| `hcrl_frame_18` | `1.0.0` | `18` | Hồ sơ khung CAN nền (`can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7`), tương thích ngay với `P1-W3-C1` và mẫu `A4`. | **Đã xác minh** *(hợp đồng mặc định hiện hành; chọn hồ sơ huấn luyện chính theo `DEC-007`)* |
| `b2_baseline_a_23` | `1.0.0` | `23` | Hồ sơ đầy đủ gồm `18` đặc trưng khung + `5` đặc trưng thời gian nhân quả (`IAT`, tần suất `1 s`, rolling mean/std IAT, byte đổi). | **Chờ phê duyệt** (`DEC-007`) |
| `b2_baseline_b_22` | `1.0.0` | `22` | **Hồ sơ đối chứng loại bỏ `CAN ID` (`no_can_id`):** Bỏ `can_id_int` nhằm kiểm chứng mức độ phụ thuộc đường tắt theo mã định danh (`B1 K3`, `A4 SEC-02`). | **Chờ phê duyệt** (`DEC-007`) |
| `mock_10` | `0.1.0-mock` | `10` | Lưu giữ tương thích ngược cho kịch bản kiểm thử giả lập `6` lớp từ Tuần 1–2. | **Đã kiểm soát** *(Legacy)* |

Toàn bộ **12 cột siêu dữ liệu/nhãn cấm rò rỉ** (`timestamp`, `record_id`, `source_node`, `flag_raw`, `label`, `attack_type`, `source_file`, `source_line`, `label_provenance`, `segment_id`, `split`, `is_shared_tail`) đều bị `load_experiment_config()` kiểm tra chặn tuyệt đối khỏi mọi danh sách `feature_order`.

---

## Chương 3. Đặc tả Chia tập Thời gian Có Đệm và Phân hoạch Học Liên kết

### 3.1. Triển khai `Purged Temporal Split` và bằng chứng định lượng cho chính sách Đoạn đuôi (`DEC-002`)

Bản `A3 v0.5` (Tuần 2) trước đây ghi nhận hai giới hạn mở là `temporal_split_status = "NOT_IMPLEMENTED"` và `purge_gap_status = "NOT_IMPLEMENTED"`. Trong Tuần 3, `training/w03_a3/data_split_protocol.py` đã triển khai hoàn chỉnh hàm `purged_temporal_split()` bám sát đặc tả của `A2 v2.1` và `B2 W03`:

- **Chia tập theo từng nguồn (`source_file`) theo mốc thời gian thực:** Với khoảng thời gian hoạt động `ΔT = t_max − t_min` của từng tệp nguồn, hai mốc cắt lý thuyết là `t_cut1 = t_min + 0,70 × ΔT` và `t_cut2 = t_min + 0,85 × ΔT`, cùng nửa khoảng đệm thanh lọc `h = 0,5 × gap_frac × ΔT` (mặc định `gap_frac = 0,01`, tức `1%`). Mọi bản ghi nằm trong hai vùng `[t_cut1 − h, t_cut1 + h]` và `[t_cut2 − h, t_cut2 + h]` được gán vào nhóm `purged` và loại bỏ hoàn toàn khỏi tập Huấn luyện, Kiểm định và Kiểm thử.
- **Bốn bất biến kiểm toán tự động sau khi chia tập:** (1) Bảo toàn thứ tự đơn điệu nghiêm ngặt `max_ts(Train) < min_ts(Val) <= max_ts(Val) < min_ts(Test)` trên mọi tệp nguồn; (2) Kiểm định độ rộng khoảng đệm thực tế `min(gap_train_val, gap_val_test) >= 1,0 s` (ngăn rò rỉ cửa sổ thời gian/chuỗi 3D `INP-05`); (3) Xác nhận `0` bản ghi trùng khóa định danh `(source_file, source_line)` giữa ba tập; và (4) Kiểm tra số mẫu tấn công thực tế trên tập Kiểm thử.
- **Tích hợp cảnh báo tự động `K2` đối với `shared_tail_policy = "keep"`:** Theo kết quả mô phỏng trên timestamp thật của `B1 W03` (`data_dictionary_v1.md` Mục 6.3), bốn tệp CSV HCRL đều có đoạn đuôi bình thường trùng lặp `891.068` dòng sau khoảng trống dài từ `22,36 s` đến `7.744,93 s`. Nếu giữ đoạn đuôi (`keep`) khi chia theo thời gian, mốc cắt rơi đúng vào khoảng trống khiến **tập Test chứa `0,00%` tấn công trên cả 4 tệp CSV** và **tập Val có `0` dòng ở `Fuzzy`, `gear`, `RPM`**. Ngược lại, khi dùng chính sách loại bỏ (`exclude` — mặc định của `A2`, `B2` và `A3 V1.1`), tỷ lệ tấn công được giữ cân bằng `13,22%–21,81%` trên cả Train, Val và Test. Do đó, `purged_temporal_split()` tự động phát cảnh báo `K2_WARNING` bất cứ khi nào tham số `keep` được gọi.

| Chính sách đoạn đuôi | Tổng mẫu sạch (`4 CSV + TXT`) | Hành vi khi chia thời gian `70/15/15` (`B1 W03` đo trên timestamp thật) | Trạng thái trong `A3 V1.1` |
|---|---:|---|---|
| **`exclude`** *(khuyến nghị mặc định)* | `13.994.074` | Train `16,98–21,81%`, Val `13,22–21,64%`, Test `15,29–18,18%` tấn công; bảo toàn thứ tự thời gian. | **Đã xác minh** *(mặc định, chờ chốt `DEC-002`)* |
| **`isolate`** *(tùy chọn đánh giá riêng)* | `13.994.074` + khối riêng | Tách toàn bộ đoạn đuôi vào ngăn `shared_tail_isolated` để kiểm chứng `FPR` độc lập, không đưa vào Train/Val/Test. | **Đã xác minh** |
| **`keep`** *(cấu hình không hợp lệ cho temporal split)* | `17.558.346` | **Test `0,00%` tấn công ở cả 4 CSV; Val rỗng ở 3/4 CSV**; đồng thời gây lặp `4×` đoạn đuôi. | **Đã kiểm soát** *(phát `K2_WARNING`)* |

### 3.2. Quy tắc phân hoạch nút khách Học liên kết (Train-Only) và kiểm soát rò rỉ

Nhằm khắc phục giới hạn dữ liệu đơn xe (`PRV-02` từ `A4 V1.1` và `partition_readiness_checklist.md` từ `B3 W03`), quy trình phân hoạch FL trong `A3 V1.1` áp đặt bốn quy tắc cứng:

1. **Nguyên tắc `Split-First`:** Luôn thực hiện `purged_temporal_split()` để cố định tập `Val` và `Test` toàn cục **trước**, sau đó **chỉ phân hoạch tập `Train`** cho `K` nút khách (`K = 5` mặc định, tùy chọn `K = 3` chờ `DEC-004`). Tuyệt đối `0%` chồng lấn giữa dữ liệu bất kỳ nút khách nào với tập `Test` toàn cục.
2. **Đơn vị phân hoạch theo khối liên tục (contiguous blocks):** Không chia ngẫu nhiên từng khung đơn lẻ nhằm tránh hai khung kế tiếp nhau cách vài mili-giây rơi vào hai nút khách khác nhau. Tập `Train` được gom thành các khối liên tục theo nguồn trước khi phân bổ qua `allocate_clients()` với ba chế độ: **`iid`**, **`non_iid_shard`**, và **`non_iid_dirichlet` (`α = 0,5`)**.
3. **Bảo toàn số mẫu thực `n_k` của `FedAvg`:** Tuân thủ chính sách `weighted_loss_preserve_raw_nk`: xử lý mất cân bằng lớp (`5,0:1` sau loại đoạn đuôi đến `6,5:1` trên tập thô) bằng trọng số hàm mất mát (`class-weighted cross-entropy`) thay vì `oversampling/SMOTE` cục bộ, giữ nguyên đúng trọng số đóng góp thực `n_k` của từng nút khách trong công thức tổng hợp `FedAvg` [5].
4. **Chiến lược chuẩn hóa đặc trưng trong FL Non-IID (`OPEN`):** Giữ nguyên trạng thái mở chờ `A1/A2/A3` thống nhất trước vòng FL đầu tiên giữa ba phương án: (i) *Fixed Protocol Scaling* (`can_id/2047`, `dlc/8`, `data_i/255` — bất biến giữa các nút khách, không rò thống kê, khuyến nghị ưu tiên cho hồ sơ `hcrl_frame_18`); (ii) *Centralized Train StandardScaler* (cho đối chứng tập trung `B0`); và (iii) *Federated Mean/Var* (tổng hợp thống kê bậc 1–2 toàn cục cho 5 đặc trưng thời gian của hồ sơ `22/23` chiều).

---

## Chương 4. Đặc tả Hệ Chỉ số Đánh giá và Ma trận Đối chứng Giai đoạn 2

### 4.1. Bộ chỉ số định lượng chuẩn hóa (`training/w03_a3/evaluation_metrics.py`)

Do tỷ lệ mẫu tấn công thực tế chỉ chiếm `13,28%` trên toàn bộ dữ liệu thô (`2.331.517 / 17.558.346`) và `16,66%` sau khi loại đoạn đuôi trùng lặp (`2.331.517 / 13.994.074`), chỉ số `Accuracy` tổng thể không đủ phản ánh năng lực phát hiện xâm nhập. Bảng sau quy định đầy đủ 9 nhóm chỉ số bắt buộc trong Giai đoạn 2–3:

| Nhóm chỉ số | Ký hiệu / Tên trường JSON | Quy tắc tính & Xử lý biên | Vai trò trong đánh giá SGOD |
|---|---|---|---|
| **Phân loại đa lớp cốt lõi** | `macro_f1`, `weighted_f1`, `accuracy` | `Macro-F1` trả `None` nếu tập kiểm thử thiếu bất kỳ lớp thật nào (`macro_comparable = false`), cấm chọn checkpoint thiếu lớp. | Chỉ số chính lựa chọn checkpoint (`max Macro-F1`, hòa xét `min val_loss`). |
| **Chi tiết từng loại tấn công** | `per_class[c].{precision, recall, fnr, f1, support}` | `FNR = 1 − Recall` đo trực tiếp tỷ lệ bỏ lọt từng loại tấn công (`dos`, `fuzzy`, `gear`, `rpm`); mẫu số `0` trả `None`. | Phát hiện mô hình yếu trên từng tấn công cụ thể (đặc biệt `Fuzzy` đa ID). |
| **An toàn vận hành xe** | `benign_fpr` | Tỷ lệ khung bình thường (`y = 0`) bị cảnh báo nhầm thành bất kỳ lớp tấn công nào (`y_pred != 0`). | Tránh làm gián đoạn hệ thống điều khiển xe do báo động giả (`REQ-01`). |
| **Độc lập ngưỡng quyết định** | `attack_roc_auc`, `attack_average_precision` | Tính trên bài toán nhị phân bằng quy đổi `P(Attack) = 1 − P(Benign)`; dùng `Average Precision` bậc thang chính xác. | So sánh công bằng giữa mô hình nhị phân và đa lớp trên dữ liệu mất cân bằng. |
| **Tách nguồn gốc nhãn** | `observed_only`, `inferred_normal_only` | Báo cáo riêng nhóm cờ quan sát `R/T` và tỷ lệ `inferred_normal_fpr` trên `normal_run_data.txt`. | Tuân thủ `B1 K4` & `A4 DQ-07`, không trộn nhãn suy diễn vào `Recall` tấn công. |
| **Kiểm định độ phủ lớp** | `check_split_attack_coverage()` | Cảnh báo `coverage_sufficient = false` nếu bất kỳ lớp tấn công nào thấp hơn ngưỡng mẫu tối thiểu. | Ngăn kết luận thống kê sai lệch trên lát cắt thử nghiệm quá nhỏ (`A4 DQ-06`). |
| **Độ ổn định đa hạt giống** | `aggregate_multi_seed_metrics()` | Tính `mean`, `std`, `min`, `max` qua tối thiểu `3` hạt giống cố định `[42, 43, 44]`. | Bảo đảm kết quả khoa học có tính lặp lại, tránh sai lệch ngẫu nhiên từ một lần khởi tạo đơn lẻ. |
| **Phân tách độ trễ hệ thống** | `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms` | Báo cáo tách biệt `mean_ms`, `p95_ms`, `max_ms` cho từng tầng xử lý (`summarize_separated_latency()`). | Tránh nhầm lẫn thời gian xác nhận giao dịch Blockchain với độ trễ suy luận IDS thời gian thực (`A4 P5`). |
| **Ma trận nhầm lẫn** | `matrix` (`C × C`) | Ma trận nguyên chính xác bảo toàn tổng mẫu `sum(matrix) == N`. | Đầu vào vẽ biểu đồ nhiệt (Heatmap) chuẩn hóa cho báo cáo Giai đoạn 2–3. |

### 4.2. Ma trận thực nghiệm đối chứng bắt buộc cho Giai đoạn 2–3

Khung `Phase2Evaluator` được thiết kế xoay quanh **ba trục đối chứng khoa học** nhằm trả lời trực tiếp các câu hỏi nghiên cứu của đề tài `SGOD FL-BC-IDS` [1]–[4]:

| Trục đối chứng | Cấu hình đối chiếu | Biến số thay đổi | Biến số cố định bắt buộc | Mục tiêu khoa học |
|---|---|---|---|---|
| **Trục 1 — Tập trung so với Học liên kết** | `B0 (CFG-0 Tập trung)`, `B1 (FL IID)` và `B1 (FL Non-IID α = 0,5)` | Chế độ huấn luyện và phân bố dữ liệu giữa `K = 5` nút khách | Cùng tập `Test` khóa cứng, cùng kiến trúc mô hình, cùng 3 hạt giống `[42, 43, 44]` | Định lượng mức đánh đổi `ΔMacro-F1` và `ΔBenign FPR` khi chuyển từ tập trung sang FL bảo vệ quyền riêng tư. |
| **Trục 2 — Đối chứng đường tắt `CAN ID` (`Ablation`)** | `b2_baseline_a_23` (có `can_id_int`) so với `b2_baseline_b_22` (loại `can_id_int`) | Có / không đưa đặc trưng `can_id_int` vào ma trận `X` | Cùng bộ chia tập, cùng siêu tham số và cùng lịch huấn luyện | Đo thực chất năng lực học hành vi payload/thời gian khi loại bỏ yếu tố đường tắt `CAN ID` (`B1 K3`, `A4 SEC-02`). |
| **Trục 3 — Tích hợp An ninh và Blockchain (Giai đoạn 3)** | `CFG-A (FL thuần)`, `CFG-B (FL + Blockchain SHA-256)` và `CFG-C (FL + BC + Lớp 2 D-06)` | Bật/tắt đối chiếu `SHA-256` On-chain và bộ lọc Lớp 2 (`Krum` [8] / `Median`) dưới tấn công `SEC-03..07` | Cùng tập `Test`, cùng tỷ lệ nút độc hại `1/5` (`20%`) | Chứng minh tách bạch hiệu quả chống sửa đổi đường truyền (`Lớp 1`) và chống đầu độc mô hình (`Lớp 2`) cùng chi phí độ trễ tách lớp. |

---

## Chương 5. Thiết kế Khung Đánh giá, Kiểm toán Artifact A2 và Kết quả Kiểm thử

### 5.1. Kiến trúc mô-đun và các cổng bảo vệ đối chứng (`training/w03_a3/`)

Để bảo đảm hợp nhất an toàn vào kho GitHub nhóm (`Toann06/SGOD-Group6-IDS`) mà **không gây xung đột không gian tên** với `src/preprocessing/` (`B2`), `src/data_validation/` (`C3`) hay `src/a2_input_spec/` (`A2`), toàn bộ mã nguồn đánh giá của A3 được tổ chức gọn vào thư mục `training/w03_a3/` (đúng chức năng quy định của khung `C4`), hoàn toàn dùng **thư viện chuẩn Python 3.10+** (0 thư viện ngoài):

| Tệp / Mô-đun | Vai trò kỹ thuật | Kết quả kiểm định thực thi (`04/12/2026`) |
|---|---|---|
| `configs/w03_a3/experiment_config.json` | Hợp đồng cấu hình trung tâm Dual-Schema (`1.0.0` + `0.1.0-mock`), `4` hồ sơ đặc trưng, `12` cột cấm rò rỉ, `Purged Temporal Split` và `3` hạt giống cố định. | **Đã xác minh** (`load_experiment_config()` đạt `6/6` ca kiểm thử). |
| `training/w03_a3/config_loader.py` | Kiểm định cấu hình, chống lệch thứ tự cột so với `A2 v2.1` và ánh xạ nhãn nghiêm ngặt `reconcile_label_value()`. | **Đã xác minh** (chặn nhãn lạ, chặn mâu thuẫn `attack_type`/`label`). |
| `training/w03_a3/data_split_protocol.py` | Triển khai `purged_temporal_split()` (`exclude`/`isolate`/`keep` + cảnh báo `K2`), `stratified_group_split()` và `allocate_clients()` (`IID`/`Shard`/`Dirichlet`). | **Đã xác minh** (`9/9` ca kiểm thử Đạt; xuất `purged_split_manifest_mock.json`). |
| `training/w03_a3/evaluation_metrics.py` | Tính ma trận nhầm lẫn, `Macro-F1`, `Benign FPR`, `FNR`, `ROC-AUC`, `AP`, phân tầng `observed` so với `inferred`, kiểm độ phủ lớp và tổng hợp đa hạt giống. | **Đã xác minh** (`8/8` ca kiểm thử Đạt). |
| `training/w03_a3/fedavg_demo.py` | Tổng hợp `FedAvg` bảo toàn `n_k` (loại update `NaN/Inf`/bị từ chối), chọn checkpoint và thống kê tách 3 độ trễ (`ms`). | **Đã xác minh** (`5/5` ca kiểm thử Đạt). |
| `training/w03_a3/phase2_evaluator.py` | Khung `Phase2Evaluator` & `MetricsLogger` tích hợp cổng `checkpoint_frozen=True` cho `test`, chặn `origin="REAL"` trong Tuần 3, kiểm định đối chứng công bằng `are_runs_comparable()` (`sample_ids` + `split_manifest_sha256` 64-hex), so sánh `B0` so với `B1` và `23f` so với `22f`, xuất `JSON` + `CSV` chuẩn `LF` kèm `SHA-256`. | **Đã xác minh** (`13/13` ca kiểm thử Đạt gồm `10` ca cổng bảo vệ & audit A2; xuất `phase2_eval_smoke_report.json` & `comparison_table_mock.csv`). |

Bốn cơ chế cổng bảo vệ hợp nhất từ vòng rà soát `A3 v0.1` trong `Phase2Evaluator` bảo đảm kỷ luật thực nghiệm chặt chẽ trước khi chạy Giai đoạn 2: (1) **Cổng `checkpoint_frozen=True`** bắt buộc khai báo đã chốt checkpoint trước khi cho phép đánh giá trên tập `split="test"` nhằm ngăn rò rỉ lựa chọn mô hình (*test-set peeking*); (2) **Chốt chặn `origin="REAL"`** mặc định chặn đầu vào dữ liệu thật trong Tuần 3 cho tới khi kích hoạt tường minh (`allow_real_in_w03=True`) ở Giai đoạn 2; (3) **Kiểm định `sample_ids` & `split_manifest_sha256`** chặn ID trùng/rỗng và xác thực định dạng mã băm 64 ký tự thập lục phân chữ thường; và (4) **Hàm `are_runs_comparable()`** xác minh hai cấu hình đối chứng dùng đúng cùng `task_mode`, `class_order`, `origin`, `split`, đúng thứ tự từng `sample_id`, cùng `y_true` và cùng `split_manifest_sha256`. Lưu ý rằng trong Tuần 3, `checkpoint_frozen` là chốt khai báo và `split_manifest_sha256` được kiểm định định dạng/đối khớp chéo giữa các lần chạy; cơ chế xác thực mật mã đầu-cuối sẽ kích hoạt cùng đường ống khóa ở Giai đoạn 2.

### 5.2. Kiểm toán cấu trúc trực tiếp 16 mảng `.npz` của `A2 v2.1`

Bên cạnh đối chiếu tài liệu, A3 đã thực hiện kiểm toán đọc-chỉ độc lập (`allow_pickle=False`, không phát sinh phụ thuộc NumPy cho lõi `training/w03_a3/`) trên toàn bộ **3 tệp `.npz` (`16` mảng tensor)** trong gói `P1-W3-A2/artifacts/sanity_check_v1.1/` (`results/w03_a3/a2_artifact_audit.json`):

| Tệp artifact NPZ (`A2 v2.1`) | Số mảng | Hình dạng & Kiểu dữ liệu xác minh | Ghi nhận đối chiếu phục vụ A3 |
|---|---:|---|---|
| `b1_fixture_12rows_hcrl_frame_18_tensors.npz` | `2` | `X_frame_18 (12, 18) float32`; `y_binary (12,) int64` | Nhãn `[0, 1]`, `100%` hữu hạn, khớp metadata; tương thích `hcrl_frame_18` (`Schema 1.0.0`). |
| `mock_0_1_0_multiclass_tensors.npz` | `6` | `X_train (415, 10)`, `X_val (89, 10)`, `X_test (90, 10) float32` | Đủ 6 lớp giả lập `[0..5]` ở cả 3 tập, `100%` hữu hạn, khớp metadata (`0.1.0-mock`). |
| `schema_v1_synthetic_b2_baseline_b_22_tensors.npz` | `8` | `X_train (75, 22)`, `X_val (15, 22)`, `X_test (18, 22)`, `X_seq_3d (66, 4, 22) float32` | `100%` hữu hạn, khớp metadata; **phát hiện `y_val` và `y_test` tổng hợp chỉ chứa duy nhất lớp `[0]`** — chứng minh trực tiếp tầm quan trọng của cơ chế trả `Macro-F1 = None` và cảnh báo độ phủ lớp trong `A3 V1.1`. |

### 5.3. Bằng chứng chạy kiểm thử tự động và chạy thử khung đánh giá (Mock/Sample)

- **Bộ kiểm thử đơn vị (`tests/w03_a3/test_w03_a3_evaluation.py`):** Chạy thực tế bằng lệnh `python -B -m unittest discover -s tests/w03_a3 -v` trên Python `3.13`, đạt **`41/41` ca kiểm thử Đạt trong dưới `0,15 s`** (`0` lỗi, `0` bỏ qua; nhật ký lưu tại `results/w03_a3/test_results.txt`).
- **Kiểm chứng thực thi `purged_temporal_split()` (`results/w03_a3/purged_split_manifest_mock.json`):** Trên dòng dữ liệu tổng hợp 4 nguồn kiểu HCRL (`800` dòng trước khoảng trống + `160` dòng đoạn đuôi trùng sau khoảng trống `600 s`), chế độ `exclude` loại chính xác `160` dòng đoạn đuôi, giữ `observation_overlap_count = 0`, `all_sources_temporal_order_ok = true`, `all_sources_purge_covers_window = true`, và mọi tập Test đều có tấn công. Ngược lại, chế độ `keep` kích hoạt đúng `K2_WARNING` và tái hiện chính xác hiện tượng `test_attack_total = 0` như phát hiện `K2` của `B1 W03`.
- **Kiểm chứng thực thi `Phase2Evaluator` (`results/w03_a3/phase2_eval_smoke_report.json` & `comparison_table_mock.csv`):** Đánh giá thử nghiệm 3 cấu hình giả lập (`MOCK_B0_23F_S42`, `MOCK_B0_22F_S42`, `MOCK_B1_FL_NONIID_22F_S42`) trên cùng bộ `12` mẫu có `sample_ids` định danh (`SGOD_SMOKE_001..012`), cùng `split_manifest_sha256` và phân tách `inferred_from_source` / `observed_flag`; xác nhận `all_strictly_comparable = true` trên cả 2 cặp đối chứng (`CAN_ID_SHORTCUT_ABLATION` và `CENTRALIZED_VS_FL_NON_IID`), xuất tệp chuẩn `LF` không BOM kèm mã băm `SHA-256`. Toàn bộ kết quả chạy thử đều gắn cờ `"is_mock_or_sample": true` và **không được hiểu là kết quả huấn luyện mô hình IDS thật**.

---

## Chương 6. Khối Phụ thuộc Liên nhóm, Quyết định Còn Mở và Lộ trình Giai đoạn 2

### 6.1. Bảng các hạng mục đang chờ phê duyệt và phụ thuộc trước Tuần 4

| Mã / Hạng mục | Nội dung cần chốt hoặc bàn giao | Đơn vị quyết định / Phụ trách | Trạng thái hiện tại |
|---|---|---|---|
| **D-01** | Phê duyệt bộ dữ liệu chính (`HCRL Car-Hacking` [6]), bộ dự phòng đa xe (`can-train-and-test` [7]) và xác nhận phạm vi sử dụng học thuật bằng văn bản | Mentor (`06/12`) | **Chờ phê duyệt** |
| **D-02** | Chốt kiến trúc mô hình IDS chính thức (`MLP Baseline`, `1D-CNN` hay `LSTM`) để nối vào `Phase2Evaluator` | `A1`, `A2`, Mentor | **Chờ phê duyệt** |
| **DEC-002 / D3** | Chốt chính sách xử lý đoạn đuôi `891.068 × 4` dòng (khuyến nghị `exclude` dựa trên bằng chứng `B1 K2`) | Mentor, `A2`, `A3`, Nhóm B | **Chờ phê duyệt** |
| **DEC-003 / D4** | Chốt bài toán chính Đa lớp `5` lớp + Nhị phân đối chứng | Mentor, `A2`, `A3` | **Chờ phê duyệt** |
| **DEC-004 & DEC-008** | Chốt phương án chia nút khách FL (`K = 3..5`, `Dirichlet α = 0,5`) trên tập đơn xe và tỷ lệ `70/15/15` + đệm `1%` | Mentor, `A2`, `A3`, `B3`, Nhóm C | **Chờ phê duyệt** |
| **DEC-005** | Thống nhất tên giá trị chuẩn của cột `label_provenance` (`observed_flag`/`inferred_from_source` hay `observed`/`inferred`); `A3 V1.1` hiện chấp nhận song song cả hai biến thể | `A2`, `A3`, `B1`, `B2`, `C1` | **Cần xử lý** |
| **DEC-007 & Scaling FL** | Chốt hồ sơ đặc trưng chính (`hcrl_frame_18` so với `23f/22f`) và chiến lược chuẩn hóa FL Non-IID | `A1`, `A2`, `A3`, `B2` | **Cần xử lý** |
| **Full HCRL Pipeline Export** | Nhận đầu ra khóa toàn tập `13,99M` bản ghi sạch từ `C1 → C2` kèm `source_line` và `label_provenance` | Nhóm C (`C1`, `C2`, `C4`) | **Cần xử lý** |

### 6.2. Kế hoạch kích hoạt trực tiếp ở Tuần 4 (Đầu Giai đoạn 2)

Ngay sau khi phiên nghiệm thu Giai đoạn 1 (`06/12/2026`) phê duyệt các quyết định mở ở Mục 6.1 và Nhóm C cung cấp tệp dữ liệu đã khóa:

1. **Bước 1 — Chốt `experiment_config.json` bản chính thức (`v1.0-locked`):** Cập nhật các trường đã được Mentor phê duyệt (`dataset`, `model`, `task_mode`, `active_feature_profile`, `scaling_policy`) và khóa mã băm cấu hình.
2. **Bước 2 — Gắn `Phase2Evaluator` vào vòng lặp huấn luyện `A2` / `C2`:** Gọi trực tiếp `evaluate_run()` sau mỗi vòng `FedAvg` trên `split="validation"`, chỉ mở `split="test"` khi `checkpoint_frozen=True` và mở `origin="REAL"` (`allow_real_in_w03=True`, `is_mock_or_sample=False`) khi chạy trên dữ liệu HCRL thật, đồng thời bật `require_comparable=True` cho mọi bảng đối chứng.
3. **Bước 3 — Sinh bảng kết quả `v1` và bộ đồ thị chuẩn IEEE (`Matplotlib`/`Seaborn`):** Xuất ma trận nhầm lẫn chuẩn hóa, đường cong hội tụ `Macro-F1`/`Val-Loss` theo vòng FL, biểu đồ cột so sánh `Baseline-A (23f)` với `Baseline-B (22f)` và biểu đồ phân tách độ trễ 3 tầng.

---

## Chương 7. Kết luận

Trong Tuần 3, vị trí **A3 (Nguyễn Quốc Việt)** đã hoàn tất đầy đủ gói `SGOD-P1-W03-A3 V1.1` về đối chiếu nhãn, kiểm toán artifact `A2`, chuẩn hóa đặc tả chia tập/chỉ số và xây dựng khung đánh giá tái lập có cổng bảo vệ cho Giai đoạn 2:

- Đã đồng bộ hoàn chỉnh hợp đồng nhãn `5` lớp `HCRL` & nhị phân `2` lớp cùng `4` hồ sơ đặc trưng (`18/23/22/10` chiều), `12` cột cấm rò rỉ và kiểm toán trực tiếp `16/16` mảng `.npz` của `A2 v2.1`.
- Đã đóng dứt điểm khoảng trống `Purged Temporal Split` từ Tuần 2 kèm cảnh báo tự động `K2` chống sai lệch `shared_tail_policy = "keep"` và cơ chế tách báo cáo `observed` so với `inferred`.
- Đã đóng gói khung `Phase2Evaluator` và `MetricsLogger` thuần Python 3.10+ kèm cổng `checkpoint_frozen`, `origin` guard và kiểm định đối chứng công bằng `are_runs_comparable()` trong cấu trúc `training/w03_a3/` không xung đột kho chung `SGOD-Group6-IDS`, đạt **`41/41` ca kiểm thử đơn vị Đạt** (dưới `0,15 s`) với đầu ra chuẩn `LF` có xác minh `SHA-256`, sẵn sàng bước vào thực nghiệm Giai đoạn 2.

---

## Tài liệu Tham khảo

### A. Công trình khoa học trích dẫn (Chuẩn IEEE)

- **[1]** A. Bounceur, M. Ibrahim, M. Saqib, N. Ahmed, S. Jabbar, M. M. Iqbal, Q. G. K. Safi, and A. Ahmad, "Privacy-preserving multiclass intrusion detection in in-vehicle CAN networks using federated learning," *Scientific Reports*, Nature Portfolio, 2026. DOI: `10.1038/s41598-026-64490-z`.
- **[2]** V.-D. Nguyen, A. Diro, N. Chilamkurti, W. Heyne, and K. T. Phan, "A Novel Blockchain-Enabled Federated Learning Scheme for IoT Anomaly Detection," *IEEE Transactions on Machine Learning in Communications and Networking (TMLCN)*, vol. 3, pp. 798–813, Jul. 2025. DOI: `10.1109/TMLCN.2025.3585842`.
- **[3]** F. Kausar, S. Hussain, K. Walker, and A. Imam, "Blockchain-Integrated Federated Learning Framework for Detecting False Data Injection Attacks in Power Systems With Homomorphic Encryption," *IEEE Open Access Journal of Power and Energy (OAJPE)*, vol. 12, Nov. 2025. DOI: `10.1109/OAJPE.2025.3631069`.
- **[4]** O. A. Oyedemi, M. O. Ajinaja, and Y. E. Ogunwale, "A Hybrid Federated Learning and Blockchain Framework for Privacy-Preserving Intrusion Detection in IoT Networks," *Cureus Journal of Computer Science*, Jun. 2026. DOI: `10.7759/s44389-026-00128-5`.
- **[5]** B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. 20th Int. Conf. Artificial Intelligence and Statistics (AISTATS)*, PMLR, vol. 54, pp. 1273–1282, 2017.
- **[6]** H. M. Song, J. Woo, and H. K. Kim, "In-vehicle network intrusion detection using deep convolutional neural network," *Vehicular Communications*, vol. 21, p. 100198, 2020 (HCRL Car-Hacking Dataset).
- **[7]** B. Lampe and W. Meng, "can-train-and-test: A new CAN intrusion detection dataset," *Computers & Security*, 2024 (Giấy phép `CC BY 4.0`).
- **[8]** P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, "Machine learning with adversaries: Byzantine tolerant gradient descent," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.

### B. Hồ sơ kỹ thuật nội bộ dự án SGOD (Nhóm 6 – UTH, Giai đoạn 1)

- **Hồ sơ tiền nhiệm & bản nháp vị trí A3:** `Bao_cao_A3_Nguyen_Quoc_Viet_FL_FedAvg_Metrics_v1.1` (Tuần 1), `Bao_cao_A3_W02_NguyenQuocViet_v0.5` (Tuần 2, `25/25` ca kiểm thử trên `0.1.0-mock`), và `SGOD-P1-W03-A3_NguyenQuocViet_v0.1` (bản nháp cổng bảo vệ đối chứng & kiểm toán `.npz`).
- **Kiến trúc, Đầu vào & An ninh Nhóm A:** `A1` (`V2.2`: `A1-W2-01`, `A1-W2-02`, `REQ-01 V1.3`); `A2` (`P1-W3-A2`, `1.1.1-sanity` / Báo cáo `v2.1`, `79/79` ca kiểm thử, `3` tệp `.npz` / `16` mảng); `A4` (`SGOD-P1-W03-A4 V1.1`, `12/12` ca kiểm thử kiểm toán).
- **Dữ liệu, Tiền xử lý & Kiểm định Nhóm B/C:** `B1` (`P1-W3-B1`, `data_dictionary_v1.md` & phát hiện `K2`); `B2` (`P1-W3-B2`, `162/162` ca kiểm thử); `B3` (`P1-W3-B3`, `partition_readiness_checklist.md`); `C1` (`P1-W3-C1`); `C3` (`P1-W03-C3` / `PR #13`).
