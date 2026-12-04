# A2 – BINARY VS MULTICLASS CLASSIFICATION ANALYSIS

- **Trạng thái quyết định**: `PROPOSED – CHƯA CHỐT` (cần A1 / Nhóm trưởng / Mentor xác nhận)
- **Implementation**: [label_mapping.py](../src/a2_input_spec/label_mapping.py)
- **REQ liên quan**: `REQ-01`

---

## 1. Cơ sở Nghiên cứu từ Thư viện SGOD

| Tài liệu | Bài toán phân loại sử dụng | Label & Output | Loss / Metrics | Ghi chú áp dụng cho SGOD |
|---|---|---|---|---|
| **R01** (CAN Bus FL-IDS, tr. 19–27) | **Multiclass** (6 lớp trên CICIoV2024) | `0=Benign`, `1=DoS`, `2=Spoofing-GAS`, `3=Spoofing-RPM`, `4=Spoofing-SPEED`, `5=Spoofing-STEERING_WHEEL`; Softmax 6 units | Categorical Cross-Entropy; Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix | Phù hợp định hướng CAN Bus IDS chi tiết; lưu ý bài báo upsample đều 300.000 mẫu/lớp (cần kiểm soát imbalance cẩn thận). |
| **R02** (BFL Anomaly Detection, tr. 4, 8–9) | **Binary (Unsupervised Anomaly Detection)** | Bình thường vs Bất thường dựa trên MSE reconstruction error > ngưỡng $\mu + 3\sigma$ + majority vote | MSE loss; Accuracy, Precision, Recall, F1 | Có lợi thế phát hiện bất thường/zero-day, nhưng không phân biệt tên loại tấn công cụ thể. |
| **R03** (FDIA Power Systems, tr. 7–8) | **Binary** (Normal vs FDIA) | Xác suất Attack; 1 output probability | Cross-entropy / binary objective; AUC, Precision, Recall | Phù hợp khi mục tiêu cốt lõi là phát hiện nhanh có/không có xâm nhập với chi phí thấp. |
| **R04** (Hybrid FL-Blockchain IoT IDS, tr. 8, 11, 14, 17–19) | **Multiclass** (5 lớp hợp nhất trên Bot-IoT) | `{Normal, DDoS, Botnet, Scanning, Data Exfiltration}`; Softmax | Categorical Cross-Entropy (Eq. 19); Accuracy, Precision, Recall, F1-score, FPR + đánh giá theo từng lớp | Cho thấy khả năng đánh giá chi tiết từng loại tấn công, đồng thời bộc lộ khó khăn ở lớp hiếm/stealthy (Data Exfiltration có F1 thấp nhất: 94.3% vs DDoS 98.3%). |
| **R05** (Cooperative IDS, tr. 7) | **Binary / Multiclass trên CICIDS2017** | Confusion matrix nhị phân Normal vs Malicious (Fig. 5 tr. 7) | Precision, Recall, F1 | Không phải FL; chỉ tham khảo đánh giá FPR. |

---

## 2. Phương án 1: Binary Classification (`Normal` vs `Attack`)

### 2.1. Đề xuất Label Mapping (`PROPOSED – CHƯA CHỐT`)
- `0` = `Normal` (hoặc `Benign`)
- `1` = `Attack` (gộp toàn bộ các lớp tấn công có trong dataset thật, ví dụ: `DoS`, `Spoofing-*`, `Fuzzing`, `Replay`, ...)

> Khi nhận dataset thật từ nhóm B, `LabelMapper(mode="binary", benign_labels=...)` sẽ tự động ánh xạ mọi nhãn bình thường sang `0` và mọi nhãn tấn công hợp lệ sang `1`, đồng thời lưu bảng mapping cụ thể vào artifact metadata.

### 2.2. Đặc tả kỹ thuật
- **Mục tiêu**: Trả lời câu hỏi nhị phân *"Lưu lượng/khung CAN hiện tại là bình thường hay đang bị tấn công?"* để kích hoạt cảnh báo sớm hoặc cô lập.
- **Output của model**:
  - Hướng A (khuyến nghị nếu dùng chung backbone): 2 logits `(batch_size, 2)` -> Softmax, hoặc
  - Hướng B (chuẩn nhị phân gọn nhẹ): 1 logit `(batch_size, 1)` -> Sigmoid $p \in (0, 1)$, dự đoán `Attack` nếu $p \ge \theta$.
- **Loss function đề xuất**:
  - `BCEWithLogitsLoss` (với 1 logit, có hỗ trợ `pos_weight` xử lý mất cân bằng) hoặc `CrossEntropyLoss` (với 2 logits).
  - Nếu mất cân bằng nghiêm trọng: `Weighted BCE` hoặc `Focal Loss`.
- **Metric đánh giá phù hợp**:
  - **Recall (TPR / Detection Rate)** cho lớp `Attack`: bắt buộc cao để tránh bỏ lọt tấn công an toàn trên xe.
  - **False Positive Rate (FPR)** = $\frac{FP}{FP + TN}$ (nhấn mạnh trong R04 tr. 14, 18): tránh báo động giả gây gián đoạn vận hành.
  - **F1-Score**, **Precision**, **PR-AUC** (ưu tiên hơn Accuracy khi dữ liệu mất cân bằng), **ROC-AUC**, **Confusion Matrix**.
- **Ưu điểm**:
  - Đơn giản, ít tham số ở lớp đầu ra, hội tụ nhanh hơn trong Federated Learning.
  - Ít nhạy cảm với việc một số client thiếu hoàn toàn một loại tấn công hiếm (giảm tác động non-IID theo lớp).
  - Dễ hiệu chỉnh ngưỡng quyết định $\theta$ để cân bằng Recall vs FPR.
- **Nhược điểm**:
  - Không cho biết *loại tấn công* cụ thể là DoS hay Spoofing-RPM -> hạn chế khả năng phản ứng/ứng cứu theo ngữ cảnh.
  - Khó phân tích lỗi xem mô hình yếu ở kiểu tấn công nào nếu chỉ nhìn metric tổng.
- **Khả năng tích hợp FL**: Rất cao — phù hợp cho môi trường FL non-IID vì mọi client đều có nhãn `0` và `1` (hoặc ít bị lệch lớp cực đoan ở từng client hơn bài toán nhiều lớp).

---

## 3. Phương án 2: Multiclass Classification (`Normal` + Các loại Attack)

### 3.1. Đề xuất Label Mapping Minh họa (`MOCK / PROPOSED – CHƯA CHỐT`)
Vì chưa có dataset thật từ nhóm B, dưới đây là mapping minh họa dựa trên cấu trúc nhãn của **R01** (Table 2, tr. 19):

| Class Index | Tên Lớp (Mock / Proposed) | Nhóm | Ghi chú |
|---|---|---|---|
| `0` | `Benign` | Bình thường | Bắt buộc giữ index `0` cho lớp bình thường |
| `1` | `DoS` | Tấn công từ chối dịch vụ | Lũ lụt CAN ID ưu tiên cao |
| `2` | `Spoofing-GAS` | Giả mạo tín hiệu bàn đạp ga | Tấn công giả mạo payload |
| `3` | `Spoofing-RPM` | Giả mạo vòng tua máy | Tấn công giả mạo payload |
| `4` | `Spoofing-SPEED` | Giả mạo tốc độ xe | Dễ nhầm với Spoofing-RPM (ghi nhận tại R01 tr. 33–34) |
| `5` | `Spoofing-STEERING_WHEEL` | Giả mạo góc lái | Tấn công giả mạo payload |

- **Số class**: $C = 6$ (chỉ là `MOCK`; số class thật phụ thuộc hoàn toàn vào dataset nhóm B bàn giao).
- **Output tensor**: Logits shape `(batch_size, C)` -> Softmax cho phân phối xác suất $C$ lớp; nhãn dự đoán `argmax(axis=-1)` shape `(batch_size,)`.
- **Loss function đề xuất**:
  - `CrossEntropyLoss` (Categorical Cross-Entropy — dùng trong R01 tr. 24, 29 và R04 Eq. 19 tr. 11).
  - Khi có class imbalance: `Weighted CrossEntropyLoss` (nghịch đảo tần suất lớp tính trên `train` của từng client hoặc global prior) hoặc `Focal Loss`.
- **Metric đánh giá phù hợp**:
  - **Macro-averaged F1 / Precision / Recall** (đánh giá công bằng mọi lớp kể cả lớp hiếm, không bị lớp đa số `Benign` che lấp).
  - **Per-class Precision, Recall, F1-Score** (R01 Table 3–4 tr. 33, 40; R04 Table 6 tr. 19).
  - **Confusion Matrix $C \times C$** (phát hiện cặp lớp dễ nhầm, ví dụ `Spoofing-RPM` vs `Spoofing-SPEED` trong R01 Fig. 6 tr. 34).
  - **FPR trên lớp Benign** (tỉ lệ mẫu Benign bị nhận nhầm sang bất kỳ lớp Attack nào) + Weighted F1 + Multi-class OvR ROC-AUC.
- **Vấn đề Class Imbalance**:
  - Thực tế trên xe, lưu lượng `Benign` chiếm đa số áp đảo, các tấn công tinh vi/nguy hiểm có thể rất ít mẫu.
  - Trong FL non-IID (R04 tr. 18), một số client có thể chỉ gặp 1–2 loại tấn công và không có mẫu của các lớp còn lại, gây hiện tượng *client drift* khi dùng FedAvg.
  - Hướng xử lý an toàn: dùng class weights hoặc oversampling **chỉ trong `train` của từng client** (tuyệt đối không upsample trước khi split test như R01 Algorithm 1).
- **Ưu điểm**:
  - Nhận diện chi tiết loại tấn công (DoS vs Spoofing từng ECU), hỗ trợ ra quyết định phản ứng và log kiểm toán chính xác.
  - Phù hợp trực tiếp với các bài báo tham khảo gần nhất (`R01`, `R04`).
- **Nhược điểm**:
  - Độ phức tạp mô hình và nhãn cao hơn; dễ suy giảm độ chính xác trên lớp thiểu số hoặc lớp có đặc trưng gần nhau (như R01 ghi nhận 5.327 mẫu `Spoofing-RPM` bị nhầm sang `Spoofing-SPEED` ở tr. 34).
  - Nhạy cảm hơn với non-IID trong FL khi mỗi node thiếu một số lớp tấn công.

---

## 4. Bảng So sánh Binary vs Multiclass

| Tiêu chí | Binary Classification | Multiclass Classification |
|---|---|---|
| **Mục tiêu** | Phân biệt lưu lượng bình thường và có xâm nhập (`Normal` vs `Attack`). | Phân biệt bình thường và định danh từng loại tấn công cụ thể. |
| **Label** | `0 = Normal`, `1 = Attack` (gộp các lớp tấn công). | `0 = Benign`, `1..C-1 = từng loại Attack` (tùy dataset thật). |
| **Output** | `(batch_size, 1)` Sigmoid hoặc `(batch_size, 2)` Softmax. | `(batch_size, C)` Softmax (`C` = số lớp). |
| **Độ phức tạp** | Thấp hơn; ranh giới quyết định đơn giản hơn. | Cao hơn; cần phân tách ranh giới giữa nhiều kiểu tấn công. |
| **Khả năng nhận diện attack** | Phát hiện có tấn công nhưng **không phân biệt được loại** tấn công. | Nhận diện được **từng loại tấn công** cụ thể (DoS, Spoofing-*, ...). |
| **Metric** | Recall (Attack), FPR, Precision, F1-Score, PR-AUC, ROC-AUC. | Macro-F1, Per-class Precision/Recall/F1, Confusion Matrix $C \times C$, Benign FPR. |
| **Ưu điểm** | Ít nhạy cảm non-IID, hội tụ FL nhanh, dễ tinh chỉnh ngưỡng giảm FPR. | Giàu ngữ nghĩa vận hành & forensic; bám sát R01 (CAN FL-IDS) và R04. |
| **Nhược điểm** | Thiếu thông tin phân loại tấn công cho bước cảnh báo/phản ứng chi tiết. | Dễ chịu ảnh hưởng class imbalance và non-IID thiếu lớp tại client FL. |
| **Class imbalance** | Chỉ có 2 lớp (`Normal` vs `Attack` gộp) -> dễ cân bằng hơn. | Khó hơn nếu có nhiều lớp tấn công thiểu số lệch phân phối mạnh. |
| **Khả năng tích hợp FL** | Rất ổn định khi client non-IID; đồng bộ output head cố định 2 lớp. | Cần thống nhất bảng `label_mapping` toàn cục giữa mọi client trước khi chạy FedAvg và kiểm chứng hash. |
| **Khuyến nghị** | Dùng làm **Baseline / Stage-1 Gate** hoặc nếu dataset thật có quá ít mẫu cho từng lớp con. | **Khuyến nghị ưu tiên cho SGOD** nếu dataset thật từ nhóm B có nhãn đa lớp đủ đại diện (bám sát R01/R04); giữ Binary như chế độ chuyển đổi tương thích ngay trên cùng pipeline. |

---

## 5. Khuyến nghị Kỹ thuật cho SGOD (`PROPOSED – CHƯA CHỐT`)

1. **Khuyến nghị chính (`PROPOSED`)**: Thiết kế pipeline A2 hỗ trợ **song song cả `binary` và `multiclass`** từ cùng một bảng nhãn gốc (đã triển khai trong `src/a2_input_spec/label_mapping.py`).
   - Nếu dataset thật của nhóm B có đầy đủ nhãn theo loại tấn công CAN (như R01) và đủ số mẫu tối thiểu mỗi lớp -> **ưu tiên Multiclass** làm bài toán chính thức của SGOD (vừa phát hiện xâm nhập vừa định danh loại tấn công), đồng thời chạy **Binary như baseline đối chiếu** (hoặc suy ra xác suất Attack tổng từ $1 - P(\text{Benign})$).
   - Nếu dataset thật bị mất cân bằng cực đoan ở các lớp con hoặc không có nhãn chi tiết -> **chọn Binary** ở giai đoạn đầu để đảm bảo độ tin cậy và FPR thấp trong FL.
2. **Trạng thái chốt**: Quyết định chính thức chọn Binary hay Multiclass đang ở trạng thái **`OPEN`** — cần Nhóm B (cung cấp nhãn thật) + A1/Nhóm trưởng/Mentor xác nhận trước khi đóng băng kiến trúc model.
