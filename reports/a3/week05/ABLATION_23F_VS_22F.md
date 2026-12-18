# BÁO CÁO ĐỐI CHỨNG ABLATION CỘT `CAN ID` TRỰC TIẾP (`23f` SO VỚI `22f`) — SGOD-P2-W05-A3

| Thuộc tính | Thông tin đặc tả |
|---|---|
| **Mã nhiệm vụ** | `SGOD-P2-W05-A3` (`Ablation CAN ID`, ghép cặp `3/3` hạt giống `[42, 43, 44]`) |
| **Cặp đối chứng** | `b2_baseline_a_23` (`23f`, có cột `can_id_int`) so với `b2_baseline_b_22` (`22f`, bỏ cột `can_id_int` trực tiếp) |
| **Tập Kiểm thử chung** | `15.002` mẫu thật HCRL (`require_comparable = True`, khớp 100% `sample_ids` `source_file:source_line`) |
| **Nguồn kết quả** | `results/w05_a3/ablation_23f_vs_22f_summary.json` và `results/w05_a3/ablation_23f_vs_22f.csv` |
| **Tác giả** | **Trúc Ngân** *(Vị trí A3)* |

---

## 1. Bảng Chênh lệch Ghép cặp `Δ = 23f − 22f` (`3/3 seeds`, `ddof = 1`)

| Chỉ số | `Δ Mean (23f − 22f)` | `Δ Std (ddof=1)` | Diễn giải kỹ thuật |
|---|---:|---:|---|
| `accuracy` | `-0.000356` | `0.002233` | Gần như tương đương (`22f` nhỉnh hơn `0,04%`) |
| `precision_macro` | `-0.013762` | `0.024840` | `22f` ít báo động giả hơn ở các lớp tấn công |
| `recall_macro` | `+0.014253` | `0.007353` | `23f` có độ phủ trung bình cao hơn `+1,43%` |
| `f1_macro` | **`+0.000069`** | `0.013032` | Macro-F1 trung bình gần nhau trên ba seed (`0.945071` so với `0.945002`) |
| `f1_weighted` | `-0.000270` | `0.001644` | Gần như tương đương (`0.988072` so với `0.988342`) |
| `benign_fpr` | **`+0.003888`** | `0.004751` | **`22f` giảm `Benign FPR` từ `1,54%` xuống `1,15%`** |
| `fuzzy_recall` | **`+0.006944`** | `0.003007` | `23f` đạt `100,00%` Recall lớp `fuzzy`, `22f` đạt `99,31%` |
| `fuzzy_f1` | `+0.002441` | `0.076189` | Tương đương sát nhau qua `3` hạt giống |

---

## 2. Kết luận & Khuyến nghị Bàn giao cho `A4` (Nhi) và Tuần 6

1. **Tác động của việc bỏ cột `can_id_int` trực tiếp:** Hiệu năng `F1-Macro` trung bình gần như không đổi (`Δ = +0.000069`), đồng thời `b2_baseline_b_22` giảm được tỷ lệ báo động giả lớp bình thường (`Benign FPR` giảm `-0,39%`).
2. **Đánh đổi giữa `23f` và `22f`:** `b2_baseline_a_23` đạt `0%` bỏ sót (`FNR = 0`) trên cả `4` lớp tấn công (`dos`, `fuzzy`, `gear`, `rpm`) ở cả `3/3` seed, trong khi `b2_baseline_b_22` giảm báo động giả `Benign FPR` (`1,15%`) nhưng làm `FNR DoS` tăng lên **`6,82% ± 4,20%`** do mất tín hiệu `CAN ID = 0x000` đặc trưng của tấn công `DoS`.
3. **Phạm vi kết luận trung thực:** Thí nghiệm đo tác động của việc bỏ **cột `can_id_int` trực tiếp** (các đặc trưng thời gian theo nhóm ID vẫn giữ theo đặc tả `B2`). Đề nghị `A4` (Nhi) kiểm thử độ bền nhiễu biên và hoán đổi `CAN ID` trên cả `2` checkpoint tốt nhất (`23f seed 42`, `22f seed 44`) để chốt quyết định kiến trúc cho Tuần 6.
