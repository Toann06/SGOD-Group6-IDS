# Kết quả FL sơ bộ (BẢN THU NHỎ) — IID vs Non-IID, 4 kịch bản × 3 seed

**Nhãn: SCALED — chạy trên 2% dữ liệu train và 10% val; KHÔNG phải kết quả chính thức của W06.** Mục đích: chứng minh pipeline chạy thật từ đầu đến cuối (dữ liệu → FL nhiều round → log client/round → bảng/biểu đồ) và cho B2/B3 một mốc để đối chiếu khi chạy đủ dữ liệu.
Sinh ngày 20/12/2026 · Python 3.11.18 · torch 2.6.0 CPU · 1 CPU · mỗi run 1–2 phút.

## 1. Thiết lập
| Mục | Giá trị |
|---|---|
| Dữ liệu | export thật từ raw (checksum khớp manifest) rồi lấy mẫu `scripts/w06_make_subsample.py`: theo từng lớp, 2% số khối 200 dòng liên tiếp (seed 42; lớp hiếm giữ ≥1 khối), sắp lại theo thứ tự gốc |
| Độ trung thực | tỉ lệ n_k giữa client giữ trong ±1%; lệch phân bố lớp so với bản đầy đủ TV ≤ 0,010 mỗi client; lớp hiếm bị thổi phồng (node 4 nsiid giữ đủ 153 mẫu fuzzy) |
| Val | 191.377 dòng (10% val toàn cục, cùng một tập cho mọi kịch bản) · **test không dùng** |
| Mô hình | MLP LayerNorm [128,64], 23f, W0 = checkpoint A2 `mlp_b2_baseline_a_23_best` (đã train tập trung) |
| FL (LOCKED) | FedAvg theo n_k, 1 local epoch, tối đa 50 round, early stopping patience 5 theo macro-F1 val (hòa: val_loss), chọn round tốt nhất |
| FL (đề xuất) | batch 512, lr 1e-3, min_fit_clients 2 |
| Seed | 42, 43, 44 cho thứ tự xáo trộn cục bộ; **partition cố định seed 42** |

## 2. Kết quả (macro-F1 trên val thu nhỏ, tại round tốt nhất; mean ± std theo 3 seed)
Mốc round 0 (checkpoint A2 chưa FL) = **0,9538**.

| Kịch bản | macro-F1 | attack recall | FPR | F1 thấp nhất theo lớp | round tốt nhất (mean) | trọng số FedAvg lớn nhất |
|---|---|---|---|---|---|---|
| IID | 0,9869 ± 0,0014 | 0,9969 | 0,0053 | 0,9805 | 25,3 | 0,200 |
| Non-IID nsiid α=0,1 | 0,9875 ± 0,0008 | 0,9954 | 0,0047 | 0,9803 | 22,3 | 0,272 |
| Non-IID nsiid α=0,5 | 0,9817 ± 0,0015 | 0,9961 | 0,0072 | 0,9681 | 17,0 | 0,237 |
| Dirichlet thuần α=0,5 | 0,9838 ± 0,0017 | 0,9964 | 0,0063 | 0,9696 | 25,3 | 0,465 |

F1 theo lớp (mean): 
| Kịch bản | normal | dos | fuzzy | gear | rpm |
|---|---|---|---|---|---|
| IID | 0,9970 | 0,9833 | 0,9825 | 0,9814 | 0,9903 |
| nsiid α=0,1 | 0,9973 | 0,9871 | 0,9803 | 0,9869 | 0,9860 |
| nsiid α=0,5 | 0,9960 | 0,9718 | 0,9751 | 0,9681 | 0,9975 |
| thuần α=0,5 | 0,9965 | 0,9763 | 0,9778 | 0,9702 | 0,9981 |

Tệp: `results/w06_prelim_scaled/` (`fl_comparison_scaled.csv`, `fl_runs_scaled.csv`, `client_round_all_scaled.csv`, `curve_macro_f1_scaled.png`, `f1_per_class_scaled.png`, `client_train_loss_scaled.png`, và log từng run trong `runs/`).

## 3. Quan sát (đã đo) và cách đọc thận trọng
1. **Pipeline đúng giao thức:** cả 12 run đều 5/5 client được chấp nhận ở mọi round (0 update bị từ chối), trọng số FedAvg đúng theo n_k (IID 0,200; Dirichlet thuần 0,465 cho client lớn nhất), hash global đổi sau mỗi round, early stopping dừng sau 16–44 round.
2. **Mọi kịch bản FL đều cải thiện so với round 0** (+0,028 đến +0,034 macro-F1, trung bình theo kịch bản). Vì W0 là checkpoint đã train tập trung, đây là fine-tune FL chứ không phải học từ đầu; không nên đọc nó như "FL tốt hơn tập trung".
3. **Không có xu hướng giảm đơn điệu theo độ lệch:** α=0,1 nsiid (lệch nhất) ngang IID (0,9875 so với 0,9869, trong phạm vi seed), còn α=0,5 nsiid thấp nhất (0,9817). Chênh lệch IID↔nsiid α=0,5 ≈ 0,005, lớn hơn độ lệch chuẩn theo seed (~0,0015) nhưng mới 3 seed và **một** partition. Chưa có cơ sở kết luận về nguyên nhân.
4. **Lớp nhạy với Non-IID α=0,5:** DoS và gear thấp hơn IID (nsiid: 0,012 và 0,013 F1; thuần: 0,007 và 0,011), rpm cao hơn. Đây là mô tả, chưa kiểm chứng nguyên nhân (node 2 của nsiid chỉ giữ 1.278 dòng DoS và 725 dòng gear trong bản đầy đủ).
5. **Client drift (seed 42, `--eval-clients`):** model cục bộ chấm trên global val dao động hẹp ở IID (macro-F1 0,977–0,982) nhưng rộng hơn ở nsiid α=0,5 (thấp nhất `label-02` 0,967, train loss trung bình 0,087 so với 0,017–0,036 ở các node còn lại).

## 4. Giới hạn (bắt buộc nêu khi trích dẫn)
- Dữ liệu 2%: thứ tự thời gian cục bộ được giữ theo khối 200 dòng nhưng khoảng cách giữa các khối làm đặc trưng nhân quả (inter-arrival) khác bản đầy đủ.
- Chọn round tốt nhất và báo cáo trên cùng một tập val (đúng giao thức A3, test khóa) nên số "best" hơi lạc quan.
- Một partition seed 42; 3 seed chỉ đổi thứ tự huấn luyện.
- Early stopping làm số round khác nhau giữa các run; đường cong sau khi dừng được giữ nguyên giá trị cuối.
- `--max-train-batches` KHÔNG dùng ở đây vì nó làm mọi client có `num_samples` bằng nhau (trọng số 0,2), làm méo FedAvg.

## 5. Chạy đủ dữ liệu cần bao nhiêu?
Đo trên sandbox 1 CPU: ~0,026 s/batch (batch 512) ⇒ ~19.100 batch/round ⇒ **ước tính ~8 phút/round, ~7 giờ cho 50 round/run** (chưa tính tải dữ liệu). 12 run đầy đủ cần máy nhiều nhân/GPU hoặc chia lịch; đề xuất chạy trước 1 seed cho IID và nsiid α=0,5, dùng `--eval-clients` chỉ ở 1 run.

## 6. Tái lập
```bash
python scripts/w06_make_subsample.py $EXPORT label_K5_a0.5_nsiid_seed42 $SCALED --f 0.02 --block 200 --seed 42   # lặp cho từng kịch bản; val 10% tạo ở lần đầu
python scripts/w06_run_fl_rounds.py --scenario iid_K5_seed42 --export-root $SCALED --scaled-subsample --seed 42 --out-dir outputs/w06/iid_K5_seed42_s42
python scripts/w06_summarize_fl.py outputs/w06/*_s4* --out results/w06_prelim_scaled
```
Dữ liệu thu nhỏ dựng sẵn: `W06_scaled_subsample_data.zip` (13 MB, trong gói Drive).
