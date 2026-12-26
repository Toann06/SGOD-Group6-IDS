# SGOD-P2-W06-A1 — Biên bản review thiết kế thực nghiệm MLP / 1D-CNN / LSTM

| Thuộc tính | Nội dung |
|---|---|
| Dự án | SGOD FL-BC-IDS — UTH, Nhóm 6 |
| Nhiệm vụ | P2-W06-A1 — Experiment Design Review |
| Owner | Nguyễn Quốc Việt (A1) |
| Giai đoạn | Tuần 6 (21–24/12/2026) |
| Phiên bản tài liệu | v0.1 — bản trình review, chưa phê duyệt |
| Ngày đối chiếu hồ sơ | 21/12/2026 |
| Nhánh bàn giao dự kiến | `docs/P2-W06-A1-experiment-review` |
| Trạng thái | `REVIEW_COMPLETE_WITH_OPEN_ITEMS` — thiết kế đủ cơ sở tiếp tục tích hợp có điều kiện; chờ Reviewer xác nhận, không phải nghiệm thu chính thức |

## 1. Mục tiêu, phạm vi và nguồn chứng cứ

A1 rà soát thiết kế thực nghiệm của A2/A3, tập trung vào tính so sánh công bằng, khả năng tái lập, hợp đồng model_version và các ranh giới chống data leakage khi chuyển từ frame sang sequence. Không huấn luyện lại IDS, sửa thuật toán A2/A3 hay tự phê duyệt lựa chọn Mentor. Báo cáo không tuyên bố FL/Blockchain E2E đã thành công.

| ID | Hồ sơ dùng để review | Nguồn / phạm vi |
|---|---|---|
| E1 | `A2_Report.md` | Báo cáo W06-A2; nhánh `feature/P2-W06-A2-cnn-lstm-tuning`. |
| E2 | `A2_Results.json` | Bản xuất kết quả `results/w06_a2/w06_a2_3seeds_summary.json`; 4 cấu hình, 12 run, confusion matrix và metadata tổng hợp. |
| E3 | `A3_Report.md` | Báo cáo W06-A3; nhánh `feature/P2-W06-A3-model-comparison-charts`, base được ghi là `d7d2acf`; A3 đối chiếu A2 tại `261f1e9`, evidence 20/12/2026. |
| E4 | `sequence_features.py` | Bản xuất `models/w06_a2/sequence_features.py`. |
| E5 | `train_w06_a2_models.py` | Bản xuất `training/w06_a2/train_w06_a2_models.py`. |
| E6 | `model_interface.md` | Hợp đồng v1.0 của W05-A1, `TECHNICAL_LOCK_PENDING_MENTOR`. |

A1 kiểm tra tĩnh E4/E5, đối chiếu số liệu E2/E3 và chạy các phép kiểm NumPy nhỏ trên fixture tổng hợp (mục 7). Không có checkout đầy đủ, raw HCRL, metadata CSV của các split, manifest gốc, checkpoint .pt/.meta.json và prediction NPZ trong bộ 6 tệp nhận được. Do đó trạng thái Git/PR, tính toàn vẹn dữ liệu gốc, checkpoint và kết quả pytest toàn repo chỉ được ghi nhận theo hồ sơ cung cấp. E3 ghi A2 còn ở nhánh riêng tại thời điểm evidence; cần cập nhật lại khi merge, không suy diễn đó là trạng thái GitHub hiện thời.

Quy ước: **PASS_DESIGN** = cơ chế có trong mã đã đọc; **PASS_EXPORTED_EVIDENCE** = số liệu trong hồ sơ xuất đã được đối chiếu; **REPORTED** = theo A2/A3, chưa chạy độc lập; **OPEN** = cần bổ sung bằng chứng/xác nhận; **PROPOSED** = đề xuất, không phải quyết định chung.

## 2. Giao thức đối chiếu và tính công bằng

### 2.1. Split và mẫu đánh giá

- Đối chiếu trên lát cắt HCRL Car-Hacking 100.000 dòng, `C1 purged_temporal_split` theo E1/E2; số mẫu được sử dụng: Train **70.923**, Validation **12.011**, Test **15.002** (tổng 97.936). Chênh 2.064 so với 100.000 dòng; không tự diễn giải toàn bộ phần chênh là purge nếu chưa đối chiếu báo cáo split C1, các điều kiện lọc và manifest.
- Hash manifest được ghi nhận: `68e21aa393f3ecd007fade35b91a533341445b8d5d08bcb999874aa63f634619`. E3 báo cáo cùng `sample_ids_sha256`, `y_true_sha256`, `dataset_split=test`, `task_mode=multiclass` và split hash cho cả 18 run.
- Phân bố Test (n = 15.002): normal 12.347; dos 606; fuzzy 192; gear 978; rpm 879. A1 đối chiếu tổng và support từng lớp từ 12 confusion matrix trong JSON A2. Các mẫu này là kết quả **REAL/observed theo A2/A3**, không trộn fixture synthetic.
- **Không dùng Test mở rộng** hoặc tự đổi tỷ lệ split ở vòng W06 này. Nếu nhóm thống nhất tập mở rộng, phải ghi manifest/version mới, cùng label mapping, cùng danh sách mẫu theo thứ tự và đánh giá lại tất cả cấu hình trên cùng tập; không so trực tiếp số liệu từ hai tập khác nhau.
- Group/trace/time split và purge do C1/B1/B2 cung cấp phải hoàn thành trước tạo feature thời gian, scaler và window; không chia ngẫu nhiên các cửa sổ đã sinh. Việc kiểm tra trùng record không thay thế kiểm chứng khoảng purge hoặc trace/session.

### 2.2. Ma trận thực nghiệm

| Model | Model version | Input | Profile | Seeds | Run |
|---|---|---|---|---|---:|
| W05 `mlp_baseline` | 1.0.0 | frame_2d, (B,F) | 23f / 22f | 42, 43, 44 | 6 |
| W06 `cnn1d_seq` | 2.0.0 | sequence_3d, (B,16,F) | 23f / 22f | 42, 43, 44 | 6 |
| W06 `lstm_seq` | 2.0.0 | sequence_3d, (B,16,F) | 23f / 22f | 42, 43, 44 | 6 |

A3 ghi nhận 18/18 run; A1 đối chiếu được toàn bộ 12 run W06 trong E2 với các hàng tương ứng E3. MLP 18f là profile legacy của hợp đồng W05, không phải cấu hình đối chứng của ma trận W06 này. Không trộn 23f/22f khi tính delta; ghép theo cùng profile, seed và test sample. Giữ thứ tự lớp `normal, dos, fuzzy, gear, rpm` của evidence hiện hành (5 lớp thực nghiệm, không chốt DEC-003 thay Mentor).

W06 dùng L=16, hidden_dim=64, dropout=0.2, GELU, epochs=6, batch_size=256, AdamW lr=0.0015, weight_decay=1e-4, cosine annealing, gradient clipping 1.0, label_smoothing=0.05, class_weight_power=0.5. Giữ ba seed 42/43/44 và báo mean ± sample std (`ddof=1`); không lựa chọn seed từ Test. E5 đặt seed cho Python, NumPy, Torch và generator của DataLoader. Cần lưu runtime, phiên bản thư viện, thiết bị và quy tắc deterministic cho lần tái lập đầy đủ; ba seed không tự bảo đảm reproducibility bit-for-bit hoặc ý nghĩa thống kê.

**Kết luận thiết kế:** Có cơ sở so sánh hiệu năng của ba pipeline trong cùng điều kiện đánh giá. W05 dùng scaler chuẩn train-only, W06 bổ sung log1p/clip, cửa sổ chuỗi, thay đổi loss/regularization và hiệu chuẩn. Vì nhiều yếu tố thay đổi đồng thời, delta không phải bằng chứng nhân quả rằng riêng kiến trúc CNN/LSTM tạo toàn bộ cải thiện. Muốn tách hiệu ứng kiến trúc cần ablation cùng preprocessing, thông số huấn luyện, ngân sách tuning và phân hoạch; đề xuất cho giai đoạn sau, không mở rộng W06.

### 2.3. Train / Validation / Test và checkpoint

E5: `load_export_split()` -> `validate_disjoint_splits()` -> build feature/segment riêng từng split -> fit scaler trên Train -> transform riêng từng split bằng stats đã fit -> sequence -> huấn luyện trên Train. Class weights lấy từ `y_train`; best epoch theo max Val Macro-F1 (làm tròn 8 chữ số), hòa thì min Val loss ở T=1; temperature tối ưu NLL trên logits Val của epoch được chọn. Best seed trong mỗi cấu hình chọn theo Val Macro-F1 rồi min Val loss sau calibration. E2 xác nhận best seeds 43/43/44/44 tương ứng CNN23/CNN22/LSTM23/LSTM22 (không phải best Test seed).

Trong vòng mỗi cấu hình, mã save best checkpoint với `checkpoint_frozen=True` và gọi `verify_checkpoint(...require_frozen=True, verify_sha256=True)` trước tính metric Test. Các seed không được chọn dùng state_dict best epoch trong bộ nhớ; không phải mỗi seed đều xuất checkpoint .pt riêng. Test được chuẩn bị feature trước, nhưng không thấy sử dụng nó trong hàm train/select/calibration. Không dùng các chỉ số Test đã quan sát để điều chỉnh hồi tố tham số rồi báo cùng tập là unseen benchmark.

A3 ghi nhận 6 best checkpoint hash đã verify (MLP23 S42, MLP22 S44, CNN23/22 S43, LSTM23/22 S44), 12 run còn lại `PREDICTIONS_ONLY`. Đây là phạm vi evidence có thật theo E3, không đồng nghĩa 18 checkpoint được kiểm chứng. Khi chọn mô hình cho W07, phải đóng băng checkpoint/hash và dùng Val hoặc tập test mới nếu tiếp tục tuning sau khi đã xem kết quả W06.

## 3. Model interface và versioning (đối chiếu W05-A1 v1.0)

| Thành phần | Kế thừa / thay đổi | Kết luận A1 |
|---|---|---|
| Model ID, MAJOR | `mlp_baseline/1.0.0` → `cnn1d_seq/2.0.0`, `lstm_seq/2.0.0`. E2 có 4 checkpoint record với model_signature riêng. | PASS_DESIGN: tăng MAJOR phù hợp thay đổi kiến trúc/input. Các tên model ID kế hoạch cũ `cnn_1d` / `lstm` phải phân biệt với ID thực hiện; không alias ngầm. |
| Input | W05 float32 (B,F), W06 float32 (B,L,F), L=16; target int64 (B,) là nhãn frame cuối t. | PASS_DESIGN: giữ batch/feature axes rõ ràng; B3/C2 phải xác nhận adapter 3D, không mặc định flatten. |
| Profiles | `b2_baseline_a_23` = 18 raw + 5 temporal; `b2_baseline_b_22` = 17 raw (bỏ trực tiếp can_id_int) + 5 temporal. | Giữ feature order, lớp và schema tương ứng từng checkpoint. Không mix trong cùng round. |
| Scaler | W05 `train_only_standard_scaler`; W06 `train_only_log1p_clip_standard_scaler`, IAT clip 1.0s, freq clip 5000, stats fit Train. | PASS_DESIGN; OPEN: đồng bộ policy, clip bounds và stats trong meta/adapter, không áp scaler W05 vào W06. |
| Output | Contract: logits float32 (B,C), C=5 theo mapping đang dùng; softmax/calibration ở tầng đánh giá. | REPORTED: cần forward thực và đối chiếu .meta.json với contract. |
| Signature/hashes | Phải cùng model_id, version, architecture_config, input_mode, L, profile, feature/class order, scaler và model_signature đúng theo hợp đồng. | OPEN: verify meta/weights thực; phân biệt file SHA-256, canonical state_dict SHA-256 và payload SHA-256. C3 decode → reorder_state_dict_for_model → C2 kiểm hash canonical, không dùng hash payload thay weights_sha256. |

18f gồm can_id_int, dlc, data_0..7, payload_mask_0..7; bổ sung theo thứ tự `inter_arrival_time, global_iat, can_id_freq_1s, rolling_mean_iat, rolling_std_iat`. 22f vẫn giữ 4 feature thời gian phụ thuộc nhóm CAN ID; không gọi đây là ID-independent. Timestamp/source_file/source_line/label/segment_id là metadata để dẫn xuất/định danh và kiểm tra ranh giới, không được đưa trực tiếp vào X model. Kiểm chứng nguồn 18f chính xác vẫn cần B1/B2/C1 evidence.

A1 không sửa `docs/model_interface.md` ở nhánh review docs-only này. Đề nghị đồng bộ W07 contract/adapter với ID, MAJOR, sequence_length, scaler policy và metadata thực tế; chưa thay đổi quyết định `D-02`, `DEC-007`, `DEC-003`, `DEC-009` đang PENDING_MENTOR.

## 4. Kiểm tra data leakage đối với sequence_3d

| Kiểm soát | Bằng chứng E4/E5 | Đánh giá |
|---|---|---|
| Không trùng bản ghi | `validate_disjoint_splits()` từ chối duplicate trong từng tập và giao nhau của ba cặp tập. | PASS_DESIGN với ID dạng chuỗi đúng chuẩn; fixture đã thử; xem G1. |
| Split trước feature/window | 3 lần `build_causal_23_and_22_with_segments()` riêng cho tr/va/te. | PASS_DESIGN; không truyền lịch sử giữa split. |
| Reset temporal state | Boundary source_file thay đổi; delta timestamp > 1.0s; source_line gap > 1 hoặc <= 0 khi có source_lines; trainer truyền source_lines ở cả ba tập. Khi timestamp đi lùi trong cùng file thì fail closed bằng ValueError. | PASS_DESIGN; fixture kiểm chứng 4 loại boundary và lỗi timestamp. W05-A1 #9 được xử lý trong đường chạy W06 đã đọc. |
| Causal feature/window | Rolling IAT và frequency chỉ dùng hiện tại/quá khứ; window lấy [max(seg_start,t-L+1),t], không lấy t+1; left-pad 0.0 sau scaler, label của t, một window/mẫu. | PASS_DESIGN; kiểm tra thay đổi tương lai không đổi prefix. Overlap nội bộ cùng split là chủ ý, không đồng nghĩa leakage giữa split. |
| Scaler & loss | Fit trên Train riêng profile; class weights từ y_train; Validation/Test chỉ transform theo stats Train. | PASS_DESIGN; kiểm tra fixture fit/transform NumPy. |
| Purge/trace/time split | E2/E3 ghi C1 purged_temporal_split và split manifest; W06 trainer đọc các tập đã xuất. | REPORTED/OPEN: không có file split để tính khoảng purge, session intersection hay xác minh lịch sử upstream. |
| Kiểm soát metadata | Builder chỉ tạo 23/22 cột từ 18 raw và 5 temporal. | PASS_DESIGN về thứ tự; kiểm chứng nguồn raw còn OPEN. |

### 4.1. Các điểm cần hoàn thiện/đối chiếu

**G1 — OPEN, chuẩn hóa khóa sample và kiểm tra metadata đầu nguồn (A2 + B1/B2/C1).** E5 chuyển `source_line` về int cho reset nhưng tạo Sample ID từ chuỗi ban đầu (`f"{sf}:{sl_str}"`). Phép kiểm synthetic của A1 tái hiện `a:01` và `a:1` được coi là hai ID khác nhau trong guard dù cùng line số nguyên. Đây là giới hạn điều kiện đầu vào, không phải bằng chứng dữ liệu REAL đã bị rò rỉ. Ngoài ra export dùng dtype `<U64`; ID dài hơn 64 ký tự có nguy cơ bị cắt, cần kiểm tra độ dài/unique sau export hoặc dùng chuỗi đủ dài. Đề nghị xác nhận metadata canonical (source_file định danh ổn định/không alias, source_line 0-based là số nguyên không âm); kiểm tra pair (file, integer line) và y nguyên miền trước cast, không âm thầm sửa ID trong baseline đã hash.

**G2 — OPEN, xác minh split và purge thật (C1/B1/B2, A3 đối chiếu).** Hash manifest của E5 tính từ tên tương đối + bytes của summary.json và ba report.json, bắt buộc đủ bốn tệp khi REAL. Nó kiểm tra provenance hồ sơ, không trực tiếp băm toàn bộ X/y/metadata trong hàm này. Yêu cầu cung cấp manifest gốc, SHA-256 đầu vào hoặc liên kết hash trong report, số dòng bị loại theo nguyên nhân, ranh giới time/trace và purge gap được chốt; tái kiểm tra giao nhau canonical record IDs và group/session khi có. Hai record khác nhau có feature row giống nhau có thể hợp lệ trong CAN; báo tỷ lệ trùng feature như chẩn đoán, không đồng nhất với group leakage. Với cùng trace, xác minh đúng C1 temporal/purge và tránh dính đoạn lịch sử upstream ở ranh giới.

**G3 — OPEN, hợp đồng reset/guard khi triển khai realtime hoặc FL (A2/B3/C2).** `source_lines` là tham số tùy chọn của builder; W06 trainer đã truyền nhưng adapter sau này phải bắt buộc metadata hoặc có chính sách fail/reset được thống nhất, đặc biệt khi cadence đứt, timestamp không hợp lệ, client/session đổi và source_line bị lặp/đảo. Cần assert finite/dtype/domain ở đầu vào raw (không dùng cast để che input sai). Không ghép window giữa clients; cách đếm n_k là số mẫu/window huấn luyện thực dùng, không phải số segment. Xác nhận cùng preprocessing, feature_order và policy trên train/client/inference; kiểm tra shape, y, hash trước aggregate.

**G4 — OPEN, đóng băng và bảo vệ Test (A2/A3/A1).** Kiểm tra A3 sample/label hash bằng NPZ, checkpoint/meta/hash bằng bytes thật, lineage commit; các seed PREDICTIONS_ONLY cần lưu provenance và nếu yêu cầu tái lập độc lập hãy xuất checkpoint từng seed hoặc chạy lại với config khóa. Không xem kết quả 12/18 run là chứng nhận tuyệt đối no-leakage. Nếu có điều chỉnh hậu W06, chọn bằng Validation và giữ đánh giá mới riêng.

Kết luận leakage: cơ chế causal/reset và train-only fit đã được kiểm tra ở phạm vi mã và fixture; chưa đủ chứng cứ để xác nhận toàn bộ pipeline dữ liệu REAL không rò rỉ. Không phát hiện đường dùng Test để fit scaler, class weights hoặc chọn epoch/seed trong mã trainer đã nhận.

## 5. Kết quả đối chiếu và diễn giải

Bảng lấy từ E3, đơn vị tỷ lệ 0–1, mean ± sample std (3 seeds). Các dòng W06 được A1 đối chiếu lại từ E2, không tự huấn luyện lại.

| Model/profile | Accuracy | Macro-F1 | Benign FPR |
|---|---:|---:|---:|
| MLP 23f | 0.987313 ± 0.001869 | 0.945071 ± 0.008299 | 0.015415 ± 0.002271 |
| CNN 23f | 0.994690 ± 0.000252 | 0.978433 ± 0.001234 | 0.004347 ± 0.000204 |
| LSTM 23f | 0.993001 ± 0.002423 | 0.973201 ± 0.014028 | 0.004212 ± 0.003443 |
| MLP 22f | 0.987668 ± 0.001035 | 0.945002 ± 0.007726 | 0.011528 ± 0.003044 |
| CNN 22f | 0.992090 ± 0.001110 | 0.973386 ± 0.001661 | 0.004724 ± 0.000689 |
| LSTM 22f | 0.993090 ± 0.001200 | 0.973912 ± 0.002528 | 0.004293 ± 0.001199 |

- CNN23 cải thiện Macro-F1 +0.033362 (3,3362 điểm phần trăm) và giảm Benign FPR khoảng 0.011069 (1,1069 điểm phần trăm) so với MLP23 theo delta ghép cặp A3. CNN23 có độ phân tán giữa seed nhỏ hơn; LSTM23 có FPR trung bình thấp hơn nhẹ nhưng std cao hơn và Macro-F1 thấp hơn. Không gọi CNN thắng mọi metric.
- Class imbalance lớn (normal khoảng 82,3% Test). Giữ Macro-F1, weighted-F1, precision/recall từng lớp, confusion matrix và benign FPR = số normal dự đoán thành lớp tấn công / số normal; không chỉ báo Accuracy.
- Gear/RPM có FNR tăng với chuỗi: CNN23 là 0.014997 / 0.012135 so với 0 / 0 của MLP23. LSTM22 có mean Macro-F1 và Accuracy cao hơn CNN22, dù CNN22 đạt Fuzzy recall 1.0 trên ba seed. Với FNR theo lớp, lưu ý đây là 1 - recall lớp multiclass (bao gồm nhầm sang lớp tấn công khác), không đồng nhất với FNR nhị phân attack→normal. A4 cần phân tích FN/FP theo lớp và sai số high-confidence, nhất là biên chuỗi/padding.
- Calibration: E2 xác nhận 11/12 run chọn T=0.400, run còn lại T=0.405 (biên dưới lưới fine khi coarse chọn 0.5). E1 ghi ECE-10 trước/sau CNN23 0.1487 → 0.0021 nhưng số lỗi confidence ≥0.9 tăng 31 → 58,33/run; CNN22 sau calibration 89/run so với 48,67/run MLP22. ECE tốt hơn không đồng nghĩa giảm tất cả lỗi tự tin cao; cần theo dõi Brier, FNR, high-confidence count, reliability curves. Việc mở rộng lưới hoặc chọn T=1 là PROPOSED và phải quyết định trên Val, không dùng Test để tune. T>0 về toán học giữ thứ tự logits (trừ vấn đề số học hoặc tie).
- CNN23 có 25.797 tham số, LSTM23 43.653 theo E2/E1; kích thước raw tensor float32 CNN23 ~100,8 KiB (không gồm overhead serialization, metadata hoặc traffic FL). Không suy ra latency, chi phí mạng hay hiệu quả FL/Blockchain từ số tham số hoặc kết quả centralized.

**Khuyến nghị PROPOSED:** CNN23 là ứng viên ưu tiên thử tích hợp W07 vì Macro-F1 cao nhất, độ ổn định seed tốt và số tham số thấp hơn LSTM23. Giữ CNN22/LSTM22 là đối chứng và MLP là fallback baseline nếu adapter chuỗi chưa đạt. Lựa chọn này là review thực nghiệm, không thay quyết định cuối D-02/DEC-007, không tự chốt kiến trúc Demo chính thức. Cần theo dõi Gear/RPM và reliability trước đề xuất nghiệm thu.

## 6. Ma trận action và điều kiện chuyển W07

| ID | Việc cần làm | Owner phối hợp | Trạng thái / tiêu chí đóng |
|---|---|---|---|
| W06-R1 | Xác nhận khóa sample chuẩn và không truncate ID (G1). | A2, B1/B2, C1 | OPEN: metadata canonical + kiểm tra duplicate/overlap theo pair trên split thật. |
| W06-R2 | Rà soát manifest, nguồn 18f, ranh giới purge/time/trace (G2). | C1, B1/B2, A3 | OPEN: input provenance và split evidence đầy đủ, zero overlap đúng quy tắc; không đổi Test tùy ý. |
| W06-R3 | Xác minh artifact A2/A3 từ đúng commit (G4). | A2/A3, A1 | OPEN: NPZ alignment và hashes thực, checkpoints, tests/quality evidence. E3 đã báo PASS phạm vi riêng. |
| W06-R4 | Đồng bộ interface sequence_3d và preprocessing (G3). | A2/B3/C2/C3 | OPEN: forward input (B,16,F) đúng dtype/order, state reset, model_signature, round metadata, shared scaler, hash weights. |
| W06-R5 | Theo dõi calibration, FP/FN Gear/RPM và xác nhận model candidate. | A4/A2/A3, A1/Mentor | PROPOSED: dùng Val để chọn chính sách; chỉ chốt theo xác nhận nhóm/Mentor. |
| W07-GATE | Chạy round FL thực qua cầu nối B3↔C2, tích hợp IDS; nếu có C3 thì verify reorder/hash. | B3/C2/C3, A1 | OPEN: log nhiều client/ít nhất một round theo thiết kế nhóm, n_k đúng số mẫu, payload/auth/round phù hợp, aggregate khớp FedAvg và evaluate holdout giống protocol. Chưa phải kết quả W06. |

A2 báo đã kiểm tra C3 serialization và C2 FedAvg với weights chuỗi, nhưng FLServer còn cần hỗ trợ loader `sequence_3d` cho chạy FL thực tế. Bản W06 này không thay báo cáo kiến trúc W07 hoặc threat model W08; W07 phải lấy bằng chứng tích hợp mới nhất từ B3/C2, không mặc định blocker W05 đã được giải quyết cho mô hình chuỗi.

## 7. Evidence kiểm tra độc lập từ bộ file xuất (21/12/2026)

| Check | Kết quả | Phạm vi |
|---|---|---|
| AST Python 3.10 | 2/2 PASS | Parse E4/E5 với `ast.parse(..., feature_version=(3,10))`. Đây không phải chạy cả chương trình. |
| Kiểm tra NumPy/guard có trọng tâm | 8/8 PASS | Thực thi các definition AST nguyên bản cần thiết của E4/E5 độc lập (bỏ phần import PyTorch/dataset và các dependency repo vì không có môi trường huấn luyện đầy đủ). Chỉ dùng dữ liệu SYNTHETIC. |
| Probe giới hạn G1 | REPRODUCED | Guard chuỗi không nhận ra `a:01` và `a:1` cùng số line. Không tính là test PASS của cơ chế bảo vệ. |
| JSON ↔ A3 | 12/12 confusion matrices và 12/12 dòng per-seed W06 khớp | Tính lại Accuracy, Macro-F1, Benign FPR từ matrix; đối chiếu thêm macro precision/recall và FNR DoS/Gear/RPM với E3 (sai khác tối đa do làm tròn 6 chữ số). Tổng và support đều đúng 15.002. |
| JSON mean/std | 20/20 cặp mean/std khớp | 4 cấu hình × 5 metric (Accuracy, Macro-F1, Benign FPR, ECE-10, high-confidence error counts); tính `statistics.mean/stdev` từ 3 run. ECE và confidence chỉ kiểm tra aggregate, không có xác suất gốc. |
| Best seed | 4/4 khớp | Chọn lại theo Val Macro-F1, tie min Val loss làm tròn 8 chữ số từ E2. |
| Pytest A2/A3 | REPORTED, 14/14 và 10/10 PASS | Theo E1/E3; không chạy lại pytest full suite. |
| Ruff, Pyrefly, checkpoint integrity | REPORTED | Theo A2/A3, không chạy lại trong môi trường review này. Không có dependency Torch/pytest/Ruff/Pyrefly hoặc repo đầy đủ; nhánh A1 chỉ thêm tài liệu. |
| Dữ liệu raw, NPZ, FL round | NOT_RUN / OPEN | Không có artifact/runtime tương ứng trong bộ file xuất. |

Chi tiết 8 phép kiểm synthetic: (1) shape 23/22 và thứ tự cột, dtype; (2) đổi file, line gap tiến/lặp, time gap và reset temporal; (3) reject timestamp đi lùi trong một file; (4) sửa frame tương lai không đổi prefix; (5) window L=16, left padding tại segment boundary, frame cuối và đồng nhất vectorized/single-window; (6) gọi builder riêng khởi tạo trạng thái mới (tách split); (7) fit thống kê từ Train, transform không thay stats; (8) ID exact duplicate, ba cặp overlap bị từ chối, ID rời nhau đi qua. Các check này không phải 8 pytest contract test W05 và không chứng minh dữ liệu REAL không leakage.

Dấu vân tay SHA-256 của **bản xuất đã nhận** (có thể khác bytes trong Git do thao tác xuất PowerShell/encoding; không dùng các hash này thay hash artifact gốc):

| Tệp | SHA-256 |
|---|---|
| A2_Report.md | `555d37f8b1d755ef6cf7a5848a5a822a41a2741e4cdaf35532c7c5ad58e9f8bd` |
| A2_Results.json | `215e56850c4101d59f0defe808da84b30f9321e5e12ce7fd5f4f931dea62f554` |
| A3_Report.md | `598b44f6b7cf04eb09831189f353e6a1456c78e84f8b0b6fabd95250b57a34ea` |
| model_interface.md | `a72f5b2fb0c2619832b3a4e0d16badb4975134d5e09e8a31a99bee5dc2d17a20` |
| sequence_features.py | `245488ce2dc627c2aeef1959e064913bc90ff073625a909a6fb854d52aab082c` |
| train_w06_a2_models.py | `fbbe292ee7cf7c97aa6587075c256653d60f814707b40a5a90ff0357adf36698` |

## 8. Checklist bàn giao A1 và kết luận

| Definition of Done W06-A1 | Kết luận |
|---|---|
| Review thiết kế đối chiếu MLP/CNN/LSTM | DONE: ma trận 2 profile × 3 model × 3 seed; giới hạn so sánh pipeline được ghi rõ. |
| Cùng Test 15.002 hoặc tập mở rộng thống nhất | DONE ở mức review E2/E3; xác minh artifact thật vẫn OPEN, không mở rộng tự ý. |
| Seeds 42/43/44, mean/std và lựa chọn trên Val | DONE ở mức review code/evidence; 12 run đối chiếu độc lập từ JSON; W05 theo A3. |
| Model_version tăng MAJOR / đối chiếu contract | DONE ở mức review; đồng bộ adapter/contract W07 và các quyết định Mentor vẫn OPEN. |
| Review sequence leakage | DONE ở mức review code/fixture, G1–G4 được ghi rõ; không tuyên bố nghiệm thu dữ liệu thật. |
| Cấu trúc bàn giao C4 | Hai file docs-only trong `reports/a1/week06/`; UTF-8 không BOM, LF; SHA256SUMS chứa hash báo cáo, không chứa tự hash. |
| Nộp PR / Review | CHỜ Owner push, tạo PR và Reviewer xác nhận. Không tự merge, không tuyên bố approved. |

Từ gốc repo, kiểm tra checksum bằng `sha256sum -c reports/a1/week06/SHA256SUMS.txt` (Git Bash/Linux), và `git diff --check` / `git diff --cached --check` trước commit. PowerShell có thể dùng `Get-FileHash reports/a1/week06/A1_W06_Experiment_Design_Review.md -Algorithm SHA256` rồi đối chiếu với SHA256SUMS. Chỉ stage hai file W06-A1, không commit dữ liệu HCRL, checkpoint nhóm khác hoặc đường dẫn máy cá nhân.

**Kết luận gửi Reviewer:** Thiết kế W06 đạt cơ sở review để tiếp tục W07 theo điều kiện nêu trên. A1 đề nghị xác nhận protocol 15.002 mẫu, 3 seed, nâng MAJOR 2.0.0 và quy tắc causal split/reset. CNN23 chỉ là ứng viên đề xuất. Các hạng mục xác minh REAL artifacts, split/purge gốc, chuẩn hóa ID, hiệu chuẩn và tích hợp FL E2E vẫn OPEN/PROPOSED. Không yêu cầu A1 làm lại công việc A2/A3; nhờ Reviewer xác nhận kết thúc vòng review W06 khi phù hợp.
