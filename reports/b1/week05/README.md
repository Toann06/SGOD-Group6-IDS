# SGOD-P2-W05-B1: Thống kê dữ liệu train theo client (v1.0.0)

Owner: B1 · Reviewer: B2 · REQ-05 · K=5, seed 42

## Tái lập (từ gốc repo nhánh W04-B1; cần numpy, pandas, scikit-learn)
    python -m src.partition.build_index --raw-dir RAW --repo-root . --out data/partitions/_cache/index.npz
    python -m src.partition.partition_data --config configs/partition_config.json --output data/partitions/v1 --summary-dir data/partitions/_summary
    python -m src.partition.client_train_stats extract --raw-dir RAW
    python -m src.partition.client_train_stats stats
    python -m unittest tests.test_client_train_stats -v
    # đối chiếu split với C1
    python -m src.c1_cleaner --input-dir RAW --output-dir CLEAN_NGOAI_RAW
    python -m src.partition.verify_c1_split CLEAN_NGOAI_RAW

Config: configs/partition_config.json (W04) và tham số CLI mặc định.

## Đầu ra (results/client_stats/v1)
- client_summary.csv: n_k, 5 lớp, trọng số lớp, nguồn, số CAN ID, DLC
- feature_stats.csv: min/max/mean/std của 18 feature (hcrl_frame_18, chưa chuẩn hóa)
- checks.json: kết quả kiểm tra từng kịch bản
- expected_num_samples.json: n_k kỳ vọng để so với FL client

## Kết quả
- 8/8 kịch bản đạt mọi kiểm tra trong checks.json.
- Split của C1 trùng index B1 trên 17,558,346 dòng; train = 9,777,415.
- 1 dòng normal_run_data.txt bị loại (dòng không đúng định dạng).
- Test: 53 passed, 1 skipped (pytest_windows.txt); test index that da chay rieng va dat.

## Lưu ý cho B3
- source_line: B1 đếm từ 0, C1 từ 1 (C1 = B1 + 1).
- extract_frame_features (B2) cần byte đã đổi hex -> int; đưa chuỗi hex vào sẽ ra sai giá trị mà không báo lỗi.
- label_K5_a0.5_nsiid: trọng số nghịch đảo tần suất lên tới ~3028 (label-04, fuzzy chỉ 153 mẫu),
  có thể làm loss không ổn định. Cần A2/B3 quyết định có chặn trần (clip) không.
- Công thức trọng số dùng ở đây (giả định): n_k / (số lớp có mặt * số mẫu lớp); lớp vắng = 0.

## Blocker / chưa xác minh
- MOCK: chua tich hop FL client (nhanh P2-W04-B3) va model (nhanh P2-W04-A2). Việc so num_samples mới được test bằng số giả
  (compare_reported); chưa xác nhận dữ liệu thực sự đi qua vòng train.
- Chưa so X.npy do w3_c1 export đầy đủ; feature được tính từ parser C1 và test khớp hàm B2 trên mẫu.
- K, kịch bản chính thức, DEC-002/003/007/008 chưa được duyệt.

## Reviewer B2
- [ ] Chạy lại lệnh trên, so checks.json và client_summary.csv
- [ ] Phản hồi công thức trọng số lớp

## Dữ liệu cho B3 (không commit vào git)
    python -m src.partition.export_client_data CLEAN OUT label_K5_a0.5_nsiid_seed42
Đổi tên kịch bản để xuất iid_K5_seed42 hoặc time_K5_seed42.
