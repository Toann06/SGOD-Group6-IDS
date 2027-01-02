# SGOD-P3-W10-B1 | Snapshot dataset/client partition (REQ-08)

Version: `w10-b1.2` | Owner: B1 | Reviewer đề xuất: B2.

## 1. Phạm vi và nguồn

Đóng băng dữ liệu đầu vào chung cho hai thí nghiệm FL có/không hash verify. Không sửa API W09, không chia lại dữ liệu, không thực thi FL và không đo phí blockchain trong module này.

- Nguồn chuẩn: `results/partition/v1`, `results/w06_b1/manifests`, `configs/w06/experiment_config_w06.json` và checkpoint W06-A2.
- Gói hỗ trợ được cung cấp: `W06_B2_B3_support_package (2).zip`, `W06_scaled_subsample_data (3).zip`. Gói support chứa config MLP cũ; ưu tiên config W09 mới hơn, ghi nhận nhóm chọn 1D-CNN 2.0.0, 23f, sequence length 16 ngày 24/12/2026. Không ghi đè config W06 bằng config cũ.
- Config W10 hiện là đề xuất tái sử dụng W06, chưa thay cho experiment_config/security matrix W10 đã chốt. K=5, partition seed 42, FL seeds 42/43/44, FedAvg. IID và Non-IID nsiid alpha=0.5 là hai kịch bản chính đề xuất; có thêm hai kịch bản tùy chọn.
- **Full**: yêu cầu client index `.npy`, export toàn bộ train/val/test và checksum W06; `plan` chỉ là tham chiếu.
- **Scaled**: dữ liệu HCRL thu nhỏ có sẵn, 2% train theo client, 10% val, block 200, seed 42, `official=false`. Không có index full hoặc test split. Chỉ dùng thử nghiệm sơ bộ; không tuyên bố xác minh full partition hoặc nghiệm thu full HCRL. `checksum_manifest_sha256` khóa file SHA256SUMS.txt của đúng gói supplied. Không tự đổi hash để bỏ qua lỗi.

## 2. Cài đặt và test

Từ thư mục gốc repository (PowerShell, Python 3.11+):

```powershell
python -m pip install numpy pytest
python -m pytest tests/w10_b1 -q
```

Unit tests tự tạo fixture nhỏ; test tham chiếu đọc manifest W06 có sẵn. Không cần dataset lớn để chạy pytest.

## 3. Snapshot trên gói scaled đã cung cấp

Giải nén `W06_scaled_subsample_data (3).zip` **ngoài repository**. `$Export` phải trỏ đến thư mục có `SHA256SUMS.txt`, `README_DATA.txt`, `global/val/` và các thư mục scenario. Giữ nguyên bytes dữ liệu/manifest khi giải nén.

```powershell
$Export = "H:/TL_SGOD/W06_scaled_subsample_data"
$Scenario = "iid_K5_seed42"
$Out = "data/w10_b1/scaled/$Scenario"
python scripts/w10_b1_scaled.py capture --scenario $Scenario --export-root $Export --out "$Out/snapshot.json"
python scripts/w10_b1_scaled.py verify --snapshot "$Out/snapshot.json" --export-root $Export
python scripts/w10_b1_scaled.py pair --snapshot "$Out/snapshot.json" --export-root $Export --seed 42 --security-case clean --out "$Out/pair_seed42_clean.json"
python scripts/w10_b1_scaled.py check-pair --pair "$Out/pair_seed42_clean.json"
```

Các trạng thái: `CAPTURED`, `VERIFIED`, `PAIR_PLANNED_NOT_EXECUTED`, `PAIR_INPUTS_MATCH`, luôn kèm `SCALED_NON_OFFICIAL`. Thiếu/sai file, metadata, trùng mẫu hoặc config => exit 3. Snapshot ID tái lập trên cùng dữ liệu/code/config; không chứa timestamp, đường dẫn tuyệt đối hay thời gian chạy. CLI in thời gian và số byte đọc; không phải latency blockchain. File output không ghi đè; dùng `verify` khi kiểm lại snapshot cũ.

Lặp với `label_K5_a0.5_nsiid_seed42`; tùy chọn `label_K5_a0.5_seed42`, `label_K5_a0.1_nsiid_seed42`. Tạo pair cho seeds 42,43,44 và security case được nhóm thống nhất. `clean` là ví dụ, không thay security matrix.

Có thể lưu bản sao riêng và kiểm lại (chỉ chứa scenario đã chọn và val, không chứa full test):

```powershell
python scripts/w10_b1_scaled.py freeze --snapshot "$Out/snapshot.json" --export-root $Export --dest "$Out/frozen"
python scripts/w10_b1_scaled.py verify --snapshot "$Out/frozen/snapshot.json" --export-root "$Out/frozen"
```

Capture kiểm tra SHA-256 byte của X/y/metadata/report theo manifest đã khóa, shape/dtype 18f, giá trị hữu hạn, class counts, provenance lấy mẫu và đối chiếu số mẫu với reference W06. Kiểm tra `(source_file, source_line)` không trùng trong hoặc giữa các client và không trùng train/val; mapped label khớp y.npy. Không chứng minh độc lập rằng mọi mẫu thuộc full partition khi thiếu full index/raw.

## 4. Snapshot full khi nhận đủ dữ liệu

`PARTITION_ROOT/<scenario>/client_0.npy ... client_4.npy` và `EXPORT_ROOT/<scenario>/client_i/train/{X.npy,y.npy,metadata.csv,report.json}`, cùng `EXPORT_ROOT/global/{val,test}/` (cùng 4 file). Lấy từ nhóm hoặc tái tạo theo `docs/w06/RUNBOOK_W06.md`; không thay bằng scaled. Module đối chiếu full membership và union train với reference W06. Không chạy inference test-set ở bước snapshot.

```powershell
$Partition = "data/partitions/v1"
$Export = "H:/TL_SGOD/EXPORT_W06"
$Scenario = "iid_K5_seed42"
$Out = "data/w10_b1/full/$Scenario"
python scripts/w10_b1_snapshot.py plan --scenario $Scenario --out "$Out/reference.json"
python scripts/w10_b1_snapshot.py capture --scenario $Scenario --partition-root $Partition --export-root $Export --out "$Out/snapshot.json" --report "$Out/capture_report.json"
python scripts/w10_b1_snapshot.py verify --snapshot "$Out/snapshot.json" --partition-root $Partition --export-root $Export --report "$Out/verify_report.json"
python scripts/w10_b1_snapshot.py pair --snapshot "$Out/snapshot.json" --partition-root $Partition --export-root $Export --seed 42 --security-case clean --out "$Out/pair_seed42_clean.json"
python scripts/w10_b1_snapshot.py check-pair --pair "$Out/pair_seed42_clean.json"
```

Tùy chọn `freeze --snapshot ... --partition-root ... --export-root ... --dest ...` để sao lưu full, cần đủ dung lượng. `plan` luôn `REFERENCE_ONLY`, không chứng minh file thực tế. Checkpoint và dữ liệu dùng byte hash, source/config text normalize CRLF→LF. Nếu code/config/seed đổi, tạo snapshot mới và không trộn kết quả. Giữ data read-only trong lúc thí nghiệm.

## 5. Bàn giao B2 và giới hạn

Pair JSON là descriptor, **không phải kết quả FL**: chứa snapshot_id, pair_id, seed, config chung, security case, verify_enabled true/false. Scaled pair có `scaled_subsample=true`, `final_test=false`. B2 phải triển khai/áp dụng cùng effective config, lịch client, attack schedule, checkpoint, seed và điều kiện chạy, chỉ đổi verify mode; ghi snapshot_id/pair_id vào log, kiểm tra dữ liệu trước/sau chạy. Runner W06 có cờ `--scaled-subsample` nhưng không mặc nhiên có cờ verify/no-verify W10. Đối chiếu với runner W10 chính thức, không lấy số liệu W06 MLP làm kết quả CNN W10. Accuracy/F1 và accept/reject thuộc chạy đối chứng; latency/chi phí on-chain thuộc thí nghiệm của nhóm C3.

Hash chỉ có ý nghĩa khi dùng reference/snapshot ID tin cậy. Hash integrity không tự chặn malicious-but-valid update: weights độc hại vẫn có thể có hash hợp lệ. Model poisoning cần test riêng. Không khẳng định full-data, blockchain thật, kết quả FL hoặc reviewer approval nếu chưa có minh chứng.

## 6. Git

Chỉ commit source `src/w10_b1/`, `scripts/w10_b1_snapshot.py`, `scripts/w10_b1_scaled.py`, `configs/w10/snapshot_config.json`, `tests/w10_b1/test_snapshot.py`, README này. Không commit dataset, snapshot/pair JSON sinh ra, logs, report, frozen copies, ZIP. Giữ artifact local hoặc bàn giao qua kho dữ liệu chung. Chạy `git status` và add theo đường dẫn, không dùng `git add .`.
