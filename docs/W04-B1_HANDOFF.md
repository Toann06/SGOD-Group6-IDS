# HANDOFF — SGOD-P2-W04-B1 (đọc file này đầu tiên khi mở chat/phiên mới)

## Bối cảnh
SGOD Group 6: IDS cho CAN Bus bằng Federated Learning (FedAvg/Flower), HCRL Car-Hacking (5 file raw, 17,558,346 dòng).
GĐ1 (dữ liệu/pipeline) xong; đang ở GĐ2 tuần W04. Task: **chia train cho nhiều client, ghi rõ giả định IID/Non-IID**.
Owner B1 · Reviewer B2 · REQ-05. Mốc: 09/12 chốt interface tensor/weights (A→B,C); 11/12 trao đổi thử B↔C.
DoD: code có version + hướng dẫn chạy; có log/test; reviewer xác nhận; ghi blocker/giả định.

## Ràng buộc không đổi
Chỉ chia TRAIN · seed cố định · lưu chỉ mục (không lưu payload) · không commit `.npy`/raw/cache (`NEXT_ACTION.md` của B2 cấm) ·
không tự đổi `label_provenance`/quyết định DEC (chờ mentor) · cặp danh tính là `(source_file, source_line)` 0-based.

## STATUS (cập nhật: 05/12/2026)
- [x] Bước 1 Kiểm tra đầu vào: raw khớp SHA256SUMS; số dòng/nhãn khớp `preprocess_summary.json` và `b3_real_tables`
- [x] Bước 2 `build_index.py` (tái dùng `assign_split_groups` của B2) và `partition_data.py` (iid / label Dirichlet / time)
- [x] Bước 3 47 test pass (thành công + sai định dạng), log, biểu đồ, 8 kịch bản chạy trên dữ liệu thật, rerun cho checksum giống hệt
- [ ] Bước 4 Commit/PR, B2 review (chờ người dùng)
- [ ] Chốt K với A1/C4; chốt định dạng đọc với B3/C1 (hiện: `client_io.py`)
- [ ] Phần còn lại của "Đầu ra" task W04 chưa làm trong B1: baseline MLP 1 epoch (A2), Flower client/server (B3/C2/C3)

## Quyết định đã chốt (kèm lý do)
K=5 (giả định, khớp 5 nguồn); seed 42 (như B2); normal chia đều trong biến thể `nsiid` (tránh lệch kích thước do normal = 83% train);
JSON thay YAML cho config (không thêm phụ thuộc); khóa int64 `(source_id<<32)|line` (gọn, ~8 byte/dòng).

## Blocker / chưa chốt
DEC-004, DEC-003, DEC-002 (mới B1 duyệt miệng), DEC-008, K, `model_interface` (W04-A1). Chi tiết: `docs/PARTITION_ASSUMPTIONS.md` mục 5.
Phát hiện cần B2 xem: split theo tỉ lệ thời gian nên Fuzzy lệch 73.6/11.5/13.3; loại shared tail bỏ ≈20% dữ liệu.

## Cách chạy lại
Xem `README_partition.md` (4 lệnh, tổng cộng khoảng 1 phút).

## Cách dùng file này
Khi mở chat mới: dán file này + `README_partition.md`, kèm câu "Đọc bối cảnh, tiếp tục từ STATUS". Sau mỗi phiên cập nhật STATUS rồi commit.
