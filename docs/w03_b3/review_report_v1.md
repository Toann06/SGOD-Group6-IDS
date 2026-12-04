# Báo cáo rà soát tensor/dataloader W03 B3 v1

Trạng thái: **Ready for Review — interface gate PASS; FL partition gate đang blocked do các quyết định pending.**

## Bằng chứng đã rà soát

Nguồn: C2 W02 default export, `results/c2_week2/default/`, được audit ngày 2026-12-03. Review đọc `X.npy`, `y.npy`, `metadata.csv`, batch files và `report.json` của C2; không sao chép raw CAN data.

| Kiểm tra | Kết quả |
|---|---|
| Tensor/batch contract | PASS |
| `X` | `(18, 18)`, `float32`, finite |
| `y` | `(18,)`, `int64` |
| Profile | `hcrl_frame_18`, proposed/pending A2 approval |
| Metadata labels | Khớp `y` |
| Observation identity trong sample | Không trùng |
| Batches | 3; tái dựng chính xác `X` và `y` đầy đủ |
| Partition ready | **Không** |

Export C2 được sinh từ sample stratified 18 dòng của B3. Nó chỉ được chấp nhận cho interface/dataloader smoke test, không dùng để train model, đánh giá temporal hoặc thống kê client partition.

## Cổng block trước partition W04

1. B2/A3 cần cung cấp full global split và purge policy đã được phê duyệt.
2. DEC-002, DEC-003, DEC-004 và DEC-008 cần được các owner chỉ định phê duyệt.
3. A2/B2 cần chốt feature profile và train-only/federated normalization policy.
4. B3 cần nhận full-data export có source-line provenance, sau đó audit non-overlap và distribution theo từng client.

## Ghi chú tương thích

CSV C2 và B3 mới nhất giống nhau: 1.943 bytes, LF line endings, SHA-256 `647f5d3ccc98339eb2b03c713955efc29e090a95fd1a8762e6062f1d3fca8914`. Manifest C2 copy là bản lịch sử mang CRLF hash `42232f553ec5012e1de7b956b38a4825906991e3566955be52f2a5b7d18c8913`; manifest W02-B3 mới nhất ghi LF format/hash. Cần thống nhất checksum canonicalization trước full-data handoff.
