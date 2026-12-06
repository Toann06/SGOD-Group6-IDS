# Checklist sẵn sàng chia FL partition

| Cổng kiểm tra | Trạng thái W03 | Owner/quyết định |
|---|---|---|
| Tính nhất quán tensor và batch | Review script kiểm tra export C2 | B3/C2 |
| Normalized dataset đầy đủ, không phải sample smoke test 18 dòng | Pending | B2/C1 |
| Purged temporal train/val/test split và source-line manifest | Pending | B2, DEC-008 |
| Xử lý shared tail | Pending; W02 sample dùng proposed exclude | DEC-002, A2/A3/Mentor |
| Nhãn binary hay multiclass | Pending; giữ cả hai mapping | DEC-003, A2/A3 |
| Định nghĩa FL client và kịch bản IID/Non-IID | Pending; source file không là client chính thức | DEC-004, A2/A3/Mentor |
| Feature profile và normalization contract | `hcrl_frame_18` là proposed; train-only/federated scaling chưa chốt | A2/B2 |
| Audit non-overlap và phân phối từng client | Pending đến khi có partition | B1/B2/B3 |

Không client partition nào được overlap với global test data. Không oversample trước global split. Temporal state phải reset tại source/split boundary. Client manifest phải có seed, approved config version, source-line identity hash, số lượng theo class/type/provenance và số lượng train/val/test.
