# SGOD-P3-W08-C3 — Kế hoạch kiểm thử bảo mật cho simulator sổ cái hash

## Phạm vi và giới hạn đe dọa

Kế hoạch này kiểm tra các quy tắc đầu vào của mock contract, danh sách cho phép của dịch vụ và participant, xử lý gửi lại, metadata hash và tính toàn vẹn khi đọc lại dữ liệu. Kế hoạch không kiểm tra Fabric, cơ chế đồng thuận, quản lý khóa, truyền tải qua mạng, lưu trữ bền vững hoặc kiểm soát truy cập production.

Kiểm chứng hash xác định dữ liệu có khớp với digest đã ghi trước đó hay không. Việc này không xác định trọng số mô hình có an toàn hay update có bị poisoning hay không.

## Các ca kiểm thử

| ID | Tình huống | Kết quả mong đợi |
|---|---|---|
| ST-01 | Dịch vụ được cấp quyền ghi metadata contract-v2 hợp lệ | Chấp nhận bản ghi; đọc lại và xác minh được metadata hash |
| ST-02 | Hash sai độ dài hoặc chứa ký tự không phải hex | Từ chối với `INVALID_WEIGHTS_HASH`; không ghi bản ghi |
| ST-03 | Thiếu trường bắt buộc hoặc sai phiên bản contract/serialization | Từ chối; không ghi bản ghi |
| ST-04 | Dịch vụ không được cấp quyền thử ghi | Từ chối với `WRITER_NOT_AUTHORIZED` |
| ST-05 | Participant chưa được đăng ký cho task | Từ chối với `PARTICIPANT_NOT_AUTHORIZED` |
| ST-06 | Reader không được cấp quyền thử truy vấn | Từ chối với `READER_NOT_AUTHORIZED` |
| ST-07 | Gửi lại chính xác cùng task, update ID, nonce và metadata chuẩn hóa | Trả receipt cũ; số bản ghi không đổi |
| ST-08 | Dùng lại update ID đã có với metadata/weights hash khác | Từ chối với `DUPLICATE_UPDATE_CONFLICT` |
| ST-09 | Participant trong cùng task dùng lại nonce cho update khác | Từ chối với `NONCE_REUSE` |
| ST-10 | Sửa metadata sau khi đọc và trước khi xác minh | Kết quả xác minh là false |
| ST-11 | G4 khai báo digest khác với state dict thực tế | Adapter từ chối với `WEIGHTS_HASH_MISMATCH` |
| ST-12 | Cùng participant gửi update ID khác trong cùng task và round | Từ chối với `DUPLICATE_CLIENT_UPDATE` |
| ST-13 | Vector metadata B2 chỉ gồm các trường bắt buộc | `metadata_hash` tính lại bằng digest đã công bố |
| ST-14 | Chuẩn hóa metadata có ký tự ngoài ASCII | JSON UTF-8 giữ nguyên Unicode (`ensure_ascii=False`) và hash lặp lại nhất quán |
| ST-15 | Weights bị poisoning nhưng digest được tính lại đúng | Ledger chấp nhận cam kết toàn vẹn; không kết luận update lành tính |
| ST-16 | Hàm hash weights C2/W05/W08-A2 nhận cùng tensor với thứ tự chèn key khác nhau | Tất cả tạo cùng digest chuẩn hóa theo thứ tự key |

## Lệnh chạy lại

Chạy từ thư mục gốc repository:

```powershell
py -3.12 -m unittest tests.blockchain.test_simulator -v
```

Báo cáo B2 cho biết sáu golden vector đều PASS, nhưng file đầu vào thô của các vector hiện không có trong checkout. ST-13 chạy lại vector chỉ gồm trường bắt buộc được nhúng trong test tương thích B2; cần lấy artifact vector thô để chạy độc lập cả sáu vector. Phân loại xung đột về thứ tự hash trong báo cáo B2 cũng chưa khớp với các hàm hiện có trong source; ST-16 kiểm tra hành vi source trong khi B2 đối chiếu lại báo cáo. ST-15 thể hiện giới hạn theo kết quả W08-A2: cần kiểm định mô hình/hành vi riêng để phát hiện poisoning; tính bất biến hoặc hash khớp không giải quyết được việc này.
