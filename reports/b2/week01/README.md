
# SGOD-P1-W01-B2

## Muc tieu

Doc du lieu CAN Bus thuc te, cong bo schema v1,
mapping nhan va cung cap 10 ban ghi mau.

## Dataset

HCRL Car-Hacking Dataset

Nguon:
https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset

## San pham ban giao

- docs/schema_v1.md: Tai lieu schema va label mapping.
- outputs/sample_10.csv: 10 ban ghi CAN Bus thuc te.
- scripts/export_sample_10.py: Tao file mau.
- scripts/validate_sample_10.py: Kiem tra schema va nhan.
- scripts/verify_source.py: Doi chieu file mau voi du lieu goc.

## Cau truc du lieu

- 5 nguon du lieu.
- 10 ban ghi mau.
- 6 ban ghi normal.
- 4 ban ghi attack.
- 15 cot trong schema chuan hoa.

## Ket qua kiem thu

validate_sample_10.py:
ALL TESTS PASSED

verify_source.py:
PASS: 10
FAIL: 0
SOURCE VERIFICATION PASSED

## Cach chay

Yeu cau Python 3.10+.

Dat 5 file du lieu goc tai thu muc du an:
- DoS_dataset.csv
- Fuzzy_dataset.csv
- gear_dataset.csv
- RPM_dataset.csv
- normal_run_data.txt

Chay:

python scripts/export_sample_10.py

python scripts/validate_sample_10.py

python scripts/verify_source.py

## Luu y

- Khong kem dataset goc trong goi ban giao.
- File sample_10.csv chi la mau minh hoa schema.
- Khong su dung 10 ban ghi de danh gia hieu nang IDS.
- Ket qua kiem thu khong dai dien cho toan bo dataset.
- Can review schema truoc khi su dung trong pipeline.
