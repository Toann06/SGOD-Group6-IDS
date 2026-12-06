
# SGOD-P1-W01-B2 - CAN Bus Schema v1

## 1. Thong tin dataset

- Dataset: HCRL Car-Hacking Dataset
- Nguon: Korea University HCRL
- Du lieu: CAN Bus
- Muc dich: Xay dung schema cho IDS va Federated Learning
- Trang thai: Schema v1 - ban so bo

## 2. Cac file du lieu

1. DoS_dataset.csv
2. Fuzzy_dataset.csv
3. gear_dataset.csv
4. RPM_dataset.csv
5. normal_run_data.txt

Bon file CSV chua ban ghi CAN Bus va nhan T/R.
File normal_run_data.txt la CAN log, khong co nhan T/R.

## 3. Schema chuan hoa

| Cot | Kieu du lieu de xuat | Y nghia |
|---|---|---|
| timestamp | string (decimal) | Thoi diem ghi nhan CAN frame |
| can_id | string (hex) | Ma dinh danh CAN |
| dlc | integer | So byte du lieu, tu 0 den 8 |
| data_0 | string (hex), nullable | Byte du lieu thu 1 |
| data_1 | string (hex), nullable | Byte du lieu thu 2 |
| data_2 | string (hex), nullable | Byte du lieu thu 3 |
| data_3 | string (hex), nullable | Byte du lieu thu 4 |
| data_4 | string (hex), nullable | Byte du lieu thu 5 |
| data_5 | string (hex), nullable | Byte du lieu thu 6 |
| data_6 | string (hex), nullable | Byte du lieu thu 7 |
| data_7 | string (hex), nullable | Byte du lieu thu 8 |
| flag_raw | string, nullable | Nhan goc T/R; null voi normal TXT |
| label | integer | 0 = normal, 1 = attack |
| attack_type | string | normal/dos/fuzzy/gear/rpm |
| source_file | string | Ten file nguon |
| source_line | integer | So dong trong file nguon |

## 4. Quy tac doc du lieu

### 4.1. Bon file CSV

- Khong co header.
- Ba truong dau: timestamp, can_id, dlc.
- Tiep theo la so byte DATA bang DLC.
- Truong cuoi la Flag.
- Neu DLC nho hon 8, cac cot DATA con lai la null.
- Khong duoc doc Flag vao cot DATA.

### 4.2. File normal_run_data.txt

- Dinh dang CAN log van ban.
- Chua Timestamp, ID, truong phu, DLC va DATA.
- Truong phu "000" chua duoc xac dinh y nghia.
- Khong co Flag goc.
- Gan label = 0 cho ban ghi hop le.
- Giu flag_raw = null.

## 5. Label mapping

| Gia tri goc | Label | Y nghia |
|---|---|---|
| R | 0 | Normal |
| T | 1 | Attack |
| Khong co Flag (normal TXT) | 0 | Normal, nhan suy ra |

Quy tac attack_type:

- Flag R: normal
- Flag T trong DoS_dataset.csv: dos
- Flag T trong Fuzzy_dataset.csv: fuzzy
- Flag T trong gear_dataset.csv: gear
- Flag T trong RPM_dataset.csv: rpm
- normal_run_data.txt: normal

## 6. Quy tac kiem tra du lieu

- DLC phai nam trong khoang 0-8.
- So byte DATA phai bang DLC.
- Moi byte DATA phai la 2 ky tu hexadecimal.
- CAN ID phai giu dang chuoi hexadecimal.
- Flag cua CSV phai la R hoac T.
- Timestamp phai la gia tri so hop le.
- Ban ghi sai cau truc can duoc ghi log, khong tu dong sua.

## 7. Ket qua kiem tra so bo

- Da doc 10 dong dau cua moi file CSV.
- Da kiem tra 40 ban ghi CSV bang parser theo DLC.
- Da chuan hoa 10 dong dau normal_run_data.txt.
- Da phat hien va xu ly dung truong hop DLC = 5.
- Chua kiem dinh toan bo dataset.
- Chua xac minh truc tiep ban ghi Flag T.
- Chua hoan thanh file 10 ban ghi ban giao.

## 8. Ghi chu ban giao

Schema nay la ban v1 de nhom A va C tham khao.
Can thong nhat quy tac xu ly du lieu truoc khi
xay dung data loader va pipeline huan luyen.


## 9. Ket qua xac minh Label Mapping

Da tim thay ban ghi tan cong thuc te trong ca 4 file CSV.

| Dataset | Source line | CAN ID | Flag | Label | Attack type |
|---|---:|---|---|---:|---|
| DoS_dataset.csv | 1477 | 0000 | T | 1 | dos |
| Fuzzy_dataset.csv | 1568 | 00df | T | 1 | fuzzy |
| gear_dataset.csv | 2141 | 043f | T | 1 | gear |
| RPM_dataset.csv | 1709 | 0316 | T | 1 | rpm |

Quy tac nhan da duoc xac minh tren mau:

- R -> label 0, attack_type normal
- T -> label 1, attack_type theo file nguon
- Normal TXT -> label 0, flag_raw null

Luu y:
- Label cua Normal TXT duoc suy ra tu nguon du lieu.
- Chua kiem dinh toan bo dataset.

## 10. Ket qua xuat 10 ban ghi mau

File dau ra: outputs/sample_10.csv

Thanh phan:

| Nguon | Normal | Attack |
|---|---:|---:|
| DoS | 1 | 1 |
| Fuzzy | 1 | 1 |
| Gear | 1 | 1 |
| RPM | 1 | 1 |
| Normal TXT | 2 | 0 |
| Tong | 6 | 4 |

Moi ban ghi chua:
- Timestamp
- CAN ID
- DLC
- 8 cot DATA
- Flag goc
- Label chuan hoa
- Attack type
- Source file
- Source line

## 11. Ket qua kiem thu file mau

Script: scripts/validate_sample_10.py

Ket qua:

- Schema: OK
- So ban ghi: 10
- Normal: 6
- Attack: 4
- Nguon du lieu: 5 files
- Label mapping: OK
- DLC va DATA: OK
- ALL TESTS PASSED

Pham vi kiem thu:
- Da kiem tra cau truc file CSV dau ra.
- Da kiem tra nhan va DLC/DATA.
- Chua doi chieu tu dong tung dong voi file goc.
- Chua danh gia chat luong toan bo dataset.

## 12. De xuat cho nhom A va C

Nhom A:
- Su dung schema v1 de mo ta du lieu CAN Bus.
- Su dung label 0/1 cho bai toan IDS nhi phan.
- Can thong nhat cach xu ly bai toan da lop neu can.

Nhom C:
- Su dung schema v1 de xay dung data loader.
- Parse CSV theo DLC thay vi co dinh 8 byte.
- Parse Normal TXT bang parser rieng.
- Giu can_id o dang chuoi hexadecimal.
- Giu thong tin source_file va source_line.
- Khong xem cac byte thieu do DLC nho hon 8
  la loi du lieu.
- Kiem tra nhan va cau truc truoc khi huan luyen.

## 13. Trang thai ban giao

Schema v1 va sample_10.csv da duoc tao.
Kiem thu cau truc file mau da PASS.

Trang thai: Cho kiem tra doi chieu nguon va review.


## 14. Ket qua doi chieu du lieu goc

Script: scripts/verify_source.py

Da doi chieu 10 ban ghi trong sample_10.csv
voi 5 file du lieu nguon.

Ket qua:
- PASS: 10
- FAIL: 0
- SOURCE VERIFICATION PASSED

Cac truong da doi chieu:
- timestamp
- can_id
- dlc
- data_0 den data_7
- flag_raw
- label
- attack_type

Ket luan:
10/10 ban ghi mau trung khop voi du lieu goc
theo cac truong da kiem tra.

Gioi han:
Chua kiem dinh toan bo dataset.

Trang thai:
San pham B2 da hoan thanh kiem thu mau,
san sang gui reviewer xem xet.
