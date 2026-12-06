
from src.preprocessing.paths import DATA_DIR, AUDIT_DIR, SAMPLE_DIR, SAMPLE_FILE

import csv
import re
from pathlib import Path

PROJECT_DIR = DATA_DIR
OUTPUT_DIR = SAMPLE_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "sample_10.csv"

FILES = {
    "DoS_dataset.csv": "dos",
    "Fuzzy_dataset.csv": "fuzzy",
    "gear_dataset.csv": "gear",
    "RPM_dataset.csv": "rpm",
}

COLUMNS = (
    ["timestamp", "can_id", "dlc"]
    + [f"data_{i}" for i in range(8)]
    + [
        "flag_raw", "label", "attack_type",
        "source_file", "source_line"
    ]
)

HEX = set("0123456789abcdefABCDEF")


def validate_hex(value, length=2):
    return len(value) == length and all(c in HEX for c in value)


def make_record(timestamp, can_id, dlc, data,
                flag, attack_type, filename, line_number):

    if not timestamp or not can_id:
        raise ValueError("Thieu timestamp hoac CAN ID")

    if not 0 <= dlc <= 8:
        raise ValueError("DLC khong hop le")

    if len(data) != dlc:
        raise ValueError("So byte DATA khong khop DLC")

    if not all(validate_hex(byte) for byte in data):
        raise ValueError("Byte DATA khong hop le")

    if flag not in ("R", "T", None):
        raise ValueError("Flag khong hop le")

    label = 1 if flag == "T" else 0

    record = {
        "timestamp": timestamp,
        "can_id": can_id.lower(),
        "dlc": dlc,
    }

    for i in range(8):
        record[f"data_{i}"] = (
            data[i].lower() if i < dlc else ""
        )

    record.update({
        "flag_raw": flag or "",
        "label": label,
        "attack_type": attack_type if label == 1 else "normal",
        "source_file": filename,
        "source_line": line_number,
    })

    return record


def parse_csv_row(row, attack_type, filename, line_number):
    row = [value.strip() for value in row]

    if len(row) < 4:
        raise ValueError("Dong CSV khong du truong")

    dlc = int(row[2])

    if len(row) != 3 + dlc + 1:
        raise ValueError("So cot khong khop DLC")

    return make_record(
        row[0], row[1], dlc,
        row[3:3 + dlc], row[-1],
        attack_type, filename, line_number
    )


NORMAL_PATTERN = re.compile(
    r"^Timestamp:\s*(\d+(?:\.\d+)?)\s+"
    r"ID:\s*([0-9A-Fa-f]+)\s+"
    r"(\S+)\s+"
    r"DLC:\s*(\d+)\s*"
    r"(.*?)\s*$"
)


def parse_normal_line(line, line_number):
    match = NORMAL_PATTERN.match(line.strip())

    if not match:
        raise ValueError("Sai dinh dang normal TXT")

    timestamp, can_id, extra, dlc_text, payload = match.groups()

    return make_record(
        timestamp, can_id, int(dlc_text),
        payload.split(), None, "normal",
        "normal_run_data.txt", line_number
    )


records = []

# Lay 1 ban ghi R va 1 ban ghi T tu moi file CSV
for filename, attack_type in FILES.items():
    selected = {}

    with (PROJECT_DIR / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):
            try:
                record = parse_csv_row(
                    row, attack_type, filename, line_number
                )
            except (ValueError, IndexError):
                continue

            flag = record["flag_raw"]

            if flag in ("R", "T") and flag not in selected:
                selected[flag] = record

            if len(selected) == 2:
                break

    if len(selected) != 2:
        raise RuntimeError(
            f"Khong du 2 nhan R/T trong {filename}"
        )

    records.extend([selected["R"], selected["T"]])

# Lay 2 ban ghi binh thuong tu normal TXT
normal_count = 0

with (PROJECT_DIR / "normal_run_data.txt").open(
    "r", encoding="utf-8", errors="replace"
) as file:
    for line_number, line in enumerate(file, start=1):
        try:
            record = parse_normal_line(line, line_number)
        except ValueError:
            continue

        records.append(record)
        normal_count += 1

        if normal_count == 2:
            break

if len(records) != 10:
    raise RuntimeError(f"Chi co {len(records)} ban ghi")

# Xuat file CSV
with OUTPUT_FILE.open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(records)

print("=== XUAT 10 BAN GHI MAU ===")
print(f"File: {OUTPUT_FILE}")
print(f"So ban ghi: {len(records)}")

print("\n=== KIEM TRA NGUON VA NHAN ===")
for record in records:
    print(
        f"{record['source_file']}:"
        f"{record['source_line']} | "
        f"Flag={record['flag_raw'] or 'NULL'} | "
        f"Label={record['label']} | "
        f"Type={record['attack_type']}"
    )

print("\n=== HOAN THANH ===")
