
from src.preprocessing.paths import DATA_DIR, AUDIT_DIR, SAMPLE_DIR, SAMPLE_FILE

import csv
import re
from pathlib import Path

ROOT = DATA_DIR
SAMPLE = SAMPLE_FILE

CSV_TYPES = {
    "DoS_dataset.csv": "dos",
    "Fuzzy_dataset.csv": "fuzzy",
    "gear_dataset.csv": "gear",
    "RPM_dataset.csv": "rpm",
}

NORMAL_FILE = "normal_run_data.txt"

NORMAL_PATTERN = re.compile(
    r"^Timestamp:\s*(\d+(?:\.\d+)?)\s+"
    r"ID:\s*([0-9A-Fa-f]+)\s+"
    r"(\S+)\s+"
    r"DLC:\s*(\d+)\s*"
    r"(.*?)\s*$"
)


def read_source(filename, line_number):
    path = ROOT / filename

    if filename in CSV_TYPES:
        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.reader(f)

            for n, row in enumerate(reader, start=1):
                if n == line_number:
                    row = [x.strip() for x in row]
                    dlc = int(row[2])

                    if not 0 <= dlc <= 8:
                        raise ValueError("DLC khong hop le")

                    if len(row) != 3 + dlc + 1:
                        raise ValueError("Sai so truong CSV")

                    return {
                        "timestamp": row[0],
                        "can_id": row[1].lower(),
                        "dlc": dlc,
                        "data": [x.lower() for x in row[3:3 + dlc]],
                        "flag_raw": row[-1],
                    }

    elif filename == NORMAL_FILE:
        with path.open(
            "r", encoding="utf-8", errors="replace"
        ) as f:
            for n, line in enumerate(f, start=1):
                if n == line_number:
                    match = NORMAL_PATTERN.match(line.strip())

                    if not match:
                        raise ValueError("Sai dinh dang TXT")

                    timestamp, can_id, extra, dlc, payload = (
                        match.groups()
                    )

                    dlc = int(dlc)
                    data = payload.split()

                    if not 0 <= dlc <= 8 or len(data) != dlc:
                        raise ValueError("Sai DLC/DATA TXT")

                    return {
                        "timestamp": timestamp,
                        "can_id": can_id.lower(),
                        "dlc": dlc,
                        "data": [x.lower() for x in data],
                        "flag_raw": "",
                    }

    else:
        raise ValueError(f"File nguon khong hop le: {filename}")

    raise ValueError(f"Khong tim thay dong {line_number}")


def verify_record(row):
    filename = row["source_file"]
    line_number = int(row["source_line"])

    original = read_source(filename, line_number)

    assert row["timestamp"] == original["timestamp"]
    assert row["can_id"].lower() == original["can_id"]
    assert int(row["dlc"]) == original["dlc"]
    assert row["flag_raw"] == original["flag_raw"]

    sample_data = [
        row[f"data_{i}"].lower()
        for i in range(8)
    ]

    expected_data = original["data"] + (
        [""] * (8 - original["dlc"])
    )

    assert sample_data == expected_data, (
        "DATA khong trung khop"
    )

    expected_label = (
        1 if original["flag_raw"] == "T" else 0
    )

    assert int(row["label"]) == expected_label

    expected_type = (
        CSV_TYPES[filename]
        if expected_label == 1
        else "normal"
    ) if filename in CSV_TYPES else "normal"

    assert row["attack_type"] == expected_type


with SAMPLE.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

print("=== DOI CHIEU 10 BAN GHI VOI FILE GOC ===")

passed = 0
failed = 0

for index, record in enumerate(records, start=1):
    try:
        verify_record(record)
        print(
            f"[PASS] {index:02d} - "
            f"{record['source_file']}:"
            f"{record['source_line']}"
        )
        passed += 1

    except (AssertionError, ValueError, OSError) as error:
        print(f"[FAIL] {index:02d} - {error}")
        failed += 1

print("\n=== TONG KET ===")
print(f"PASS: {passed}")
print(f"FAIL: {failed}")

if failed == 0 and passed == 10:
    print("=== SOURCE VERIFICATION PASSED ===")
else:
    print("=== SOURCE VERIFICATION FAILED ===")
    raise SystemExit(1)
