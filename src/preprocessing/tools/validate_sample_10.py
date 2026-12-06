
from src.preprocessing.paths import DATA_DIR, AUDIT_DIR, SAMPLE_DIR, SAMPLE_FILE

import csv
from pathlib import Path

ROOT = DATA_DIR
SAMPLE = SAMPLE_FILE

COLUMNS = (
    ["timestamp", "can_id", "dlc"]
    + [f"data_{i}" for i in range(8)]
    + [
        "flag_raw", "label", "attack_type",
        "source_file", "source_line"
    ]
)

with SAMPLE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames == COLUMNS, "Sai schema cot"
    rows = list(reader)

assert len(rows) == 10, "Khong du 10 ban ghi"

normal = sum(row["label"] == "0" for row in rows)
attack = sum(row["label"] == "1" for row in rows)

assert normal == 6, "Sai so luong nhan normal"
assert attack == 4, "Sai so luong nhan attack"

expected_files = {
    "DoS_dataset.csv",
    "Fuzzy_dataset.csv",
    "gear_dataset.csv",
    "RPM_dataset.csv",
    "normal_run_data.txt",
}

assert {r["source_file"] for r in rows} == expected_files, (
    "Thieu file nguon"
)

for row in rows:
    dlc = int(row["dlc"])
    assert 0 <= dlc <= 8, "DLC khong hop le"

    data = [row[f"data_{i}"] for i in range(8)]

    assert all(data[i] for i in range(dlc)), (
        "Thieu byte DATA"
    )
    assert all(not data[i] for i in range(dlc, 8)), (
        "DATA du so voi DLC"
    )

    assert row["flag_raw"] in ("R", "T", ""), (
        "Flag khong hop le"
    )

    if row["flag_raw"] == "T":
        assert row["label"] == "1", "Mapping T sai"
        assert row["attack_type"] in (
            "dos", "fuzzy", "gear", "rpm"
        )
    else:
        assert row["label"] == "0", "Mapping normal sai"
        assert row["attack_type"] == "normal"

    assert int(row["source_line"]) >= 1, (
        "Source line khong hop le"
    )

print("=== VALIDATE SAMPLE 10 ===")
print("Schema: OK")
print("So ban ghi: 10")
print("Normal: 6")
print("Attack: 4")
print("Nguon du lieu: 5 files")
print("Label mapping: OK")
print("DLC va DATA: OK")
print("=== ALL TESTS PASSED ===")
