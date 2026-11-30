#!/usr/bin/env python3
"""Parser HCRL Car-Hacking theo contract schema v1 (B2) va input contract (B3).

- CSV (4 file tan cong): khong header; timestamp, can_id, dlc, DLC byte data, Flag R/T.
- normal_run_data.txt: "Timestamp: <ts> ID: <id> <extra> DLC: <n> <bytes...>", khong co Flag.
- Timestamp giu dang chuoi de doi chieu chinh xac; can_id giu dang chuoi hex (lowercase).
- Dong loi chi bi bao loi (ParseError), KHONG tu sua.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

CSV_SOURCES = {
    "DoS_dataset.csv": "dos",
    "Fuzzy_dataset.csv": "fuzzy",
    "gear_dataset.csv": "gear",
    "RPM_dataset.csv": "rpm",
}
NORMAL_SOURCE = "normal_run_data.txt"
REQUIRED_FILES = [*CSV_SOURCES, NORMAL_SOURCE]

NORMAL_RE = re.compile(
    r"^Timestamp:\s*([0-9]+(?:\.[0-9]+)?)\s+ID:\s*([0-9A-Fa-f]+)\s+(\S+)\s+DLC:\s*([0-9]+)\s*(.*?)\s*$"
)
HEX_RE = re.compile(r"^[0-9A-Fa-f]+$")
BYTE_RE = re.compile(r"^[0-9A-Fa-f]{2}$")


class ParseError(ValueError):
    """Ly do loi nam o str(error), vd 'dlc_out_of_range'."""


@dataclass
class Record:
    timestamp: str
    can_id: str
    dlc: int
    data: list[str]
    flag_raw: str | None
    label: int
    attack_type: str
    label_provenance: str
    source_file: str
    source_line: int
    extra: dict = field(default_factory=dict)

    def core(self) -> tuple:
        """Noi dung frame (khong gom nhan) dung de doi chieu giua cac file."""
        return (self.timestamp, self.can_id, self.dlc, tuple(self.data))


def _check_common(ts_text: str, can_id: str, dlc_text: str) -> int:
    try:
        ts = float(ts_text)
        dlc = int(dlc_text)
    except ValueError as error:
        raise ParseError("invalid_timestamp_or_dlc") from error
    if not math.isfinite(ts):
        raise ParseError("invalid_timestamp")
    if not 0 <= dlc <= 8:
        raise ParseError("dlc_out_of_range")
    if not HEX_RE.fullmatch(can_id):
        raise ParseError("invalid_can_id")
    return dlc


def parse_csv_row(row: list[str], source: str, line_number: int) -> Record:
    row = [item.strip() for item in row]
    if len(row) < 5:
        raise ParseError("csv_too_few_fields")
    dlc = _check_common(row[0], row[1], row[2])
    if len(row) != 4 + dlc:
        raise ParseError("csv_field_count_does_not_match_dlc")
    data, flag = row[3:-1], row[-1]
    if not all(BYTE_RE.fullmatch(b) for b in data):
        raise ParseError("invalid_payload_byte")
    if flag not in {"R", "T"}:
        raise ParseError("invalid_flag")
    label = int(flag == "T")
    return Record(row[0], row[1].lower(), dlc, [b.lower() for b in data], flag, label,
                  CSV_SOURCES[source] if label else "normal", "observed_flag", source, line_number)


def parse_normal_line(line: str, line_number: int, source: str = NORMAL_SOURCE) -> Record:
    match = NORMAL_RE.fullmatch(line.strip())
    if not match:
        raise ParseError("invalid_normal_format")
    ts_text, can_id, extra, dlc_text, payload_text = match.groups()
    dlc = _check_common(ts_text, can_id, dlc_text)
    data = payload_text.split()
    if len(data) != dlc:
        raise ParseError("normal_payload_count_does_not_match_dlc")
    if not all(BYTE_RE.fullmatch(b) for b in data):
        raise ParseError("invalid_payload_byte")
    return Record(ts_text, can_id.lower(), dlc, [b.lower() for b in data], None, 0, "normal",
                  "inferred_from_source", source, line_number, {"extra_field": extra})
