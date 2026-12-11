"""Tests for Section 5 CAN ID (11/29-bit, hex/dec/leading-zero) and DLC/Payload contracts."""

import numpy as np
import pandas as pd
import pytest

from src.a2_input_spec.adapter import (
    AdapterParseError,
    adapt_normalized_to_features,
    classify_can_id_frame_type,
    encode_can_id_bit_vector,
    encode_can_id_fixed_domain,
    parse_can_id_value,
    parse_payload_byte_value,
)


def test_can_id_11bit_29bit_hex_dec_and_leading_zeros():
    # Standard 11-bit (0..2047) with leading zeros
    assert parse_can_id_value("0000") == 0
    assert parse_can_id_value("0130") == 0x130
    assert parse_can_id_value("07ff") == 2047
    assert classify_can_id_frame_type(0) == "standard_11bit"
    assert classify_can_id_frame_type(0x7FF) == "standard_11bit"

    # Explicit decimal vs hex base handling
    assert parse_can_id_value("130", base="dec") == 130
    assert parse_can_id_value("130", base="hex") == 0x130

    # Extended 29-bit (2048..536870911)
    assert parse_can_id_value("0x1FFFFFFF") == 0x1FFFFFFF
    assert classify_can_id_frame_type(0x800) == "extended_29bit"
    assert classify_can_id_frame_type(0x1FFFFFFF) == "extended_29bit"

    # Reject 29-bit when standard-only is enforced; reject >29-bit & negative always
    with pytest.raises(AdapterParseError):
        parse_can_id_value(0x800, allow_extended=False)
    with pytest.raises(AdapterParseError):
        parse_can_id_value(0x20000000)
    with pytest.raises(AdapterParseError):
        parse_can_id_value(-1)


def test_dlc_payload_real_zero_vs_padding_vs_within_dlc_missing():
    df = pd.DataFrame(
        [
            {
                "can_id": "0130",
                "dlc": 2,
                "data_0": "00",  # Real 0x00 within DLC
                "data_1": "ff",  # 255 within DLC
                "data_2": "",    # Padding outside DLC -> 0.0, mask=0
                "data_3": None,
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
            },
            {
                "can_id": "18fef100",  # Extended 29-bit CAN ID
                "dlc": 3,
                "data_0": "0a",
                "data_1": "",    # Missing INSIDE DLC (i=1 < dlc=3)
                "data_2": "10",  # Hex 0x10 = 16
                "data_3": "",
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
            },
        ]
    )
    # Default policy rejects missing byte within DLC rather than filling 0x00
    with pytest.raises(AdapterParseError, match="Missing payload byte"):
        adapt_normalized_to_features(df, include_can_id=True, include_temporal=False)

    # Explicit 'mark_missing' preserves NaN, sets mask=0, and records separate missing mask
    batch, _ = adapt_normalized_to_features(
        df,
        include_can_id=True,
        include_temporal=False,
        within_dlc_missing_policy="mark_missing",
    )
    assert batch.report.standard_11bit_count == 1
    assert batch.report.extended_29bit_count == 1
    assert batch.report.within_dlc_missing_bytes == 1
    assert batch.report.outside_dlc_padding_slots == (6 + 5)

    # Row 0: data_0 is real 0x00 (mask=1), data_2 is padding (mask=0)
    r0 = batch.features_df.iloc[0]
    assert r0["data_0"] == 0.0 and r0["payload_mask_0"] == 1.0
    assert r0["data_1"] == 255.0 and r0["payload_mask_1"] == 1.0
    assert r0["data_2"] == 0.0 and r0["payload_mask_2"] == 0.0

    # Row 1: missing within DLC is NaN + mask=0 + explicit boolean missing flag (NOT 0.0 + mask=1)
    r1 = batch.features_df.iloc[1]
    assert r1["can_id_int"] == 0x18FEF100
    assert np.isnan(r1["data_1"]) and r1["payload_mask_1"] == 0.0
    assert batch.missing_within_dlc_mask is not None
    assert bool(batch.missing_within_dlc_mask[1, 1]) is True
    assert bool(batch.missing_within_dlc_mask[0, 0]) is False
    assert r1["data_2"] == 16.0 and r1["payload_mask_2"] == 1.0


def test_invalid_dlc_and_out_of_range_bytes_raise():
    with pytest.raises(AdapterParseError):
        parse_payload_byte_value(256)
    with pytest.raises(AdapterParseError):
        parse_payload_byte_value(-1)
    with pytest.raises(AdapterParseError):
        parse_payload_byte_value("zz")

    bad_dlc = pd.DataFrame(
        [{"can_id": "0130", "dlc": 9, **{f"data_{i}": "00" for i in range(8)}}]
    )
    with pytest.raises(AdapterParseError, match="DLC out of"):
        adapt_normalized_to_features(bad_dlc)


def test_decimal_string_csv_does_not_split_brain_with_hex():
    dec_df = pd.DataFrame(
        [
            {
                "can_id": "0130",
                "dlc": "3",
                "data_0": "10",
                "data_1": "99",
                "data_2": "255",
                "data_3": "",
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
            }
        ]
    )
    batch, _ = adapt_normalized_to_features(dec_df, include_can_id=True, include_temporal=False)
    r = batch.features_df.iloc[0]
    assert r["data_0"] == 10.0  # Must NOT become 0x10 == 16.0
    assert r["data_1"] == 99.0  # Must NOT become 0x99 == 153.0
    assert r["data_2"] == 255.0

    mixed_df = pd.DataFrame(
        [
            {
                "can_id": "0130",
                "dlc": "2",
                "data_0": "fe",
                "data_1": "255",
                "data_2": "",
                "data_3": "",
                "data_4": "",
                "data_5": "",
                "data_6": "",
                "data_7": "",
            }
        ]
    )
    with pytest.raises(AdapterParseError, match="Conflicting mixed payload encodings"):
        adapt_normalized_to_features(mixed_df, include_can_id=True, include_temporal=False)


def test_can_id_fixed_domain_scaling_and_bit_encoding():
    # Standard 11-bit IDs remain in [0, 1] under all strategies
    assert encode_can_id_fixed_domain(0, strategy="type_separated") == (0.0, 0.0)
    flag_std, val_std = encode_can_id_fixed_domain(0x7FF, strategy="type_separated")
    assert flag_std == 0.0 and val_std == pytest.approx(1.0)
    assert encode_can_id_fixed_domain(0x7FF, strategy="domain_29bit")[1] == pytest.approx(
        2047.0 / float(0x1FFFFFFF)
    )
    assert encode_can_id_fixed_domain(0x130, strategy="domain_11bit_strict") == (
        0.0,
        pytest.approx(0x130 / 2047.0),
    )

    # Extended 29-bit IDs NEVER exceed 1.0 (fixes naive can_id / 2047 overflow bug)
    flag_ext, val_ext = encode_can_id_fixed_domain(0x18FEF100, strategy="type_separated")
    assert flag_ext == 1.0 and 0.0 < val_ext < 1.0
    assert encode_can_id_fixed_domain(0x1FFFFFFF, strategy="type_separated") == (1.0, 1.0)
    assert encode_can_id_fixed_domain(0x1FFFFFFF, strategy="domain_29bit") == (1.0, 1.0)
    assert encode_can_id_fixed_domain(0x800, strategy="type_separated") == (
        1.0,
        pytest.approx(0x800 / float(0x1FFFFFFF)),
    )

    # Strict 11-bit domain and conflicting is_extended metadata must fail loudly
    with pytest.raises(AdapterParseError, match="extended 29-bit"):
        encode_can_id_fixed_domain(0x800, strategy="domain_11bit_strict")
    with pytest.raises(AdapterParseError, match="exceeds 11-bit limit"):
        encode_can_id_fixed_domain(0x800, strategy="type_separated", is_extended=False)

    # Same CAN ID transforms identically across independent calls (train vs inference)
    assert encode_can_id_fixed_domain(0x130, "type_separated") == encode_can_id_fixed_domain(
        0x130, "type_separated"
    )

    # Bit-vector encoding (PROPOSED identifier encoding avoiding ordinal bias)
    vec11 = encode_can_id_bit_vector(0x7FF, width=11)
    assert vec11.shape == (11,) and vec11.dtype == np.float32 and np.all(vec11 == 1.0)
    vec29 = encode_can_id_bit_vector(0x18FEF100, width=29)
    assert vec29.shape == (29,) and vec29.dtype == np.float32 and set(vec29.tolist()).issubset({0.0, 1.0})
    with pytest.raises(AdapterParseError, match="out of 11-bit range"):
        encode_can_id_bit_vector(0x800, width=11)


def test_payload_encoding_contract_all_required_cases():
    # 1. Explicit hex (handles 0x prefix AND 2-char hex including "10"->16, "99"->153; rejects "255")
    hex_df = pd.DataFrame(
        [{"can_id": "0130", "dlc": 4, "data_0": "0x00", "data_1": "0x10", "data_2": "99", "data_3": "FF",
          "data_4": "", "data_5": "", "data_6": "", "data_7": ""}]
    )
    b_hex, _ = adapt_normalized_to_features(hex_df, payload_encoding="hex", include_temporal=False)
    r_hex = b_hex.features_df.iloc[0]
    assert [r_hex[f"data_{i}"] for i in range(4)] == [0.0, 16.0, 153.0, 255.0]
    assert b_hex.report.payload_encoding_config == "hex"
    with pytest.raises(AdapterParseError, match="payload_encoding='hex'"):
        adapt_normalized_to_features(
            pd.DataFrame([{"can_id": "0130", "dlc": 1, "data_0": "255"}]),
            payload_encoding="hex",
        )

    # 2. Explicit decimal (handles "05", "10", "99", "255" strictly base-10; rejects hex tokens)
    dec_df = pd.DataFrame(
        [{"can_id": "0130", "dlc": 4, "data_0": "05", "data_1": "10", "data_2": "99", "data_3": "255",
          "data_4": "", "data_5": "", "data_6": "", "data_7": ""}]
    )
    b_dec, _ = adapt_normalized_to_features(dec_df, payload_encoding="decimal", include_temporal=False)
    r_dec = b_dec.features_df.iloc[0]
    assert [r_dec[f"data_{i}"] for i in range(4)] == [5.0, 10.0, 99.0, 255.0]
    assert b_dec.report.payload_encoding_config == "decimal"
    with pytest.raises(AdapterParseError, match="payload_encoding='decimal'"):
        adapt_normalized_to_features(
            pd.DataFrame([{"can_id": "0130", "dlc": 1, "data_0": "0x10"}]),
            payload_encoding="decimal",
        )

    # 3. Unknown encoding name OR ambiguous 2-digit batch under strict_encoding=True
    with pytest.raises(AdapterParseError, match="Unsupported payload_encoding"):
        adapt_normalized_to_features(dec_df, payload_encoding="unknown")  # type: ignore[arg-type]
    ambig_df = pd.DataFrame([{"can_id": "0130", "dlc": 2, "data_0": "10", "data_1": "99"}])
    b_amb, _ = adapt_normalized_to_features(ambig_df, payload_encoding="auto", include_temporal=False)
    assert b_amb.report.encoding_ambiguous is True
    with pytest.raises(AdapterParseError, match="Ambiguous 2-digit payload byte tokens"):
        adapt_normalized_to_features(ambig_df, payload_encoding="auto", strict_encoding=True)

    # 4. Mixed encoding in same batch raises AdapterParseError
    with pytest.raises(AdapterParseError, match="Conflicting mixed payload encodings"):
        adapt_normalized_to_features(
            pd.DataFrame([{"can_id": "0130", "dlc": 2, "data_0": "0x10", "data_1": "255"}]),
            payload_encoding="auto",
        )

    # 5. DLC boundary cases: dlc=0 (all masks 0) and dlc=8 (all masks 1 including real 0x00)
    dlc_df = pd.DataFrame(
        [
            {"can_id": "0130", "dlc": 0, **{f"data_{i}": "" for i in range(8)}},
            {"can_id": "0130", "dlc": 8, **{f"data_{i}": "00" for i in range(8)}},
        ]
    )
    b_dlc, _ = adapt_normalized_to_features(dlc_df, payload_encoding="hex", include_temporal=False)
    assert [b_dlc.features_df.iloc[0][f"payload_mask_{i}"] for i in range(8)] == [0.0] * 8
    assert [b_dlc.features_df.iloc[1][f"payload_mask_{i}"] for i in range(8)] == [1.0] * 8
    assert [b_dlc.features_df.iloc[1][f"data_{i}"] for i in range(8)] == [0.0] * 8
