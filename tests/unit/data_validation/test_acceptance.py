
import pandas as pd
import pytest

from src.preprocessing.pipeline import (
    PreprocessingPipeline,
    parse_csv_row,
    parse_txt_row,
    validate_row,
    extract_payload,
)


def valid_row():
    return parse_csv_row(
        ["1.0", "0316", "2", "00", "ab", "T"],
        "DoS_dataset.csv",
        1,
    )


def test_csv_rejects_infinite_timestamp():
    with pytest.raises(ValueError):
        parse_csv_row(
            ["inf", "0316", "1", "00", "T"],
            "DoS_dataset.csv",
            1,
        )


def test_txt_rejects_non_numeric_timestamp():
    result = parse_txt_row(
        "Timestamp: invalid ID: 0316 000 DLC: 1 00",
        1,
    )

    assert result is None


@pytest.mark.parametrize(
    "bad_byte",
    [12.5, -1, 256],
)
def test_validator_rejects_invalid_numeric_byte(bad_byte):
    row = valid_row()
    row["data_0"] = bad_byte

    valid, reason = validate_row(row)

    assert not valid, (
        f"Invalid byte was unexpectedly accepted: {bad_byte}"
    )


def test_validator_rejects_boolean_dlc():
    row = valid_row()
    row["dlc"] = True
    row["data_1"] = None

    valid, reason = validate_row(row)

    assert not valid


def test_payload_extraction_rejects_out_of_range_byte():
    row = valid_row()
    row["data_0"] = "100"

    with pytest.raises((ValueError, TypeError)):
        extract_payload(row)


def test_transform_before_fit_is_rejected():
    frame = pd.DataFrame({
        "timestamp": [0.0],
        "source_file": ["a"],
        "can_id": ["0316"],
        "dlc": [1],
        **{
            f"data_{i}": [
                "00" if i == 0 else None
            ]
            for i in range(8)
        },
    })

    pipeline = PreprocessingPipeline()

    with pytest.raises(RuntimeError):
        pipeline.transform(frame)


def test_fit_rejects_non_finite_timestamp():
    frame = pd.DataFrame({
        "timestamp": [0.0, float("inf")],
        "source_file": ["a", "a"],
        "can_id": ["0316", "0316"],
        "dlc": [1, 1],
        **{
            f"data_{i}": [
                "00" if i == 0 else None
            ] * 2
            for i in range(8)
        },
    })

    pipeline = PreprocessingPipeline()

    with pytest.raises((ValueError, TypeError)):
        pipeline.fit(frame)


def test_save_load_round_trip(tmp_path):
    frame = pd.DataFrame({
        "timestamp": [0.0, 0.1, 0.2],
        "source_file": ["a"] * 3,
        "can_id": ["0316"] * 3,
        "dlc": [1] * 3,
        **{
            f"data_{i}": [
                "00" if i == 0 else None
            ] * 3
            for i in range(8)
        },
    })

    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)

    expected = pipeline.transform(frame)

    artifact = tmp_path / "pipeline.pkl"
    pipeline.save(str(artifact))

    loaded = PreprocessingPipeline.load(str(artifact))
    actual = loaded.transform(frame)

    pd.testing.assert_frame_equal(
        expected,
        actual,
    )
