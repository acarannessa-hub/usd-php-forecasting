import numpy as np
import pandas as pd
import pytest

from value_checks import InvalidValueError, is_blank, parse_number, raise_if_invalid


@pytest.mark.parametrize(
    "token",
    ["", "   ", "..", "...", "nan", "NaN", "None", " .. ", None, np.nan,
     float("nan"), pd.NA],
)
def test_blank_tokens_return_none(token):
    assert is_blank(token)
    assert parse_number(token) is None


@pytest.mark.parametrize(
    "token, expected",
    [
        ("58.12", 58.12),
        (" 58.12 ", 58.12),
        ("1,234.5", 1234.5),
        ("1,234,567", 1234567.0),
        ("$58.1", 58.1),
        ("5.2%", 5.2),
        ("-0.4", -0.4),
        ("58", 58.0),
        (58.12, 58.12),
        (np.float64(6.4), 6.4),
        (2024, 2024.0),
    ],
)
def test_numbers_parse(token, expected):
    assert parse_number(token) == pytest.approx(expected)
    assert not is_blank(token)


@pytest.mark.parametrize(
    "token",
    ["A52", "abc", "58.1x", "58,12", "12,34", "1,23.4", "5.2.1", "�",
     "inf", "TRUE", float("inf")],
)
def test_invalid_tokens_raise(token):
    with pytest.raises(InvalidValueError):
        parse_number(token)


def test_invalid_value_error_is_a_value_error():
    assert issubclass(InvalidValueError, ValueError)


def test_raise_if_invalid_single_message():
    with pytest.raises(ValueError) as exc:
        raise_if_invalid([("USD/PHP value", "A52", "2026-11-26")])
    assert str(exc.value) == (
        "Invalid USD/PHP value 'A52' for 2026-11-26 in the source sheet. "
        "Fix the cell and rerun."
    )


def test_raise_if_invalid_lists_up_to_20():
    problems = [("USD/PHP value", f"X{i}", f"2026-01-{i + 1:02d}") for i in range(25)]
    with pytest.raises(ValueError) as exc:
        raise_if_invalid(problems)
    message = str(exc.value)
    assert "25 cells" in message
    assert "'X19' for 2026-01-20" in message
    assert "'X20'" not in message
    assert "... and 5 more" in message


def test_raise_if_invalid_no_problems_is_silent():
    raise_if_invalid([])
