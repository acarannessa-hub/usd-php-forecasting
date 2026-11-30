"""Each source must stop on a non-numeric cell and keep treating blanks as blank."""

import numpy as np
import pandas as pd
import pytest

import fetch_ph_inflation
import fetch_us_inflation
import fetch_usd_php

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------- USD/PHP --

def usd_php_raw(cells: dict[tuple[int, int, int], object]) -> pd.DataFrame:
    """Tiny wide-calendar sheet: year heading, 'Day' header, rows for days 1-31.

    cells maps (year, month, day) -> raw cell value; everything else is blank.
    """
    rows = []
    for year in sorted({y for y, _, _ in cells}):
        rows.append([str(year)] + [""] * 12)
        rows.append(["Day"] + MONTHS)
        for day in range(1, 32):
            row = [f"{day}.0000 "]
            for month in range(1, 13):
                row.append(cells.get((year, month, day), ""))
            rows.append(row)
        rows.append([""] * 13)
    return pd.DataFrame(rows, columns=["Unnamed: 0"] + MONTHS)


USD_GOOD = {(2026, 11, 24): "58.81", (2026, 11, 25): "58.90"}


def test_usd_php_invalid_value_raises_with_value_and_date():
    raw = usd_php_raw({**USD_GOOD, (2026, 11, 26): "A52"})
    with pytest.raises(ValueError) as exc:
        fetch_usd_php.wide_calendar_to_daily(raw)
    message = str(exc.value)
    assert "A52" in message
    assert "2026-11-26" in message
    assert message == (
        "Invalid USD/PHP value 'A52' for 2026-11-26 in the source sheet. "
        "Fix the cell and rerun."
    )


def test_usd_php_same_cell_blank_does_not_raise():
    raw = usd_php_raw({**USD_GOOD, (2026, 11, 26): ""})
    daily = fetch_usd_php.wide_calendar_to_daily(raw)
    assert daily.loc[daily["date"] == "2026-11-26", "usd_php"].isna().all()
    assert daily.loc[daily["date"] == "2026-11-25", "usd_php"].item() == 58.90


def test_usd_php_checks_whole_sheet_not_only_recent_window():
    # 2010 is before START_DATE and far outside the 26-week prediction window.
    raw = usd_php_raw({**USD_GOOD, (2010, 3, 15): "45.1x"})
    with pytest.raises(ValueError, match=r"'45\.1x' for 2010-03-15"):
        fetch_usd_php.wide_calendar_to_daily(raw)


def test_usd_php_impossible_date_placeholders_are_ignored():
    # The real sheet puts a placeholder glyph in Feb 30, Apr 31, ...
    raw = usd_php_raw({**USD_GOOD, (2026, 2, 30): "�", (2026, 4, 31): "�"})
    fetch_usd_php.wide_calendar_to_daily(raw)


def test_usd_php_lists_every_invalid_cell():
    raw = usd_php_raw({**USD_GOOD, (2026, 11, 26): "A52", (2026, 11, 27): "abc"})
    with pytest.raises(ValueError) as exc:
        fetch_usd_php.wide_calendar_to_daily(raw)
    message = str(exc.value)
    assert "'A52' for 2026-11-26" in message
    assert "'abc' for 2026-11-27" in message


# ------------------------------------------------------- inflation helpers --

def monthly_dates(last: str) -> pd.DatetimeIndex:
    return pd.date_range(fetch_ph_inflation.START_DATE, last, freq="MS")


def ph_raw(last_value: object, last_year: object = None) -> pd.DataFrame:
    """PH sheet layout: title rows, a header row, then year/month/rate rows."""
    header = [
        [np.nan, np.nan, "Inflation Rate", np.nan, np.nan, np.nan],
        [np.nan, np.nan, "(2018=100)", np.nan, np.nan, np.nan],
        [np.nan, np.nan, "Year", "Month", np.nan, "Inflation Rate"],
    ]
    dates = monthly_dates("2024-05-01")
    data = [
        [np.nan, np.nan, str(d.year), d.strftime("%B"), np.nan, "3.1"]
        for d in dates
    ]
    data[-1][5] = last_value
    if last_year is not None:
        data[-1][2] = last_year
    return pd.DataFrame(
        header + data, columns=[f"Unnamed: {i}" for i in range(6)]
    )


def us_raw(last_value: object, last_label: str | None = None) -> pd.DataFrame:
    dates = monthly_dates("2024-05-01")
    frame = pd.DataFrame({
        "MONTHS": [d.strftime("%B %Y") for d in dates],
        "INFLATION RATE": ["3.4"] * len(dates),
    })
    frame.iloc[-1, 1] = last_value
    if last_label is not None:
        frame.iloc[-1, 0] = last_label
    return frame


# ------------------------------------------------------------- PH inflation --

def test_ph_invalid_value_raises_with_value_and_month():
    with pytest.raises(ValueError) as exc:
        fetch_ph_inflation.preprocess_ph_inflation(ph_raw("A52"))
    assert str(exc.value) == (
        "Invalid PH inflation value 'A52' for 2024-05 in the source sheet. "
        "Fix the cell and rerun."
    )


def test_ph_same_cell_blank_does_not_raise():
    # Blank latest month = not published yet (existing trailing-month rule).
    ph = fetch_ph_inflation.preprocess_ph_inflation(ph_raw(""))
    assert ph["date"].max() == pd.Timestamp("2024-04-01")


def test_ph_invalid_year_in_data_row_raises():
    with pytest.raises(ValueError) as exc:
        fetch_ph_inflation.preprocess_ph_inflation(ph_raw("3.1", last_year="20x4"))
    assert "'20x4'" in str(exc.value)
    assert "PH inflation year" in str(exc.value)
    assert "May" in str(exc.value)


def test_ph_percent_value_is_read_as_number():
    ph = fetch_ph_inflation.preprocess_ph_inflation(ph_raw("5.2%"))
    assert ph["inflation_rate"].iloc[-1] == 5.2


# ------------------------------------------------------------- US inflation --

def test_us_invalid_value_raises_with_value_and_month():
    with pytest.raises(ValueError) as exc:
        fetch_us_inflation.preprocess_us_inflation(us_raw("A52"))
    assert str(exc.value) == (
        "Invalid US inflation value 'A52' for 2024-05 in the source sheet. "
        "Fix the cell and rerun."
    )


def test_us_same_cell_blank_does_not_raise():
    us = fetch_us_inflation.preprocess_us_inflation(us_raw(""))
    assert us["date"].max() == pd.Timestamp("2024-04-01")


def test_us_value_with_unreadable_month_label_raises():
    with pytest.raises(ValueError, match="Octobr 2024"):
        fetch_us_inflation.preprocess_us_inflation(us_raw("3.4", "Octobr 2024"))
