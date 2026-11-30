from pathlib import Path

import numpy as np
import pandas as pd

from value_checks import InvalidValueError, parse_number, raise_if_invalid, raw_text


# Source: Google Sheet used in Notebook 01
SHEET_ID = "1VHFoeSaOXdDlsBhxJ7QxZ1sLxDzrwSPRM04fJ1Z01hs"
GID = "0"
SHEET_CSV_URL = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export"
    f"?format=csv&gid={GID}"
)

START_DATE = pd.Timestamp("2016-10-01")
END_DATE = pd.Timestamp.today().normalize()
MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"


def load_source() -> pd.DataFrame:
    """Load the wide calendar layout from the source Google Sheet."""
    return pd.read_csv(SHEET_CSV_URL)


def wide_calendar_to_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert year-block/month-column layout into daily date-rate records."""
    first_col = raw.columns[0]
    year_rows = []
    records = []
    invalid = []

    for idx, value in raw[first_col].items():
        try:
            number = float(str(value).strip())
            if number.is_integer() and 1900 <= number <= 2100:
                year_rows.append((idx, int(number)))
        except (TypeError, ValueError):
            continue

    if not year_rows:
        raise ValueError("No year headings detected in the source sheet.")

    for year_idx, year in year_rows:
        # Preserve the original notebook's source-layout assumption:
        # data rows begin two rows after each year heading.
        block = raw.iloc[year_idx + 2:year_idx + 34]

        for _, row in block.iterrows():
            try:
                day = int(float(str(row.iloc[0]).strip()))
            except (TypeError, ValueError):
                continue

            if not 1 <= day <= 31:
                continue

            for month_num, _month in enumerate(MONTHS, start=1):
                if month_num >= len(row):
                    continue

                # Cells for impossible dates (e.g. Feb 30) hold layout
                # placeholders, so skip them before checking the value.
                try:
                    date = pd.Timestamp(year, month_num, day)
                except ValueError:
                    continue

                cell = row.iloc[month_num]
                try:
                    value = parse_number(cell)
                except InvalidValueError:
                    invalid.append(
                        ("USD/PHP value", raw_text(cell), f"{date:%Y-%m-%d}")
                    )
                    continue

                records.append((date, np.nan if value is None else value))

    # Checked over the WHOLE sheet, before any date-window filtering.
    raise_if_invalid(invalid)

    daily = pd.DataFrame(records, columns=["date", "usd_php"])
    if daily.empty:
        raise ValueError(
            "No dates were extracted. Check the year-block row offsets "
            "against the current Google Sheet layout."
        )

    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    daily["usd_php"] = pd.to_numeric(daily["usd_php"], errors="coerce")
    daily = daily[daily["date"].between(START_DATE, END_DATE)].copy()
    return daily.sort_values("date").reset_index(drop=True)


def clean_daily_data(daily: pd.DataFrame) -> pd.DataFrame:
    """Apply Notebook 01's cleaning rules to daily observations."""
    cleaned = daily.dropna(subset=["date"]).copy()
    cleaned = cleaned.drop_duplicates(subset=["date", "usd_php"])

    valid_rates = cleaned.dropna(subset=["usd_php"])
    conflicts = valid_rates[
        valid_rates.duplicated(subset=["date"], keep=False)
    ].sort_values("date")

    if not conflicts.empty:
        dates = conflicts["date"].dt.strftime("%Y-%m-%d").unique().tolist()
        raise ValueError(
            "Conflicting nonmissing USD/PHP values exist for the same date: "
            + ", ".join(dates[:20])
        )

    # Do not impute or forward-fill missing exchange rates.
    cleaned = cleaned.dropna(subset=["usd_php"])
    cleaned = cleaned[cleaned["usd_php"] > 0]
    cleaned = cleaned.sort_values("date").reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid daily USD/PHP observations remain.")

    if not cleaned["date"].is_unique:
        raise ValueError("Duplicate dates remain after cleaning.")
    if not np.isfinite(cleaned["usd_php"]).all():
        raise ValueError("Non-finite exchange rates remain after cleaning.")

    return cleaned


def aggregate_weekly(
    daily_clean: pd.DataFrame,
    start_date: pd.Timestamp = START_DATE,
    end_date: pd.Timestamp = END_DATE,
) -> pd.DataFrame:
    """Use the last available rate per Monday–Sunday week and calculate MA7."""
    weekly = (
        daily_clean.set_index("date")["usd_php"]
        .resample("W-SUN")
        .last()
        .dropna()
        .rename("usd_php")
        .reset_index()
        .rename(columns={"date": "week_ending_date"})
    )

    weekly["week_start_date"] = (
        weekly["week_ending_date"] - pd.Timedelta(days=6)
    )

    # Match the study's rule: retain only complete calendar weeks
    # entirely inside the stated study period.
    weekly = weekly[
        (weekly["week_start_date"] >= start_date)
        & (weekly["week_ending_date"] <= end_date)
    ].copy()

    weekly = (
        weekly[["week_start_date", "week_ending_date", "usd_php"]]
        .sort_values("week_ending_date")
        .reset_index(drop=True)
    )

    # MA7 = current week plus previous six weekly observations.
    weekly["ma7"] = weekly["usd_php"].rolling(
        window=7, min_periods=7
    ).mean()

    validate_weekly(weekly)
    return weekly


def validate_weekly(weekly: pd.DataFrame) -> None:
    """Fail fast if the weekly dataset violates the notebook's assertions."""
    if weekly.empty:
        raise ValueError("Weekly USD/PHP dataset is empty.")

    for col in ["week_start_date", "week_ending_date", "usd_php"]:
        if weekly[col].isna().any():
            raise ValueError(f"Unexpected missing values in {col}.")

    if not weekly["week_start_date"].is_unique:
        raise ValueError("Duplicate week-start dates found.")
    if not weekly["week_ending_date"].is_unique:
        raise ValueError("Duplicate week-ending dates found.")
    if not weekly["week_start_date"].is_monotonic_increasing:
        raise ValueError("Week-start dates are not chronological.")
    if not weekly["week_ending_date"].is_monotonic_increasing:
        raise ValueError("Week-ending dates are not chronological.")
    if not (weekly["week_start_date"].dt.dayofweek == 0).all():
        raise ValueError("A weekly start date is not a Monday.")
    if not (weekly["week_ending_date"].dt.dayofweek == 6).all():
        raise ValueError("A weekly end date is not a Sunday.")
    if not (
        weekly["week_ending_date"] - weekly["week_start_date"]
    ).eq(pd.Timedelta(days=6)).all():
        raise ValueError("A weekly period does not span Monday through Sunday.")
    if not (
        weekly["week_ending_date"].diff().dropna()
        == pd.Timedelta(days=7)
    ).all():
        raise ValueError("Weekly observations are not exactly seven days apart.")
    if not np.isfinite(weekly["usd_php"]).all():
        raise ValueError("Non-finite weekly exchange rates found.")
    if not (weekly["usd_php"] > 0).all():
        raise ValueError("Nonpositive weekly exchange rates found.")

    expected_missing_ma7 = min(6, len(weekly))
    actual_missing_ma7 = weekly["ma7"].isna().sum()
    if actual_missing_ma7 != expected_missing_ma7:
        raise ValueError(
            f"Expected {expected_missing_ma7} initial MA7 NaNs, "
            f"found {actual_missing_ma7}."
        )
    if not np.isfinite(weekly["ma7"].dropna()).all():
        raise ValueError("Non-finite MA7 values found.")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_source()
    print(f"Loaded source sheet: {raw.shape[0]} rows × {raw.shape[1]} columns")

    daily_all = wide_calendar_to_daily(raw)
    daily_clean = clean_daily_data(daily_all)
    weekly = aggregate_weekly(daily_clean)

    daily_path = OUTPUT_DIR / "usd_php_daily_cleaned.csv"
    weekly_path = OUTPUT_DIR / "usd_php_weekly_preprocessed.csv"

    daily_clean.to_csv(daily_path, index=False, date_format="%Y-%m-%d")
    weekly.to_csv(weekly_path, index=False, date_format="%Y-%m-%d")

    print(f"Daily cleaned rows: {len(daily_clean)}")
    print(f"Weekly rows: {len(weekly)}")
    print(
        "Weekly coverage:",
        weekly["week_start_date"].min().date(),
        "to",
        weekly["week_ending_date"].max().date(),
    )
    print(f"Saved: {daily_path}")
    print(f"Saved: {weekly_path}")


if __name__ == "__main__":
    main()
