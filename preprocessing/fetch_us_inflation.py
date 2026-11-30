from pathlib import Path

import numpy as np
import pandas as pd

from value_checks import (
    InvalidValueError,
    is_blank,
    parse_number,
    raise_if_invalid,
    raw_text,
)


# Source Google Sheet used in Notebook 03
SHEET_ID = "11FMzGU4FAN4uei3Axn_0hPpJ5KpvkrWN5j0x3eCWf8E"
GID = "28435590"
SHEET_CSV_URL = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    f"/export?format=csv&gid={GID}"
)

START_DATE = pd.Timestamp("2016-10-01")
END_DATE = pd.Timestamp.today().normalize()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_FILE = OUTPUT_DIR / "us_inflation_monthly_preprocessed.csv"


def load_source() -> pd.DataFrame:
    """Load U.S. inflation data from the source Google Sheet."""
    raw = pd.read_csv(SHEET_CSV_URL)

    required_columns = ["MONTHS", "INFLATION RATE"]
    missing_columns = [col for col in required_columns if col not in raw.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required source columns: {missing_columns}. "
            "Check the Google Sheets worksheet and headers."
        )

    return raw


def split_unpublished_tail(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off trailing rows after the last non-missing inflation rate.

    Returns (history_through_last_published_month, trailing_unpublished_rows).
    Blank rows before the last published month stay in the first frame so the
    validation can reject them.
    """
    published = df.loc[df["inflation_rate"].notna(), "date"]
    if published.empty:
        return df.iloc[0:0].copy(), df.copy()
    last_published = published.max()
    return (
        df[df["date"] <= last_published].copy(),
        df[df["date"] > last_published].copy(),
    )


def parse_values(us: pd.DataFrame) -> pd.Series:
    """Parse INFLATION RATE with the shared blank/invalid rule.

    Expects the stripped MONTHS column and the parsed date column. A
    non-numeric value, or a value in a row whose MONTHS label is not a valid
    "Month YYYY", is invalid. Every invalid cell is reported in one ValueError.
    """
    invalid = []
    rates = []

    for idx, row in us.iterrows():
        row_ref = f"sheet row {idx + 2}"
        has_date = pd.notna(row["date"])
        try:
            rate = parse_number(row["INFLATION RATE"])
        except InvalidValueError:
            rate = None
            where = f"{row['date']:%Y-%m}" if has_date else row_ref
            invalid.append(
                ("US inflation value", raw_text(row["INFLATION RATE"]), where)
            )
        else:
            if rate is not None and not has_date and not is_blank(row["MONTHS"]):
                invalid.append(
                    ("US inflation month label", raw_text(row["MONTHS"]), row_ref)
                )
        rates.append(np.nan if rate is None else rate)

    raise_if_invalid(invalid)
    return pd.Series(rates, index=us.index, dtype="float64")


def preprocess_us_inflation(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply Notebook 03's extraction, cleaning, and validation rules."""
    us = raw[["MONTHS", "INFLATION RATE"]].copy()
    us["MONTHS"] = us["MONTHS"].astype("string").str.strip()

    us["date"] = pd.to_datetime(
        us["MONTHS"],
        format="%B %Y",
        errors="coerce",
    )
    # Blank cells become NaN; non-numeric cells stop the run.
    us["inflation_rate"] = parse_values(us)

    # Retain only the common study period, then standardize the columns.
    us = us[us["date"].between(START_DATE, END_DATE)].copy()
    us = us[["date", "inflation_rate"]]
    us = us.sort_values("date").reset_index(drop=True)

    # Separate TRAILING blank months (published later by the source) from
    # blank months INSIDE the historical timeline. Only the former are
    # dropped; the latter still fail the validation below. Nothing is filled.
    us, unpublished = split_unpublished_tail(us)
    if us.empty:
        raise ValueError("No published U.S. inflation values were found.")
    if not unpublished.empty:
        print(
            "NOTE: ignoring trailing month(s) with no published inflation "
            "value yet: "
            + ", ".join(unpublished["date"].dt.strftime("%Y-%m").tolist())
        )

    # The expected timeline ends at the latest PUBLISHED month, not a
    # hard-coded date, so it keeps working as new months are published.
    expected_dates = pd.date_range(
        start=START_DATE,
        end=us["date"].max(),
        freq="MS",
    )
    actual_dates = pd.DatetimeIndex(us["date"].dropna())
    missing_months = expected_dates.difference(actual_dates)
    unexpected_months = actual_dates.difference(expected_dates)

    interior_blank = us.loc[us["inflation_rate"].isna(), "date"]
    assert interior_blank.empty, (
        "Missing inflation rates INSIDE the historical timeline "
        "(not trailing/unpublished months): "
        f"{interior_blank.dt.strftime('%Y-%m').tolist()}. "
        "Fix the source sheet; these are not filled automatically."
    )

    assert not us.empty, "Dataset is empty."
    assert us["date"].notna().all(), "Invalid dates remain."
    assert us["inflation_rate"].notna().all(), (
        "Missing inflation rates remain. Investigate before proceeding."
    )
    assert not us["date"].duplicated().any(), "Duplicate months found."
    assert us["date"].is_monotonic_increasing, (
        "Dates are not sorted chronologically."
    )
    assert np.isfinite(us["inflation_rate"]).all(), (
        "Non-finite inflation values found."
    )
    assert len(missing_months) == 0, (
        f"Expected months are missing: {missing_months.tolist()}"
    )
    assert len(unexpected_months) == 0, (
        f"Unexpected months found: {unexpected_months.tolist()}"
    )
    assert actual_dates.equals(expected_dates), (
        "The monthly timeline does not match the expected period."
    )
    assert len(us) == len(expected_dates), "Unexpected row count."

    return us


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_source()
    us = preprocess_us_inflation(raw)
    us.to_csv(OUTPUT_FILE, index=False, date_format="%Y-%m-%d")

    print("SUCCESS: U.S. inflation preprocessing completed.")
    print(f"Validated observations: {len(us)}")
    print(
        f"Validated period: {us['date'].min().date()} "
        f"to {us['date'].max().date()}"
    )
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
