import calendar
from pathlib import Path

import numpy as np
import pandas as pd

from value_checks import InvalidValueError, parse_number, raise_if_invalid, raw_text


# Source Google Sheet used in Notebook 02
SHEET_ID = "1dRai9dz0QrNvBgBltDITi8K2JwagFilHfATPrGH3jJI"
GID = "1043592865"
SHEET_CSV_URL = (
    f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export"
    f"?format=csv&gid={GID}"
)

START_DATE = pd.Timestamp("2016-10-01")
END_DATE = pd.Timestamp.today().normalize()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_FILE = OUTPUT_DIR / "ph_inflation_monthly_preprocessed.csv"

MONTH_NUMBERS = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
}


def load_source() -> pd.DataFrame:
    """Load Philippine inflation data from the source Google Sheet."""
    raw = pd.read_csv(SHEET_CSV_URL)

    required_columns = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 5"]
    missing_columns = [col for col in required_columns if col not in raw.columns]
    if missing_columns:
        raise ValueError(
            f"Expected source columns are missing: {missing_columns}. "
            "Inspect the spreadsheet structure before proceeding."
        )

    return raw


def parse_values(ph: pd.DataFrame) -> pd.DataFrame:
    """Parse year and inflation_rate with the shared blank/invalid rule.

    Only data rows (month column holds a month name) are checked: the title
    and header block above the table has text in these columns. Every invalid
    cell is collected and reported in one ValueError.
    """
    invalid = []
    years, rates = [], []

    for idx, row in ph.iterrows():
        month_name = str(row["month"]).strip()
        month_num = MONTH_NUMBERS.get(month_name.lower())
        is_data_row = month_num is not None
        row_ref = f"{month_name} (sheet row {idx + 2})"

        try:
            year = parse_number(row["year"])
        except InvalidValueError:
            year = None
            if is_data_row:
                invalid.append(
                    ("PH inflation year", raw_text(row["year"]), row_ref)
                )

        try:
            rate = parse_number(row["inflation_rate"])
        except InvalidValueError:
            rate = None
            if is_data_row:
                where = (
                    f"{int(year):04d}-{month_num:02d}"
                    if year is not None
                    else row_ref
                )
                invalid.append(
                    ("PH inflation value", raw_text(row["inflation_rate"]), where)
                )

        years.append(np.nan if year is None else year)
        rates.append(np.nan if rate is None else rate)

    raise_if_invalid(invalid)

    parsed = ph.copy()
    parsed["year"] = pd.Series(years, index=ph.index, dtype="float64")
    parsed["inflation_rate"] = pd.Series(rates, index=ph.index, dtype="float64")
    return parsed


def preprocess_ph_inflation(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply Notebook 02's extraction, cleaning, and validation rules."""
    ph = raw[["Unnamed: 2", "Unnamed: 3", "Unnamed: 5"]].copy()
    ph.columns = ["year", "month", "inflation_rate"]

    ph["month"] = ph["month"].astype("string").str.strip()
    # Blank cells become NaN; non-numeric cells in data rows stop the run.
    ph = parse_values(ph)

    ph["date"] = pd.to_datetime(
        ph["year"].astype("Int64").astype("string")
        + "-"
        + ph["month"],
        format="%Y-%B",
        errors="coerce",
    )

    ph = ph[["date", "inflation_rate"]].copy()
    ph = ph[ph["date"].between(START_DATE, END_DATE)].copy()
    ph = ph.sort_values("date").reset_index(drop=True)

    # Separate TRAILING blank months (not yet published) from blank months
    # INSIDE the historical timeline. Only the former are dropped.
    published = ph.loc[ph["inflation_rate"].notna(), "date"]
    if published.empty:
        raise ValueError("No published Philippine inflation values were found.")
    unpublished = ph[ph["date"] > published.max()]
    if not unpublished.empty:
        print(
            "NOTE: ignoring trailing month(s) with no published inflation "
            "value yet: "
            + ", ".join(unpublished["date"].dt.strftime("%Y-%m").tolist())
        )
    ph = ph[ph["date"] <= published.max()].copy()

    # Expected timeline ends at the latest PUBLISHED month (not hard-coded).
    expected_months = pd.date_range(
        start=START_DATE,
        end=ph["date"].max(),
        freq="MS",
    )
    actual_months = pd.DatetimeIndex(ph["date"].dropna().unique())
    missing_months = expected_months.difference(actual_months)
    unexpected_months = actual_months.difference(expected_months)

    interior_blank = ph.loc[ph["inflation_rate"].isna(), "date"]
    assert interior_blank.empty, (
        "Missing inflation rates INSIDE the historical timeline: "
        f"{interior_blank.dt.strftime('%Y-%m').tolist()}. "
        "Fix the source sheet; these are not filled automatically."
    )

    assert not ph.empty, "The extracted dataset is empty."
    assert ph["date"].notna().all(), "Missing or invalid dates found."
    assert ph["inflation_rate"].notna().all(), "Missing inflation rates found."
    assert ph["date"].is_unique, "Duplicate monthly dates found."
    assert ph["date"].is_monotonic_increasing, "Dates are not chronological."
    assert np.isfinite(ph["inflation_rate"]).all(), "Non-finite values found."
    assert len(missing_months) == 0, (
        f"Some expected months are missing: {missing_months.tolist()}"
    )
    assert len(unexpected_months) == 0, (
        f"Unexpected months were found: {unexpected_months.tolist()}"
    )
    assert len(ph) == len(expected_months), "Unexpected row count."

    return ph


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_source()
    ph = preprocess_ph_inflation(raw)
    ph.to_csv(OUTPUT_FILE, index=False, date_format="%Y-%m-%d")

    print("SUCCESS: Philippine inflation preprocessing completed.")
    print(f"Validated observations: {len(ph)}")
    print(f"Validated period: {ph['date'].min().date()} to {ph['date'].max().date()}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
