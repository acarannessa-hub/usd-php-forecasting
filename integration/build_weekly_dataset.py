"""
Build the integrated weekly USD/PHP forecasting dataset.

Inputs (created by preprocessing scripts in the output/ folder):
    usd_php_weekly_preprocessed.csv
    ph_inflation_monthly_preprocessed.csv
    us_inflation_monthly_preprocessed.csv
    wti_weekly_preprocessed.csv

Output:
    integrated_weekly_dataset.csv

Integration rules follow Notebook 05:
- Match USD/PHP and WTI by week_start_date + week_ending_date (inner join).
- Match monthly inflation to each weekly record using the calendar month of
  week_ending_date.
- Preserve the feature names expected by the trained models.
- Validate dates, duplicates, missing values, numeric values, and chronology.

Run from any working directory:
    python integration/build_weekly_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"

USD_PHP_FILE = OUTPUT_DIR / "usd_php_weekly_preprocessed.csv"
PH_INFLATION_FILE = OUTPUT_DIR / "ph_inflation_monthly_preprocessed.csv"
US_INFLATION_FILE = OUTPUT_DIR / "us_inflation_monthly_preprocessed.csv"
WTI_FILE = OUTPUT_DIR / "wti_weekly_preprocessed.csv"
INTEGRATED_FILE = OUTPUT_DIR / "integrated_weekly_dataset.csv"

FINAL_COLUMNS = [
    "week_start_date",
    "week_ending_date",
    "usd_php",
    "ma7",
    "wti_price",
    "ph_inflation",
    "us_inflation",
]


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the four CSV files produced by preprocessing scripts."""
    required_files = [
        USD_PHP_FILE,
        PH_INFLATION_FILE,
        US_INFLATION_FILE,
        WTI_FILE,
    ]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        formatted = "\n".join(f"- {path}" for path in missing_files)
        raise FileNotFoundError(
            "Required preprocessed CSV file(s) not found in output/:\n"
            f"{formatted}\n\n"
            "Run the preprocessing scripts first."
        )

    usd_php = pd.read_csv(
        USD_PHP_FILE,
        parse_dates=["week_start_date", "week_ending_date"],
    )
    ph_inflation = pd.read_csv(PH_INFLATION_FILE, parse_dates=["date"])
    us_inflation = pd.read_csv(US_INFLATION_FILE, parse_dates=["date"])
    wti = pd.read_csv(
        WTI_FILE,
        parse_dates=["week_start_date", "week_ending_date"],
    )

    print("Loaded preprocessed inputs:")
    print(f"  USD/PHP weekly: {usd_php.shape} — {USD_PHP_FILE.name}")
    print(f"  PH inflation:   {ph_inflation.shape} — {PH_INFLATION_FILE.name}")
    print(f"  US inflation:   {us_inflation.shape} — {US_INFLATION_FILE.name}")
    print(f"  WTI weekly:     {wti.shape} — {WTI_FILE.name}")

    return usd_php, ph_inflation, us_inflation, wti


def validate_source(
    df: pd.DataFrame,
    name: str,
    required_columns: list[str],
    unique_date_column: str | None = None,
) -> None:
    """Validate required columns, non-empty data, dates, and duplicate periods."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"{name} is empty.")

    if unique_date_column:
        if df[unique_date_column].isna().any():
            raise ValueError(f"{name} contains missing {unique_date_column} values.")
        if df[unique_date_column].duplicated().any():
            raise ValueError(f"{name} contains duplicate {unique_date_column} values.")


def integrate_datasets(
    usd_php: pd.DataFrame,
    ph_inflation_monthly: pd.DataFrame,
    us_inflation_monthly: pd.DataFrame,
    wti: pd.DataFrame,
) -> pd.DataFrame:
    """Integrate weekly exchange-rate/oil data with monthly inflation values."""
    validate_source(
        usd_php,
        "USD/PHP weekly",
        ["week_start_date", "week_ending_date", "usd_php", "ma7"],
        "week_ending_date",
    )
    validate_source(
        wti,
        "WTI weekly",
        ["week_start_date", "week_ending_date", "wti_price"],
        "week_ending_date",
    )
    validate_source(
        ph_inflation_monthly,
        "PH inflation monthly",
        ["date", "inflation_rate"],
        "date",
    )
    validate_source(
        us_inflation_monthly,
        "US inflation monthly",
        ["date", "inflation_rate"],
        "date",
    )

    # Make sure dates are parsed and ordered consistently.
    for df in (usd_php, wti):
        df.sort_values("week_ending_date", inplace=True)
    for df in (ph_inflation_monthly, us_inflation_monthly):
        df.sort_values("date", inplace=True)

    # USD/PHP and WTI must represent exactly matching Monday-Sunday weeks.
    usd_week_keys = set(
        map(
            tuple,
            usd_php[["week_start_date", "week_ending_date"]].itertuples(
                index=False, name=None
            ),
        )
    )
    wti_week_keys = set(
        map(
            tuple,
            wti[["week_start_date", "week_ending_date"]].itertuples(
                index=False, name=None
            ),
        )
    )
    print("\nWeekly date alignment:")
    print(f"  USD/PHP weeks: {len(usd_week_keys)}")
    print(f"  WTI weeks:     {len(wti_week_keys)}")
    print(f"  Matching:      {len(usd_week_keys & wti_week_keys)}")
    print(f"  USD/PHP only:  {len(usd_week_keys - wti_week_keys)}")
    print(f"  WTI only:      {len(wti_week_keys - usd_week_keys)}")

    # Follow Notebook 05: retain only weeks shared by both weekly datasets.
    weekly = pd.merge(
        usd_php,
        wti,
        on=["week_start_date", "week_ending_date"],
        how="inner",
        validate="one_to_one",
    )

    # Merge monthly inflation based on the calendar month of the week-ending date.
    weekly["month"] = weekly["week_ending_date"].dt.to_period("M")

    ph = ph_inflation_monthly[["date", "inflation_rate"]].copy()
    ph["month"] = ph["date"].dt.to_period("M")
    ph = ph[["month", "inflation_rate"]].rename(
        columns={"inflation_rate": "ph_inflation"}
    )

    us = us_inflation_monthly[["date", "inflation_rate"]].copy()
    us["month"] = us["date"].dt.to_period("M")
    us = us[["month", "inflation_rate"]].rename(
        columns={"inflation_rate": "us_inflation"}
    )

    weekly = weekly.merge(ph, on="month", how="left", validate="many_to_one")
    weekly = weekly.merge(us, on="month", how="left", validate="many_to_one")
    weekly = weekly.drop(columns=["month"])

    # Match the expected column order for Notebook 06 and the trained models.
    missing_final_columns = [
        column for column in FINAL_COLUMNS if column not in weekly.columns
    ]
    if missing_final_columns:
        raise ValueError(
            f"Integrated data is missing required columns: {missing_final_columns}"
        )

    weekly = (
        weekly[FINAL_COLUMNS]
        .sort_values("week_ending_date")
        .reset_index(drop=True)
    )

    return weekly


def validate_integrated_dataset(weekly: pd.DataFrame) -> None:
    """Run quality checks without hard-coding the historical row count."""
    if weekly.empty:
        raise ValueError("Integrated weekly dataset is empty.")

    if list(weekly.columns) != FINAL_COLUMNS:
        raise ValueError(
            f"Unexpected columns/order: {weekly.columns.tolist()}"
        )

    if weekly.duplicated().any():
        raise ValueError("Duplicate full rows detected in integrated dataset.")
    if weekly["week_ending_date"].duplicated().any():
        raise ValueError("Duplicate week-ending dates detected.")
    if not weekly["week_ending_date"].is_monotonic_increasing:
        raise ValueError("Integrated dataset is not in chronological order.")

    date_columns = ["week_start_date", "week_ending_date"]
    if weekly[date_columns].isna().any().any():
        raise ValueError("Missing weekly dates detected.")
    if not (
        weekly["week_ending_date"] - weekly["week_start_date"]
    ).eq(pd.Timedelta(days=6)).all():
        raise ValueError("Some weekly periods do not span Monday through Sunday.")
    if not (weekly["week_start_date"].dt.dayofweek == 0).all():
        raise ValueError("Some week_start_date values are not Mondays.")
    if not (weekly["week_ending_date"].dt.dayofweek == 6).all():
        raise ValueError("Some week_ending_date values are not Sundays.")

    numeric_columns = [
        "usd_php",
        "ma7",
        "wti_price",
        "ph_inflation",
        "us_inflation",
    ]
    for column in numeric_columns:
        weekly[column] = pd.to_numeric(weekly[column], errors="coerce")

    # MA7 is expected to be missing for the first six weeks only.
    if weekly["ma7"].isna().sum() != min(6, len(weekly)):
        raise ValueError(
            "Unexpected MA7 missing count: "
            f"{weekly['ma7'].isna().sum()}. Expected {min(6, len(weekly))}."
        )

    # The other model features must be present for every integrated week.
    required_nonmissing = [
        "usd_php",
        "wti_price",
        "ph_inflation",
        "us_inflation",
    ]
    missing_counts = weekly[required_nonmissing].isna().sum()
    if missing_counts.any():
        raise ValueError(
            "Missing required feature values detected:\n"
            f"{missing_counts[missing_counts > 0].to_string()}\n"
            "Check source coverage and month alignment before forecasting."
        )

    for column in numeric_columns:
        values = weekly[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Infinite or non-finite numeric values detected in {column}."
            )

    print("\nAll integration validation checks passed.")
    print("Integrated shape:", weekly.shape)
    print("Missing values:\n", weekly.isna().sum())


def main() -> None:
    """Execute integration and save the final CSV in output/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    usd_php, ph_inflation, us_inflation, wti = read_inputs()
    integrated = integrate_datasets(
        usd_php=usd_php,
        ph_inflation_monthly=ph_inflation,
        us_inflation_monthly=us_inflation,
        wti=wti,
    )
    validate_integrated_dataset(integrated)

    integrated.to_csv(INTEGRATED_FILE, index=False, date_format="%Y-%m-%d")

    print("\nIntegrated dataset saved successfully:")
    print(f"  Path: {INTEGRATED_FILE}")
    print(f"  Rows: {len(integrated)}")
    print(f"  Columns: {len(integrated.columns)}")
    print(f"  Date range: {integrated['week_ending_date'].min().date()} "
          f"to {integrated['week_ending_date'].max().date()}")


if __name__ == "__main__":
    main()
