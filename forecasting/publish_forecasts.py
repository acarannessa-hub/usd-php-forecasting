"""Publish weekly USD/PHP forecasts to Google Sheets without duplicate rows.

Run from the project root:
    python .\\forecasting\\publish_forecasts.py

Reads output/weekly_forecasts.csv and writes to the Forecasts worksheet.
A row is uniquely identified by (forecast_week_ending, model_id). If that
forecast already exists, its values are updated in place instead of duplicated,
EXCEPT when the existing row was made in advance (before the target week's
Friday close): that original forecast and its run date are kept, so a re-run
for the same week (e.g. while a data source lags) cannot turn a genuine
advance forecast into a "late" one.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import gspread
import pandas as pd
from dotenv import load_dotenv
from google.oauth2.service_account import Credentials

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "output" / "weekly_forecasts.csv"
EXPECTED_HEADERS = [
    "forecast_run_date",
    "forecast_week_ending",
    "model_id",
    "model_name",
    "predicted_usd_php",
]
REQUIRED_CSV_COLUMNS = ["forecast_week_ending", "model_id", "model_name", "predicted_usd_php"]


def made_in_advance(run_date_text, week_ending_text) -> bool:
    """True if the forecast was run before the target week's Friday close."""
    run = pd.to_datetime(str(run_date_text).strip(), format="%Y-%m-%d", errors="coerce")
    week = pd.to_datetime(str(week_ending_text).strip(), format="%Y-%m-%d", errors="coerce")
    return bool(pd.notna(run) and pd.notna(week) and run < week - pd.Timedelta(days=2))


def connect_worksheet():
    load_dotenv(ROOT / ".env")
    credentials_value = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    spreadsheet_id = os.getenv("GOOGLE_SHEET_ID")
    if not credentials_value or not spreadsheet_id:
        raise ValueError(
            "Missing GOOGLE_APPLICATION_CREDENTIALS or GOOGLE_SHEET_ID in project .env."
        )

    credentials_path = Path(credentials_value)
    if not credentials_path.is_absolute():
        credentials_path = ROOT / credentials_path
    if not credentials_path.is_file():
        raise FileNotFoundError(f"Service-account credentials not found: {credentials_path}")

    credentials = Credentials.from_service_account_file(
        str(credentials_path),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    client = gspread.authorize(credentials)
    spreadsheet = client.open_by_key(spreadsheet_id)
    worksheet = spreadsheet.worksheet("Forecasts")
    return spreadsheet, worksheet


def load_forecasts() -> pd.DataFrame:
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"Forecast CSV not found: {CSV_PATH}. Run predict.py first.")

    forecasts = pd.read_csv(CSV_PATH)
    missing = [column for column in REQUIRED_CSV_COLUMNS if column not in forecasts.columns]
    if missing:
        raise ValueError(f"Forecast CSV is missing required columns: {missing}")
    if forecasts.empty:
        raise ValueError("Forecast CSV has no rows; nothing to publish.")
    if forecasts[REQUIRED_CSV_COLUMNS].isna().any().any():
        raise ValueError("Forecast CSV contains missing values in required columns.")
    if forecasts["model_id"].duplicated().any():
        duplicates = forecasts.loc[forecasts["model_id"].duplicated(), "model_id"].tolist()
        raise ValueError(f"Forecast CSV contains duplicate model IDs: {duplicates}")

    forecasts["predicted_usd_php"] = pd.to_numeric(
        forecasts["predicted_usd_php"], errors="raise"
    )
    if not forecasts["predicted_usd_php"].map(pd.notna).all():
        raise ValueError("Forecast CSV contains invalid prediction values.")

    run_date = date.today().isoformat()
    forecasts.insert(0, "forecast_run_date", run_date)
    return forecasts[EXPECTED_HEADERS].copy()


def publish() -> None:
    forecasts = load_forecasts()
    spreadsheet, worksheet = connect_worksheet()

    current_headers = worksheet.row_values(1)
    # The first five columns must match exactly. Extra columns to the RIGHT
    # (e.g. a helper column such as is_latest) are allowed and never modified:
    # this script only writes columns A:E.
    if current_headers[:len(EXPECTED_HEADERS)] != EXPECTED_HEADERS:
        raise ValueError(
            "The Forecasts worksheet headers do not match the expected columns.\n"
            f"Expected (columns A-E): {EXPECTED_HEADERS}\nFound: {current_headers}\n"
            "Please correct row 1 before publishing."
        )
    extra_columns = current_headers[len(EXPECTED_HEADERS):]
    if extra_columns:
        print(f"NOTE: extra column(s) to the right are left untouched: {extra_columns}")

    existing_values = worksheet.get_all_values()
    # Key existing rows by forecast week + model. Use the last occurrence if the
    # sheet already contains historical duplicates; this script won't add more.
    existing_rows: dict[tuple[str, str], int] = {}
    existing_run_dates: dict[tuple[str, str], str] = {}
    for row_number, row in enumerate(existing_values[1:], start=2):
        if len(row) >= 3 and row[1].strip() and row[2].strip():
            existing_rows[(row[1].strip(), row[2].strip())] = row_number
            existing_run_dates[(row[1].strip(), row[2].strip())] = row[0]

    kept_in_advance = 0

    to_append = []
    to_update = []
    for record in forecasts.to_dict(orient="records"):
        week = str(record["forecast_week_ending"]).strip()
        model_id = str(record["model_id"]).strip()
        prediction = float(record["predicted_usd_php"])
        if not pd.notna(prediction):
            raise ValueError(f"Non-finite forecast for {model_id}.")
        row = [
            str(record["forecast_run_date"]),
            week,
            model_id,
            str(record["model_name"]),
            f"{prediction:.6f}",
        ]
        key = (week, model_id)
        if key in existing_rows:
            if made_in_advance(existing_run_dates[key], week):
                kept_in_advance += 1  # keep the original advance forecast untouched
            else:
                to_update.append((existing_rows[key], row))
        else:
            to_append.append(row)

    for row_number, row in to_update:
        worksheet.update(range_name=f"A{row_number}:E{row_number}", values=[row])
    if to_append:
        worksheet.append_rows(to_append, value_input_option="USER_ENTERED")

    print("Forecast publishing completed.")
    print(f"Spreadsheet: {spreadsheet.title}")
    print(f"Worksheet: {worksheet.title}")
    print("Forecast week(s) ending: "
          + ", ".join(sorted(forecasts["forecast_week_ending"].astype(str).unique())))
    print(f"Rows added: {len(to_append)}")
    print(f"Existing rows updated: {len(to_update)}")
    print(f"Advance forecasts kept unchanged: {kept_in_advance}")
    print(f"Total forecasts processed: {len(forecasts)}")


if __name__ == "__main__":
    publish()
