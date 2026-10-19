import os
from pathlib import Path

import numpy as np
import pandas as pd
import time
import requests


START_DATE = pd.Timestamp("2016-10-01")
END_DATE = pd.Timestamp.today().normalize()

EIA_URL = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
SERIES_ID = "RWTC"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
DAILY_OUTPUT = OUTPUT_DIR / "wti_daily_cleaned.csv"
WEEKLY_OUTPUT = OUTPUT_DIR / "wti_weekly_preprocessed.csv"


PAGE_LENGTH = 5000
MAX_ATTEMPTS = 5
RETRY_STATUS = (429, 500, 502, 503, 504)
# (connect timeout, read timeout) in seconds.
TIMEOUT = (10, 30)


def _redact(text: object, api_key: str) -> str:
    """Remove the API key from any text that may be printed or raised."""
    return str(text).replace(api_key, "***")


def _get_page(session: requests.Session, params: dict, api_key: str) -> dict:
    """GET one EIA page with retries/backoff; never leaks the API key."""
    last_error = "unknown error"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(EIA_URL, params=params, timeout=TIMEOUT)
        except requests.RequestException as exc:
            # requests puts the full URL (including api_key) in some messages.
            last_error = f"{type(exc).__name__}: {_redact(exc, api_key)}"
        else:
            if response.status_code == 200:
                return response.json()
            body = _redact(response.text[:300], api_key)
            last_error = f"HTTP {response.status_code}: {body}"
            if response.status_code not in RETRY_STATUS:
                # 400/401/403 etc. will not fix themselves -- fail now.
                raise RuntimeError(f"EIA request rejected ({last_error})")

        print(f"EIA request failed (attempt {attempt}/{MAX_ATTEMPTS}): {last_error}")
        if attempt < MAX_ATTEMPTS:
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(
        f"Failed to fetch WTI data after {MAX_ATTEMPTS} attempts: {last_error}"
    )


def fetch_wti(
    api_key: str,
    start: pd.Timestamp = START_DATE,
    end: pd.Timestamp = END_DATE,
) -> pd.DataFrame:
    """Fetch daily WTI spot-price observations from the EIA API.

    start/end default to the full study period used for training; the
    prediction workflow passes a short recent window instead.
    """
    params = {
        "api_key": api_key,
        "frequency": "daily",
        "data[0]": "value",
        "facets[series][]": SERIES_ID,
        # EIA expects plain YYYY-MM-DD. Passing a pandas Timestamp sends
        # "YYYY-MM-DD 00:00:00", a malformed value that can trigger HTTP 500.
        "start": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end": pd.Timestamp(end).strftime("%Y-%m-%d"),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "offset": 0,
        "length": PAGE_LENGTH,
    }

    raw_records: list[dict] = []
    response_data: dict = {}
    session = requests.Session()
    while True:
        payload = _get_page(session, params, api_key)
        if "error" in payload:
            raise ValueError(f"EIA API error: {_redact(payload['error'], api_key)}")

        response_data = payload.get("response", {})
        page = response_data.get("data", [])
        raw_records.extend(page)

        total = int(response_data.get("total", len(raw_records)))
        if not page or len(raw_records) >= total:
            break
        params["offset"] += PAGE_LENGTH

    if not raw_records:
        raise ValueError(
            "EIA returned no WTI observations. Check the API response, "
            "API key, series ID, and requested date range."
        )

    raw = pd.DataFrame(raw_records)

    required_columns = ["period", "value"]
    missing_columns = [
        col for col in required_columns if col not in raw.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required EIA columns: {missing_columns}"
        )

    print("Successfully retrieved WTI data from EIA.")
    print("Raw dataset shape:", raw.shape)
    print("Frequency:", response_data.get("frequency"))
    print("Series:", response_data.get("description"))
    print("Raw date coverage:", raw["period"].min(), "to", raw["period"].max())

    return raw


def clean_daily_data(
    raw: pd.DataFrame,
    start_date: pd.Timestamp = START_DATE,
    end_date: pd.Timestamp = END_DATE,
) -> pd.DataFrame:
    """Clean and validate daily WTI observations."""
    wti = raw[["period", "value"]].copy().rename(
        columns={"period": "date", "value": "wti_price"}
    )

    wti["date"] = pd.to_datetime(wti["date"], errors="coerce")
    wti["wti_price"] = pd.to_numeric(wti["wti_price"], errors="coerce")

    # Remove invalid dates before applying the study-period filter.
    wti = wti.dropna(subset=["date"]).copy()
    wti = wti[wti["date"].between(start_date, end_date)].copy()

    invalid_price_rows = wti[wti["wti_price"].isna()]
    if not invalid_price_rows.empty:
        print(
            f"Removing {len(invalid_price_rows)} row(s) with missing or "
            "non-numeric WTI prices."
        )
        wti = wti.dropna(subset=["wti_price"]).copy()

    non_finite_mask = ~np.isfinite(wti["wti_price"].astype(float))
    if non_finite_mask.any():
        print(f"Removing {int(non_finite_mask.sum())} non-finite WTI price row(s).")
        wti = wti.loc[~non_finite_mask].copy()

    # Keep one record per date if the API ever returns duplicate dates.
    duplicate_count = int(wti["date"].duplicated().sum())
    if duplicate_count:
        print(f"Removing {duplicate_count} duplicate date row(s), keeping last.")
        wti = wti.drop_duplicates(subset=["date"], keep="last")

    wti = wti.sort_values("date").reset_index(drop=True)

    if wti.empty:
        raise ValueError("No valid daily WTI observations remain after cleaning.")

    if wti["date"].duplicated().any():
        raise ValueError("Duplicate dates remain in the cleaned daily dataset.")

    if wti["wti_price"].isna().any():
        raise ValueError("Missing WTI prices remain in the cleaned daily dataset.")

    if not np.isfinite(wti["wti_price"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite WTI prices remain after cleaning.")

    print("\nDaily WTI cleaning complete.")
    print("Cleaned daily shape:", wti.shape)
    print("Date coverage:", wti["date"].min().date(), "to", wti["date"].max().date())
    print("Missing values:\n", wti.isna().sum())

    return wti


def aggregate_weekly_data(
    daily: pd.DataFrame,
    start_date: pd.Timestamp = START_DATE,
    end_date: pd.Timestamp = END_DATE,
) -> pd.DataFrame:
    """
    Aggregate daily WTI to Monday-Sunday weeks using the last available
    daily observation in each week. Keep only full calendar weeks contained
    within the study period.
    """
    wti = daily.copy()
    wti["week_start_date"] = (
        wti["date"] - pd.to_timedelta(wti["date"].dt.weekday, unit="D")
    ).dt.normalize()
    wti["week_ending_date"] = wti["week_start_date"] + pd.Timedelta(days=6)

    weekly = (
        wti.sort_values("date")
        .groupby(["week_start_date", "week_ending_date"], as_index=False)
        .tail(1)
        .loc[:, ["week_start_date", "week_ending_date", "wti_price"]]
        .sort_values("week_ending_date")
        .reset_index(drop=True)
    )

    study_start = pd.Timestamp(start_date)
    study_end = pd.Timestamp(end_date)

    # A complete calendar week must start on/after the study start and
    # end on/before the study end.
    weekly = weekly[
        (weekly["week_start_date"] >= study_start)
        & (weekly["week_ending_date"] <= study_end)
    ].copy()

    if weekly.empty:
        raise ValueError("No complete calendar weeks remain after aggregation.")

    if weekly[["week_start_date", "week_ending_date"]].isna().any().any():
        raise ValueError("Missing week dates found in weekly WTI dataset.")

    if weekly["wti_price"].isna().any():
        raise ValueError("Missing WTI values found in weekly WTI dataset.")

    if weekly["week_ending_date"].duplicated().any():
        raise ValueError("Duplicate week-ending dates found in weekly WTI dataset.")

    # Check that week-start and week-ending dates follow Monday-Sunday.
    if not (weekly["week_start_date"].dt.weekday == 0).all():
        raise ValueError("Some weekly start dates are not Mondays.")
    if not (weekly["week_ending_date"].dt.weekday == 6).all():
        raise ValueError("Some weekly end dates are not Sundays.")

    weekly = weekly.sort_values("week_ending_date").reset_index(drop=True)

    print("\nWeekly WTI aggregation complete.")
    print("Weekly dataset shape:", weekly.shape)
    print(
        "Week-ending coverage:",
        weekly["week_ending_date"].min().date(),
        "to",
        weekly["week_ending_date"].max().date(),
    )
    print("Missing values:\n", weekly.isna().sum())

    return weekly


def main() -> None:
    """Run the full WTI preprocessing pipeline."""
    api_key = os.getenv("EIA_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "EIA_API_KEY is not set. In PowerShell, run:\n"
            '$env:EIA_API_KEY = "YOUR_EIA_API_KEY"\n'
            "Then run this script in the same terminal."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = fetch_wti(api_key)
    daily = clean_daily_data(raw)
    weekly = aggregate_weekly_data(daily)

    daily.to_csv(DAILY_OUTPUT, index=False, date_format="%Y-%m-%d")
    weekly.to_csv(
        WEEKLY_OUTPUT,
        index=False,
        date_format="%Y-%m-%d",
    )

    print("\nFiles saved successfully:")
    print(f"- {DAILY_OUTPUT} ({len(daily)} rows)")
    print(f"- {WEEKLY_OUTPUT} ({len(weekly)} rows)")


if __name__ == "__main__":
    main()
