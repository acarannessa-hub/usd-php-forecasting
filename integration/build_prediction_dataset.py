"""
Build a small, up-to-date INPUT dataset for inference only.

Output:
    output/prediction_dataset.csv        (exactly the latest 12 complete weeks;
                                          every input incl. WTI is complete)
    output/prediction_dataset_core.csv   (latest 12 complete weeks WITHOUT WTI:
                                          for models that do not use oil price;
                                          can end 1+ weeks later than the file
                                          above because WTI publishes late)
    output/prediction_dataset_meta.json  (audit info: windows, carried-forward
                                          inflation months, forecast week)

The full historical datasets (usd_php_weekly_preprocessed.csv,
wti_weekly_preprocessed.csv, integrated_weekly_dataset.csv, ...) are NOT read
or overwritten, so training and reproducibility are unaffected.

How it works (reuses the training-time preprocessing functions):
  1. Latest complete week = most recent Sunday on/before --as-of (default: today).
  2. Fetch/keep only a short recent window (26 weeks). 12 rows are needed by
     the models and MA7 needs 6 earlier weekly rows, so 18 weekly rows are
     the minimum; the extra weeks are a buffer for holiday gaps.
  3. USD/PHP and WTI are aggregated exactly like the full pipeline
     (Mon-Sun weeks, last observation of the week), MA7 is computed on the
     whole window, and only THEN is the dataset trimmed to the latest 12 rows.
  4. Weekly rows are inner-joined on (week_start_date, week_ending_date), and
     monthly inflation is matched on the calendar month of week_ending_date
     (Notebook 05 rule). For months not yet published, the latest PUBLISHED
     value is carried forward and recorded in the metadata file. Blank months
     inside the published history are never filled.

Run from the project root (PowerShell):
    $env:EIA_API_KEY = "<your key>"
    python .\\integration\\build_prediction_dataset.py
    python .\\integration\\build_prediction_dataset.py --as-of 2026-10-05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "preprocessing"))
sys.path.insert(0, str(PROJECT_ROOT / "integration"))

import fetch_ph_inflation  # noqa: E402
import fetch_us_inflation  # noqa: E402
import fetch_usd_php  # noqa: E402
import fetch_wti  # noqa: E402
from build_weekly_dataset import FINAL_COLUMNS  # noqa: E402  (training column order)

CORE_COLUMNS = [column for column in FINAL_COLUMNS if column != "wti_price"]

OUTPUT_DIR = PROJECT_ROOT / "output"
PREDICTION_FILE = OUTPUT_DIR / "prediction_dataset.csv"
CORE_PREDICTION_FILE = OUTPUT_DIR / "prediction_dataset_core.csv"
META_FILE = OUTPUT_DIR / "prediction_dataset_meta.json"

LOOKBACK = 12            # rows required by the models
MA_WINDOW = 7            # ma7 definition used in training
FETCH_WEEKS = 26         # recent window (>= LOOKBACK + MA_WINDOW - 1 = 18)
MAX_CARRY_MONTHS = 2     # unpublished inflation months we may carry forward


def latest_complete_week_end(as_of: pd.Timestamp) -> pd.Timestamp:
    """Most recent Sunday on or before as_of."""
    as_of = pd.Timestamp(as_of).normalize()
    return as_of - pd.Timedelta(days=(as_of.dayofweek + 1) % 7)


def window_bounds(as_of: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(Monday that opens the window, Sunday that closes the latest week)."""
    end = latest_complete_week_end(as_of)
    start = end - pd.Timedelta(days=6) - pd.Timedelta(weeks=FETCH_WEEKS - 1)
    return start, end


def guard_usd_php_daily(daily: pd.DataFrame) -> None:
    """Refuse values the training data never contained (placeholder rows)."""
    weekend = daily[daily["date"].dt.dayofweek >= 5]
    if not weekend.empty:
        raise ValueError(
            "USD/PHP source contains weekend-dated rates, which never occur "
            "in the historical data and look like placeholder/test entries: "
            + ", ".join(weekend["date"].dt.strftime("%Y-%m-%d").tolist())
            + ". Fix the source sheet, or use --as-of with a date before them."
        )
    whole = daily[daily["usd_php"] % 1 == 0]
    if not whole.empty:
        print(
            "WARNING: whole-number USD/PHP rate(s) in the recent window "
            "(possible placeholders): "
            + ", ".join(
                f"{d:%Y-%m-%d}={v:g}"
                for d, v in zip(whole["date"], whole["usd_php"])
            )
        )


def drop_unfinished_last_week(
    weekly: pd.DataFrame,
    daily: pd.DataFrame,
    name: str,
    allow_incomplete: bool,
) -> pd.DataFrame:
    """Drop the last week if its last observation is before Friday.

    A source that has only published Mon-Wed for the latest week would
    otherwise give a 'last observation of the week' that is not comparable to
    the training weeks. Weeks ending on a market holiday can also be dropped
    by this rule; --allow-incomplete-last-week overrides it.
    """
    if allow_incomplete or weekly.empty:
        return weekly
    week_end = weekly["week_ending_date"].iloc[-1]
    last_obs = daily.loc[daily["date"] <= week_end, "date"].max()
    if last_obs.dayofweek < 4:
        print(
            f"WARNING: {name}: week ending {week_end.date()} has data only "
            f"through {last_obs.date()} ({last_obs.day_name()}); treating it "
            "as incomplete and excluding it."
        )
        return weekly.iloc[:-1].copy()
    return weekly


def match_inflation(
    weekly: pd.DataFrame,
    monthly: pd.DataFrame,
    column: str,
    label: str,
    meta: dict,
) -> pd.DataFrame:
    """Add a monthly inflation column using the week-ending calendar month."""
    series = monthly.assign(month=monthly["date"].dt.to_period("M")).set_index(
        "month"
    )["inflation_rate"]
    last_published = series.index.max()  # contiguous, validated history
    months = weekly["week_ending_date"].dt.to_period("M")

    values, carried = [], []
    for month in months:
        if month <= last_published:
            if month not in series.index:
                raise ValueError(f"{label} inflation has no value for {month}.")
            values.append(float(series.loc[month]))
        else:
            gap = (month - last_published).n
            if gap > MAX_CARRY_MONTHS:
                raise ValueError(
                    f"{label} inflation is stale: latest published month is "
                    f"{last_published}, but a week ends in {month}. Update "
                    "the inflation source sheet."
                )
            values.append(float(series.loc[last_published]))
            carried.append(str(month))

    weekly[column] = values
    meta[f"{column}_latest_published_month"] = str(last_published)
    meta[f"{column}_carried_forward_months"] = sorted(set(carried))
    if carried:
        print(
            f"NOTE: {label} inflation for {sorted(set(carried))} is not "
            f"published yet; using the latest published value "
            f"({series.loc[last_published]} for {last_published})."
        )
    return weekly


def usd_php_weekly_window(
    usd_php_daily_all: pd.DataFrame,
    as_of: pd.Timestamp,
    allow_incomplete: bool,
) -> pd.DataFrame:
    """USD/PHP weekly rows (with MA7 on the whole window) for the recent window."""
    start, end = window_bounds(as_of)
    usd_daily = usd_php_daily_all[
        usd_php_daily_all["date"].between(start, end)
    ].copy()
    usd_daily = usd_daily.dropna(subset=["usd_php"])
    guard_usd_php_daily(usd_daily)
    usd_daily = fetch_usd_php.clean_daily_data(usd_daily)
    usd_weekly = fetch_usd_php.aggregate_weekly(usd_daily, start, end)
    return drop_unfinished_last_week(
        usd_weekly, usd_daily, "USD/PHP", allow_incomplete
    )


def build_core_frame(
    usd_php_daily_all: pd.DataFrame,
    ph_monthly: pd.DataFrame,
    us_monthly: pd.DataFrame,
    as_of: pd.Timestamp,
    allow_incomplete: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Latest 12 complete weeks WITHOUT the WTI column.

    Models 0-4 do not use oil price. WTI publishes late, so requiring it would
    hold these models back by a week. Nothing is filled in: every value is a
    published value, and the file only drops the WTI column.
    """
    weekly = usd_php_weekly_window(usd_php_daily_all, as_of, allow_incomplete)
    weekly = weekly[weekly["ma7"].notna()].reset_index(drop=True)
    if len(weekly) < LOOKBACK:
        raise ValueError(
            f"Only {len(weekly)} complete USD/PHP weeks with a valid MA7 are "
            f"available; {LOOKBACK} are required. Check the sources."
        )
    meta: dict = {}
    weekly = match_inflation(weekly, ph_monthly, "ph_inflation", "PH", meta)
    weekly = match_inflation(weekly, us_monthly, "us_inflation", "US", meta)
    frame = weekly[CORE_COLUMNS].tail(LOOKBACK).reset_index(drop=True)
    validate_prediction_frame(frame, CORE_COLUMNS)

    latest = frame["week_ending_date"].iloc[-1]
    expected_latest = latest_complete_week_end(as_of)
    core_meta = {
        "core_latest_complete_week_ending": str(latest.date()),
        "core_forecast_week_ending": str((latest + pd.Timedelta(days=7)).date()),
        "core_weeks_behind_calendar": int((expected_latest - latest).days // 7),
    }
    return frame, core_meta


def build_prediction_frame(
    usd_php_daily_all: pd.DataFrame,
    wti_daily: pd.DataFrame,
    ph_monthly: pd.DataFrame,
    us_monthly: pd.DataFrame,
    as_of: pd.Timestamp,
    allow_incomplete: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Pure function: all inputs are already-loaded data (no network)."""
    start, end = window_bounds(as_of)
    meta: dict = {
        "as_of": str(pd.Timestamp(as_of).date()),
        "window_start": str(start.date()),
        "window_end": str(end.date()),
    }

    # ---- USD/PHP: same cleaning + weekly aggregation + MA7 as training ----
    usd_weekly = usd_php_weekly_window(usd_php_daily_all, as_of, allow_incomplete)

    # ---- WTI: same cleaning + weekly aggregation as training ----
    wti_clean = wti_daily[wti_daily["date"].between(start, end)].copy()
    wti_weekly = fetch_wti.aggregate_weekly_data(wti_clean, start, end)
    wti_weekly = drop_unfinished_last_week(
        wti_weekly, wti_clean, "WTI", allow_incomplete
    )

    # ---- Align weeks exactly like Notebook 05 (inner join) ----
    weekly = pd.merge(
        usd_weekly,
        wti_weekly,
        on=["week_start_date", "week_ending_date"],
        how="inner",
        validate="one_to_one",
    ).sort_values("week_ending_date").reset_index(drop=True)

    # MA7 was computed on the whole window, so the first 6 rows are NaN and
    # are trimmed away here; the remaining rows have a full 7-week average.
    weekly = weekly[weekly["ma7"].notna()].reset_index(drop=True)
    if len(weekly) < LOOKBACK:
        raise ValueError(
            f"Only {len(weekly)} complete weeks with a valid MA7 are "
            f"available; {LOOKBACK} are required. Check the sources."
        )

    # ---- Monthly inflation (published values only) ----
    weekly = match_inflation(weekly, ph_monthly, "ph_inflation", "PH", meta)
    weekly = match_inflation(weekly, us_monthly, "us_inflation", "US", meta)

    frame = weekly[FINAL_COLUMNS].tail(LOOKBACK).reset_index(drop=True)
    validate_prediction_frame(frame)

    latest = frame["week_ending_date"].iloc[-1]
    expected_latest = latest_complete_week_end(as_of)
    lag_weeks = int((expected_latest - latest).days // 7)
    meta.update(
        latest_complete_week_ending=str(latest.date()),
        forecast_week_ending=str((latest + pd.Timedelta(days=7)).date()),
        weeks_behind_calendar=lag_weeks,
        first_row_week_ending=str(frame["week_ending_date"].iloc[0].date()),
    )
    if lag_weeks > 0:
        print(
            f"WARNING: latest usable week ends {latest.date()}, "
            f"{lag_weeks} week(s) before the latest calendar week "
            f"({expected_latest.date()}). A source has not published newer "
            "complete data yet."
        )
    return frame, meta


def validate_prediction_frame(frame: pd.DataFrame, columns: list[str] | None = None) -> None:
    columns = columns or FINAL_COLUMNS
    if list(frame.columns) != columns:
        raise ValueError(f"Unexpected columns/order: {list(frame.columns)}")
    if len(frame) != LOOKBACK:
        raise ValueError(f"Expected {LOOKBACK} rows, found {len(frame)}.")
    if not (frame["week_ending_date"].diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError("The 12 weeks are not consecutive (gap detected).")
    if not (frame["week_start_date"].dt.dayofweek == 0).all() or not (
        frame["week_ending_date"].dt.dayofweek == 6
    ).all():
        raise ValueError("Weeks must run Monday-Sunday.")
    numeric = frame[columns[2:]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite feature values in the 12 rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--as-of",
        default=None,
        help="Reference date YYYY-MM-DD (default: today). The latest complete "
        "week is the last Sunday on/before this date.",
    )
    parser.add_argument("--allow-incomplete-last-week", action="store_true")
    args = parser.parse_args()
    as_of = pd.Timestamp(args.as_of or pd.Timestamp.today()).normalize()

    try:  # optional: pick up EIA_API_KEY from the git-ignored .env
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "EIA_API_KEY is not set. In PowerShell run:\n"
            '$env:EIA_API_KEY = "<your EIA key>"'
        )

    start, end = window_bounds(as_of)
    print(f"Prediction window: {start.date()} to {end.date()} (as of {as_of.date()})")

    usd_all = fetch_usd_php.wide_calendar_to_daily(fetch_usd_php.load_source())
    wti_raw = fetch_wti.fetch_wti(api_key, start, end)
    wti_daily = fetch_wti.clean_daily_data(wti_raw, start, end)
    ph = fetch_ph_inflation.preprocess_ph_inflation(
        fetch_ph_inflation.load_source()
    )
    us = fetch_us_inflation.preprocess_us_inflation(
        fetch_us_inflation.load_source()
    )

    frame, meta = build_prediction_frame(
        usd_all, wti_daily, ph, us, as_of, args.allow_incomplete_last_week
    )

    core_frame, core_meta = build_core_frame(
        usd_all, ph, us, as_of, args.allow_incomplete_last_week
    )
    meta.update(core_meta)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PREDICTION_FILE, index=False, date_format="%Y-%m-%d")
    core_frame.to_csv(CORE_PREDICTION_FILE, index=False, date_format="%Y-%m-%d")
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nSaved: {PREDICTION_FILE}")
    print(f"Saved: {CORE_PREDICTION_FILE}")
    print(f"Saved: {META_FILE}")
    print(frame.to_string(index=False))
    print(f"\nAll-input data (Models 5-6): latest complete week ends "
          f"{meta['latest_complete_week_ending']}; forecast week ends "
          f"{meta['forecast_week_ending']}.")
    print(f"Core data without WTI (Models 0-4): latest complete week ends "
          f"{meta['core_latest_complete_week_ending']}; forecast week ends "
          f"{meta['core_forecast_week_ending']}.")


if __name__ == "__main__":
    main()
