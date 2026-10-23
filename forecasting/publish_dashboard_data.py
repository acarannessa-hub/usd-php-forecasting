"""Publish the dashboard data tabs to the same Google Sheet as the forecasts.

Run from the project root, AFTER build_prediction_dataset.py, predict.py and
publish_forecasts.py:
    python .\\forecasting\\publish_dashboard_data.py
    python .\\forecasting\\publish_dashboard_data.py --backfill-weeks 104
    python .\\forecasting\\publish_dashboard_data.py --backfill-integrated   (one time, local)

Tabs (created automatically if missing):
    Actuals      one row per COMPLETE week (week_ending_date, usd_php, ma7,
                 wti_price, ph_inflation, us_inflation). Upserted from
                 output/prediction_dataset.csv. Existing weeks are updated in
                 place (e.g. a carried-forward inflation value is replaced once
                 the real value is published).
    Evaluation   DERIVED, rewritten every run: each past forecast joined with
                 the actual rate -> error, abs error, % error, beat-naive,
                 direction hit.
    Run_Log      one row per run: data freshness and carried-forward inflation.
    Latest       DERIVED, rewritten every run: the newest complete week, the week
                 before it and the change (for Looker Studio scorecards).

The Forecasts tab is only READ here; publish_forecasts.py still owns it.
Evaluation marks each forecast made_in_advance (before the target week's
Friday close). Filter on made_in_advance = TRUE for an honest accuracy view;
late/back-filled runs are still listed but flagged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))

PREDICTION_FILE = ROOT / "output" / "prediction_dataset.csv"
META_FILE = ROOT / "output" / "prediction_dataset_meta.json"
FULL_HISTORY_FILE = ROOT / "output" / "usd_php_weekly_full_history.csv"
INTEGRATED_FILE = ROOT / "output" / "integrated_weekly_dataset.csv"
LATEST_HEADERS = ["latest_week_ending", "latest_usd_php", "previous_usd_php",
                  "weekly_change", "weekly_change_pct"]

NAIVE_ID = "model_0_naive_baseline"

ACTUAL_HEADERS = ["week_ending_date", "usd_php", "ma7", "wti_price",
                  "ph_inflation", "us_inflation"]
RUN_LOG_HEADERS = ["run_date", "as_of", "latest_complete_week_ending",
                   "forecast_week_ending", "weeks_behind_calendar",
                   "ph_inflation_latest_published_month",
                   "us_inflation_latest_published_month",
                   "ph_inflation_carried_forward_months",
                   "us_inflation_carried_forward_months"]



# ----------------------------------------------------------- pure logic ----
def load_actuals(path: Path = PREDICTION_FILE) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = [c for c in ["week_ending_date"] + ACTUAL_HEADERS[1:] if c not in data.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    out = data[ACTUAL_HEADERS].copy()
    out["week_ending_date"] = pd.to_datetime(out["week_ending_date"]).dt.strftime("%Y-%m-%d")
    return out


def load_backfill(weeks: int, path: Path = FULL_HISTORY_FILE) -> pd.DataFrame:
    """Older weeks for longer charts (usd_php + ma7 only; other fields blank)."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run the full-history preprocessing first.")
    data = pd.read_csv(path, parse_dates=["week_ending_date"]).sort_values("week_ending_date")
    data = data.tail(weeks)
    out = pd.DataFrame({"week_ending_date": data["week_ending_date"].dt.strftime("%Y-%m-%d"),
                        "usd_php": data["usd_php"], "ma7": data["ma7"]})
    for column in ACTUAL_HEADERS[3:]:
        out[column] = np.nan
    return out[ACTUAL_HEADERS]


def load_backfill_integrated(path: Path = INTEGRATED_FILE) -> pd.DataFrame:
    """All weeks of the integrated training dataset with every Actuals column."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found.")
    data = pd.read_csv(path)
    missing = [c for c in ACTUAL_HEADERS if c not in data.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    out = data[ACTUAL_HEADERS].copy()
    out["week_ending_date"] = pd.to_datetime(out["week_ending_date"]).dt.strftime("%Y-%m-%d")
    return out


def build_latest(actuals: pd.DataFrame) -> pd.DataFrame:
    """One row: newest complete week and the change from the week before it."""
    a = actuals.copy()
    a["week_ending_date"] = pd.to_datetime(a["week_ending_date"])
    a["usd_php"] = pd.to_numeric(a["usd_php"], errors="coerce")
    a = a.dropna(subset=["usd_php"]).sort_values("week_ending_date")
    if a.empty:
        return pd.DataFrame()
    latest = a.iloc[-1]
    # Only the directly preceding week counts; never skip over a gap.
    prev = a[a["week_ending_date"] == latest["week_ending_date"] - pd.Timedelta(days=7)]
    previous = float(prev["usd_php"].iloc[0]) if not prev.empty else np.nan
    change = float(latest["usd_php"]) - previous
    return pd.DataFrame([{
        "latest_week_ending": latest["week_ending_date"].strftime("%Y-%m-%d"),
        "latest_usd_php": float(latest["usd_php"]),
        "previous_usd_php": previous,
        "weekly_change": change,
        "weekly_change_pct": change / previous if previous == previous else np.nan,
    }], columns=LATEST_HEADERS)


def build_evaluation(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    if forecasts.empty or actuals.empty:
        return pd.DataFrame()
    f = forecasts.copy()
    f["forecast_week_ending"] = pd.to_datetime(f["forecast_week_ending"])
    f["forecast_run_date"] = pd.to_datetime(f["forecast_run_date"])
    f["predicted_usd_php"] = pd.to_numeric(f["predicted_usd_php"], errors="coerce")
    f = f.dropna(subset=["forecast_week_ending", "predicted_usd_php"])
    f["forecast_week_start"] = f["forecast_week_ending"] - pd.Timedelta(days=6)

    a = actuals.copy()
    a["week_ending_date"] = pd.to_datetime(a["week_ending_date"])
    rate = a.set_index("week_ending_date")["usd_php"].astype(float)

    f["actual_usd_php"] = f["forecast_week_ending"].map(rate)
    f["prior_actual_usd_php"] = (f["forecast_week_ending"] - pd.Timedelta(days=7)).map(rate)
    f = f.dropna(subset=["actual_usd_php"]).copy()   # only forecasts whose week is known
    if f.empty:
        return pd.DataFrame()

    # In advance = made before the target week's Friday close (Sunday - 2 days).
    # The pipeline only ever uses COMPLETE weeks before the target week, so
    # there is no data leakage; this just excludes forecasts produced after the
    # answer was already public (late runs / back-fills).
    f["made_in_advance"] = f["forecast_run_date"] < f["forecast_week_ending"] - pd.Timedelta(days=2)
    f["error"] = f["predicted_usd_php"] - f["actual_usd_php"]
    f["abs_error"] = f["error"].abs()
    f["pct_error"] = f["error"] / f["actual_usd_php"] * 100

    naive = (f[f["model_id"] == NAIVE_ID].drop_duplicates("forecast_week_ending", keep="last")
             .set_index("forecast_week_ending")["predicted_usd_php"])
    f["naive_predicted_usd_php"] = f["forecast_week_ending"].map(naive)
    f["naive_abs_error"] = (f["naive_predicted_usd_php"] - f["actual_usd_php"]).abs()
    is_naive = f["model_id"] == NAIVE_ID
    f["beat_naive"] = np.where(is_naive | f["naive_abs_error"].isna(), np.nan,
                               (f["abs_error"] < f["naive_abs_error"]).astype(float))

    pred_move = np.sign(f["predicted_usd_php"] - f["prior_actual_usd_php"])
    real_move = np.sign(f["actual_usd_php"] - f["prior_actual_usd_php"])
    valid = f["prior_actual_usd_php"].notna() & (pred_move != 0) & (real_move != 0)
    f["direction_correct"] = np.where(valid, (pred_move == real_move).astype(float), np.nan)

    columns = ["forecast_week_ending", "forecast_week_start", "forecast_run_date",
               "made_in_advance", "model_id", "model_name", "predicted_usd_php",
               "actual_usd_php", "prior_actual_usd_php", "error", "abs_error", "pct_error",
               "naive_predicted_usd_php", "beat_naive", "direction_correct"]
    f = f.sort_values(["forecast_week_ending", "model_id"])[columns].copy()
    for column in ["forecast_week_ending", "forecast_week_start", "forecast_run_date"]:
        f[column] = f[column].dt.strftime("%Y-%m-%d")
    return f.reset_index(drop=True)


# ------------------------------------------------------------ sheet I/O ---
def sheet_date(value) -> str:
    """Date cell -> 'YYYY-MM-DD', whatever the sheet's display format/locale is.

    Reads use UNFORMATTED_VALUE, so date cells arrive as serial numbers
    (days since 1899-12-30); plain-text cells arrive as the ISO text we wrote.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 20000 < value < 80000:
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(value))).strftime("%Y-%m-%d")
    text = str(value).strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    return parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else text


def read_values(ws) -> list[list]:
    values = ws.get_all_values(value_render_option="UNFORMATTED_VALUE")
    width = max((len(r) for r in values), default=0)
    return [r + [""] * (width - len(r)) for r in values]   # pad ragged rows


def clean_cell(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def ensure_worksheet(spreadsheet, title: str, headers: list[str]):
    import gspread

    try:
        ws = spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=title, rows=1000, cols=max(len(headers), 10))
        ws.update(range_name="A1", values=[headers])
        print(f"Created worksheet: {title}")
        return ws
    current = ws.row_values(1)
    if not current:
        ws.update(range_name="A1", values=[headers])
    elif current != headers:
        raise ValueError(f"{title} headers do not match.\nExpected: {headers}\nFound: {current}")
    return ws


def upsert_rows(ws, headers: list[str], rows: list[list], key_columns: list[int],
                update_existing: bool = True) -> tuple[int, int]:
    """Insert rows by key; update existing rows in place. Returns (added, updated)."""
    existing = read_values(ws)
    index = {}
    for number, row in enumerate(existing[1:], start=2):
        padded = row + [""] * (len(headers) - len(row))
        index[tuple(sheet_date(padded[i]) for i in key_columns)] = number

    to_append, updates = [], []
    last_col = chr(ord("A") + len(headers) - 1)
    for row in rows:
        row = [clean_cell(v) for v in row]
        key = tuple(sheet_date(row[i]) for i in key_columns)
        if key in index:
            if update_existing:
                updates.append({"range": f"A{index[key]}:{last_col}{index[key]}", "values": [row]})
        else:
            to_append.append(row)
            index[key] = -1
    if updates:
        ws.batch_update(updates, value_input_option="USER_ENTERED")
    if to_append:
        ws.append_rows(to_append, value_input_option="USER_ENTERED")
    return len(to_append), len(updates)


def write_table(ws, df: pd.DataFrame, headers_if_empty: list[str]) -> None:
    ws.clear()
    if df.empty:
        ws.update(range_name="A1", values=[headers_if_empty])
        return
    body = [[clean_cell(v) for v in row] for row in df.astype(object).values.tolist()]
    ws.update(range_name="A1", values=[list(df.columns)] + body, value_input_option="USER_ENTERED")


def read_forecasts(ws) -> pd.DataFrame:
    values = read_values(ws)
    if len(values) < 2:
        return pd.DataFrame()
    data = pd.DataFrame(values[1:], columns=values[0])
    for column in ["forecast_run_date", "forecast_week_ending"]:
        data[column] = data[column].map(sheet_date)
    return data


def read_actuals(ws) -> pd.DataFrame:
    values = read_values(ws)
    if len(values) < 2:
        return pd.DataFrame(columns=ACTUAL_HEADERS)
    data = pd.DataFrame(values[1:], columns=values[0])
    data["week_ending_date"] = data["week_ending_date"].map(sheet_date)
    for column in ACTUAL_HEADERS[1:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data.dropna(subset=["usd_php"])


def run_log_row(meta: dict, run_date: str) -> list:
    join = lambda key: ";".join(meta.get(key, []))
    return [run_date, meta.get("as_of", ""), meta.get("latest_complete_week_ending", ""),
            meta.get("forecast_week_ending", ""), meta.get("weeks_behind_calendar", ""),
            meta.get("ph_inflation_latest_published_month", ""),
            meta.get("us_inflation_latest_published_month", ""),
            join("ph_inflation_carried_forward_months"),
            join("us_inflation_carried_forward_months")]


def publish(backfill_weeks: int = 0, backfill_integrated: bool = False) -> None:
    from datetime import date

    from publish_forecasts import connect_worksheet

    spreadsheet, forecasts_ws = connect_worksheet()
    run_date = date.today().isoformat()

    actuals_ws = ensure_worksheet(spreadsheet, "Actuals", ACTUAL_HEADERS)
    if backfill_integrated:
        added, _ = upsert_rows(actuals_ws, ACTUAL_HEADERS,
                               load_backfill_integrated().values.tolist(), [0],
                               update_existing=False)
        print(f"Backfill (integrated dataset): {added} older week(s) added to Actuals.")
    if backfill_weeks:
        added, _ = upsert_rows(actuals_ws, ACTUAL_HEADERS,
                               load_backfill(backfill_weeks).values.tolist(), [0],
                               update_existing=False)
        print(f"Backfill: {added} older week(s) added to Actuals.")
    latest = load_actuals()
    added, updated = upsert_rows(actuals_ws, ACTUAL_HEADERS, latest.values.tolist(), [0])
    print(f"Actuals: {added} added, {updated} updated.")

    forecasts_df = read_forecasts(forecasts_ws)
    actuals_df = read_actuals(actuals_ws)
    evaluation = build_evaluation(forecasts_df, actuals_df)

    # Derived tab for the dashboard (rewritten every run; nothing to maintain by hand).
    latest_df = build_latest(actuals_df)
    write_table(ensure_worksheet_blank(spreadsheet, "Latest"), latest_df, LATEST_HEADERS)
    if not latest_df.empty:
        print(f"Latest: week ending {latest_df['latest_week_ending'].iloc[0]}, "
              f"USD/PHP {latest_df['latest_usd_php'].iloc[0]:.3f}")

    # Diagnostics: shows WHY Evaluation is empty.
    print("\n--- Diagnostics ---")
    print(f"Forecast rows read: {len(forecasts_df)}"
          + (f" | forecast weeks {forecasts_df['forecast_week_ending'].min()} to "
             f"{forecasts_df['forecast_week_ending'].max()}" if len(forecasts_df) else ""))
    print(f"Actual weeks read: {len(actuals_df)}"
          + (f" | actual weeks {actuals_df['week_ending_date'].min()} to "
             f"{actuals_df['week_ending_date'].max()}" if len(actuals_df) else ""))
    if len(forecasts_df) and len(actuals_df):
        matched = forecasts_df["forecast_week_ending"].isin(actuals_df["week_ending_date"]).sum()
        print(f"Forecast rows whose week already has an actual: {matched}")
    print("-------------------\n")
    eval_headers = ["forecast_week_ending", "model_id", "predicted_usd_php", "actual_usd_php"]
    write_table(ensure_worksheet_blank(spreadsheet, "Evaluation"), evaluation, eval_headers)
    print(f"Evaluation: {len(evaluation)} forecast row(s) with a known actual.")
    if evaluation.empty:
        print("Evaluation is empty: no forecast week has a known actual yet (it fills in as weeks complete).")

    if META_FILE.is_file():
        meta = json.loads(META_FILE.read_text())
        log_ws = ensure_worksheet(spreadsheet, "Run_Log", RUN_LOG_HEADERS)
        upsert_rows(log_ws, RUN_LOG_HEADERS, [run_log_row(meta, run_date)], [0, 2])
        print("Run_Log updated.")


def ensure_worksheet_blank(spreadsheet, title: str):
    """Derived tabs are rewritten each run, so no header check is needed."""
    import gspread

    try:
        return spreadsheet.worksheet(title)
    except gspread.WorksheetNotFound:
        print(f"Created worksheet: {title}")
        return spreadsheet.add_worksheet(title=title, rows=1000, cols=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish dashboard data tabs")
    parser.add_argument("--backfill-weeks", type=int, default=0,
                        help="Also add this many older weeks to Actuals (needs the full-history CSV)")
    parser.add_argument("--backfill-integrated", action="store_true",
                        help="One time, local: add every week of output/integrated_weekly_dataset.csv "
                             "(with WTI and inflation) to Actuals")
    args = parser.parse_args()
    publish(args.backfill_weeks, args.backfill_integrated)
