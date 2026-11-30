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
    Forecast_View DERIVED, rewritten every run: the newest forecast of each model
                 (models can have different forecast weeks), with change vs its
                 last actual, Up/Down/Flat, a typical range and a data-freshness
                 note (Forecast page).
    Forecast_Trend DERIVED, rewritten every run: last 26 actual weeks plus the
                 coming forecast per model, for one "actual then forecast" line chart.
    Metrics      DERIVED, rewritten every run: fixed Backtest rows (notebook test
                 set) plus Live rows from real advance forecasts (Metrics page).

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
CORE_PREDICTION_FILE = ROOT / "output" / "prediction_dataset_core.csv"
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


def load_core_extra_weeks(full: pd.DataFrame, path: Path = CORE_PREDICTION_FILE) -> pd.DataFrame:
    """Weeks newer than the all-input dataset (WTI not published yet): wti_price stays blank.

    Only weeks AFTER the newest all-input week are returned, so an existing
    Actuals row that already has a WTI value is never overwritten with a blank.
    """
    if not path.is_file():
        return pd.DataFrame(columns=ACTUAL_HEADERS)
    data = pd.read_csv(path)
    needed = [c for c in ACTUAL_HEADERS if c != "wti_price"]
    if any(c not in data.columns for c in needed):
        return pd.DataFrame(columns=ACTUAL_HEADERS)
    data["week_ending_date"] = pd.to_datetime(data["week_ending_date"]).dt.strftime("%Y-%m-%d")
    newest = full["week_ending_date"].max() if len(full) else ""
    data = data[data["week_ending_date"] > newest].copy()
    data["wti_price"] = np.nan
    return data[ACTUAL_HEADERS]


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


# ------------------------------------------- plain-language dashboard tabs ---
# Friendly names so the dashboard reads without knowing the model ids.
# group: Reference = the yardstick, Comparable = tested as about the same as the
# yardstick, Experimental = tested as worse than the yardstick.
MODEL_INFO = {
    NAIVE_ID: (0, "Model 0 · Same as last week", "Reference"),
    "model_1_usd_php_only": (1, "Model 1 · USD/PHP only", "Comparable"),
    "model_2_usd_php_ma7": (2, "Model 2 · USD/PHP + 7-week average", "Comparable"),
    "model_3_usd_php_inflation": (3, "Model 3 · + PH inflation", "Comparable"),
    "model_4_usd_php_us_inflation": (4, "Model 4 · + US inflation", "Comparable"),
    "model_5_usd_php_wti": (5, "Model 5 · + oil price (WTI)", "Experimental"),
    "model_6_all_features": (6, "Model 6 · all inputs", "Experimental"),
}


def model_info(model_id: str, fallback_name: str = "") -> tuple[int, str, str]:
    if model_id in MODEL_INFO:
        return MODEL_INFO[model_id]
    return 99, str(fallback_name or model_id), "Experimental"


# Test period of the tuned models: 77 weeks, 2025-03-09 to 2026-08-23
# (07_lstm_model_development_all_models notebook; tuned models, 3-seed mean
# for tuning, final test table). mape is a fraction (0.0068 = 0.68%).
# beat_naive_share: share of test weeks the model was closer than "same as last week".
BACKTEST_PERIOD = "2025-03-09 to 2026-08-23"
BACKTEST_WEEKS = 77
BACKTEST = {
    # model_id: (mae, rmse, mape, beat_naive_share, verdict)
    NAIVE_ID: (0.3996, 0.5285, 0.006803, None, "Reference"),
    "model_2_usd_php_ma7": (0.4149, 0.5334, 0.007041, 0.506494, "About the same as naive"),
    "model_4_usd_php_us_inflation": (0.4247, 0.5417, 0.007209, 0.480519, "About the same as naive"),
    "model_3_usd_php_inflation": (0.4273, 0.5527, 0.007247, 0.454545, "About the same as naive"),
    "model_1_usd_php_only": (0.4325, 0.5544, 0.007322, 0.467532, "About the same as naive"),
    "model_6_all_features": (0.5044, 0.6302, 0.008518, 0.389610, "Worse than naive"),
    "model_5_usd_php_wti": (0.5102, 0.6480, 0.008622, 0.376623, "Worse than naive"),
}

# Typical range: last actual + the 10th/90th percentile of the last 52 weekly
# changes (about 80% of weeks). Chosen on pre-test history only; on the test
# weeks about 3 in 4 weeks landed inside it.
RANGE_WINDOW = 52
RANGE_MIN_CHANGES = 26
FLAT_TOLERANCE = 0.10          # PHP; smaller moves are shown as "Flat"
LIVE_MIN_WEEKS = 8             # fewer live weeks -> "Too early to judge"
LIVE_FULL_WEEKS = 26           # fewer live weeks -> verdict marked "(early)"
SAME_BAND = 0.05               # within +-5% of naive MAE = "About the same"

FORECAST_VIEW_HEADERS = ["forecast_week_ending", "forecast_week", "model_id", "model", "group",
                         "predicted_usd_php", "last_actual_usd_php", "change_php", "expects",
                         "likely_low", "likely_high", "data_status", "data_note", "updated_on"]
METRICS_HEADERS = ["basis", "model_id", "model", "group", "weeks", "mae_php", "rmse_php",
                   "mape", "vs_naive", "beat_naive_share", "verdict", "period"]


def typical_range(actuals: pd.DataFrame, as_of_week: pd.Timestamp) -> tuple[float, float] | None:
    """(low change, high change) from consecutive-week changes up to as_of_week."""
    a = actuals.copy()
    a["week_ending_date"] = pd.to_datetime(a["week_ending_date"])
    rate = a.dropna(subset=["usd_php"]).drop_duplicates("week_ending_date", keep="last") \
            .set_index("week_ending_date")["usd_php"].astype(float).sort_index()
    rate = rate[rate.index <= as_of_week].tail(RANGE_WINDOW + 1)
    change = (rate - rate.shift(1, freq="7D").reindex(rate.index)).dropna()  # consecutive weeks only
    if len(change) < RANGE_MIN_CHANGES:
        return None
    low, high = np.quantile(change, [0.10, 0.90])
    return float(low), float(high)


def _weeks_text(n) -> str:
    return f"{int(n)} week" + ("" if int(n) == 1 else "s")


# Which models read each inflation series (for the data note only).
INFLATION_USERS = {
    "ph_inflation_carried_forward_months": ("PH inflation", {"model_3_usd_php_inflation", "model_6_all_features"}),
    "us_inflation_carried_forward_months": ("US inflation", {"model_4_usd_php_us_inflation", "model_6_all_features"}),
}


def _latest_sunday(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    return day - pd.Timedelta(days=(day.dayofweek + 1) % 7)


def build_forecast_view(forecasts: pd.DataFrame, actuals: pd.DataFrame, meta: dict | None,
                        run_date: str) -> pd.DataFrame:
    """Newest forecast of EACH model, in plain language.

    Models can have different forecast weeks (models that do not use oil price can
    be a week ahead of those that do), so every row carries its own week, its own
    last actual and its own typical range.
    """
    if forecasts.empty or actuals.empty:
        return pd.DataFrame()
    f = forecasts.copy()
    f["forecast_week_ending"] = pd.to_datetime(f["forecast_week_ending"], errors="coerce")
    f["forecast_run_date"] = pd.to_datetime(f["forecast_run_date"], errors="coerce")
    f["predicted_usd_php"] = pd.to_numeric(f["predicted_usd_php"], errors="coerce")
    f = f.dropna(subset=["forecast_week_ending", "predicted_usd_php"])
    skipped = sorted(set(f["model_id"]) - set(MODEL_INFO))
    if skipped:
        print(f"Forecast_View: skipping model(s) not on the dashboard: {', '.join(skipped)}")
    f = f[f["model_id"].isin(MODEL_INFO)]
    if f.empty:
        return pd.DataFrame()
    # newest forecast week per model; if re-run, the latest run of that week
    f = (f.sort_values(["model_id", "forecast_week_ending", "forecast_run_date"])
         .drop_duplicates("model_id", keep="last"))

    a = actuals.copy()
    a["week_ending_date"] = pd.to_datetime(a["week_ending_date"])
    a["usd_php"] = pd.to_numeric(a["usd_php"], errors="coerce")
    a = a.dropna(subset=["usd_php"]).sort_values("week_ending_date")

    meta = meta or {}
    today = pd.to_datetime(run_date, errors="coerce")
    expected_latest = _latest_sunday(today if pd.notna(today) else pd.Timestamp.today())

    rows = []
    for _, r in f.iterrows():
        week = r["forecast_week_ending"]
        before = a[a["week_ending_date"] < week]
        if before.empty:
            continue
        last_week = before["week_ending_date"].iloc[-1]
        last_actual = float(before["usd_php"].iloc[-1])
        band = typical_range(a, last_week)
        low = last_actual + band[0] if band else np.nan
        high = last_actual + band[1] if band else np.nan

        behind = int((expected_latest - (week - pd.Timedelta(days=7))).days // 7)
        if (a["week_ending_date"] == week).any():
            status = "Week already ended: the actual rate is in"
        elif behind > 0:
            status = f"Data is {_weeks_text(behind)} behind"
        else:
            status = "Up to date"

        notes = [f"Based on data through week ending {last_week:%b} {last_week.day}, {last_week:%Y}"]
        for key, (label, users) in INFLATION_USERS.items():
            months = meta.get(key) or []
            if months and r["model_id"] in users:
                notes.append(f"{label} not yet published for {', '.join(months)} (last published value reused)")

        start = week - pd.Timedelta(days=6)
        label = (f"{start:%b} {start.day} to {week:%b} {week.day}, {week:%Y}" if start.month != week.month
                 else f"{start:%b} {start.day} to {week.day}, {week:%Y}")
        order, name, group = model_info(r["model_id"], r.get("model_name", ""))
        change = round(float(r["predicted_usd_php"]) - last_actual, 6)
        rows.append({
            "forecast_week_ending": week.strftime("%Y-%m-%d"), "forecast_week": label,
            "model_id": r["model_id"], "model": name, "group": group,
            "predicted_usd_php": float(r["predicted_usd_php"]), "last_actual_usd_php": last_actual,
            "change_php": change,
            "expects": "Flat" if abs(change) < FLAT_TOLERANCE else ("Up" if change > 0 else "Down"),
            "likely_low": low, "likely_high": high,
            "data_status": status, "data_note": "; ".join(notes),
            "updated_on": run_date, "_order": order})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values(["_order", "model_id"]).drop(columns="_order")
    return out[FORECAST_VIEW_HEADERS].reset_index(drop=True)


TREND_MODELS = [mid for mid, (order, _, _) in sorted(MODEL_INFO.items(), key=lambda kv: kv[1][0])]
TREND_HEADERS = ["week_ending_date", "actual_usd_php"] + [f"forecast_model_{i}" for i in range(len(TREND_MODELS))]
TREND_WEEKS = 26


def build_forecast_trend(forecast_view: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Recent actual weeks plus each model's coming forecast, for one line chart.

    One row per week. actual_usd_php is filled for past weeks; forecast_model_N is
    filled at the model's own forecast week, and ALSO at the week before it (set equal
    to the actual) so each forecast line starts where the actual line ends.
    """
    if forecast_view.empty or actuals.empty:
        return pd.DataFrame(columns=TREND_HEADERS)
    fv = forecast_view.copy()
    fv["forecast_week_ending"] = pd.to_datetime(fv["forecast_week_ending"])
    last_forecast_week = fv["forecast_week_ending"].max()
    a = actuals.copy()
    a["week_ending_date"] = pd.to_datetime(a["week_ending_date"])
    a["usd_php"] = pd.to_numeric(a["usd_php"], errors="coerce")
    a = a.dropna(subset=["usd_php"]).drop_duplicates("week_ending_date", keep="last")
    past = a[a["week_ending_date"] < last_forecast_week].sort_values("week_ending_date").tail(TREND_WEEKS)
    if past.empty:
        return pd.DataFrame(columns=TREND_HEADERS)
    rows = {r.week_ending_date: {"week_ending_date": r.week_ending_date,
                                 "actual_usd_php": float(r.usd_php)} for r in past.itertuples()}
    for i, model_id in enumerate(TREND_MODELS):
        match = fv[fv["model_id"] == model_id]
        if match.empty:
            continue
        week = match["forecast_week_ending"].iloc[0]
        bridge = week - pd.Timedelta(days=7)
        if bridge in rows:
            rows[bridge][f"forecast_model_{i}"] = rows[bridge]["actual_usd_php"]
        rows.setdefault(week, {"week_ending_date": week})[f"forecast_model_{i}"] = \
            float(match["predicted_usd_php"].iloc[0])
    out = pd.DataFrame([rows[k] for k in sorted(rows)]).reindex(columns=TREND_HEADERS)
    out["week_ending_date"] = pd.to_datetime(out["week_ending_date"]).dt.strftime("%Y-%m-%d")
    return out


def _live_verdict(ratio: float, weeks: int, is_naive: bool) -> str:
    if is_naive:
        return "Reference" if weeks > 0 else "Waiting for data"
    if weeks == 0:
        return "Waiting for data"
    if weeks < LIVE_MIN_WEEKS:
        return "Too early to judge"
    if ratio <= 1 - SAME_BAND:
        text = "Better than naive"
    elif ratio <= 1 + SAME_BAND:
        text = "About the same as naive"
    else:
        text = "Worse than naive"
    return text + (" (early)" if weeks < LIVE_FULL_WEEKS else "")


def build_metrics(evaluation: pd.DataFrame) -> pd.DataFrame:
    """Backtest rows (fixed, from the notebook) + Live rows (from real forecasts)."""
    rows = []
    for model_id, (mae, rmse, mape, share, verdict) in BACKTEST.items():
        order, name, group = model_info(model_id)
        rows.append({"basis": "Backtest", "model_id": model_id, "model": name, "group": group,
                     "weeks": BACKTEST_WEEKS, "mae_php": mae, "rmse_php": rmse, "mape": mape,
                     "vs_naive": mae / BACKTEST[NAIVE_ID][0] - 1, "beat_naive_share": share,
                     "verdict": verdict, "period": BACKTEST_PERIOD, "_order": order})

    live = pd.DataFrame()
    if not evaluation.empty:
        live = evaluation[evaluation["made_in_advance"].astype(str).str.upper() == "TRUE"].copy()
    ids = list(BACKTEST)   # only the models shown on the dashboard (Model 7 etc. are ignored)
    # Compare every model on the SAME weeks the naive model was also scored on.
    naive_weeks = set()
    if not live.empty:
        naive_weeks = set(live.loc[live["model_id"] == NAIVE_ID, "forecast_week_ending"])
    for model_id in ids:
        order, name, group = model_info(model_id)
        sub = live[(live["model_id"] == model_id) & live["forecast_week_ending"].isin(naive_weeks)] \
            if not live.empty else live
        weeks = len(sub)
        is_naive = model_id == NAIVE_ID
        if weeks:
            err = sub["error"].astype(float)
            mae = float(err.abs().mean())
            rmse = float(np.sqrt((err ** 2).mean()))
            mape = float((sub["pct_error"].astype(float).abs() / 100).mean())
            same_weeks_naive = live[(live["model_id"] == NAIVE_ID)
                                    & live["forecast_week_ending"].isin(sub["forecast_week_ending"])]
            base = float(same_weeks_naive["abs_error"].astype(float).mean())
            ratio = mae / base if base else np.nan
            beat = sub["beat_naive"].astype(float).dropna()
            share = None if is_naive or beat.empty else float(beat.mean())
            rows.append({"basis": "Live", "model_id": model_id, "model": name, "group": group,
                         "weeks": weeks, "mae_php": mae, "rmse_php": rmse, "mape": mape,
                         "vs_naive": None if is_naive else ratio - 1, "beat_naive_share": share,
                         "verdict": _live_verdict(ratio, weeks, is_naive),
                         "period": f"{sub['forecast_week_ending'].min()} to {sub['forecast_week_ending'].max()}",
                         "_order": order})
        else:
            rows.append({"basis": "Live", "model_id": model_id, "model": name, "group": group,
                         "weeks": 0, "mae_php": None, "rmse_php": None, "mape": None,
                         "vs_naive": None, "beat_naive_share": None,
                         "verdict": "Waiting for data", "period": "", "_order": order})
    out = pd.DataFrame(rows)
    out["_basis"] = out["basis"].map({"Backtest": 0, "Live": 1})
    out = out.sort_values(["_basis", "_order", "model_id"]).drop(columns=["_basis", "_order"])
    return out[METRICS_HEADERS].reset_index(drop=True)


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
    meta = json.loads(META_FILE.read_text()) if META_FILE.is_file() else {}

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
    core_extra = load_core_extra_weeks(latest)
    if len(core_extra):
        print(f"Actuals: {len(core_extra)} newer week(s) from the no-WTI dataset "
              f"({', '.join(core_extra['week_ending_date'])}); wti_price left blank.")
        latest = pd.concat([latest, core_extra], ignore_index=True)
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

    # Plain-language tabs for the Forecast and Metrics dashboard pages.
    forecast_view = build_forecast_view(forecasts_df, actuals_df, meta, run_date)
    write_table(ensure_worksheet_blank(spreadsheet, "Forecast_View"), forecast_view,
                FORECAST_VIEW_HEADERS)
    print(f"Forecast_View: {len(forecast_view)} row(s)"
          + (f" (forecast weeks: {', '.join(sorted(forecast_view['forecast_week_ending'].unique()))})"
             if len(forecast_view) else " (no forecasts yet)"))
    trend = build_forecast_trend(forecast_view, actuals_df)
    write_table(ensure_worksheet_blank(spreadsheet, "Forecast_Trend"), trend, TREND_HEADERS)
    print(f"Forecast_Trend: {len(trend)} row(s) (recent weeks + forecast week).")
    metrics = build_metrics(evaluation)
    write_table(ensure_worksheet_blank(spreadsheet, "Metrics"), metrics, METRICS_HEADERS)
    live_weeks = int(metrics.loc[metrics["basis"] == "Live", "weeks"].max()) if len(metrics) else 0
    print(f"Metrics: {len(metrics)} row(s); most live weeks for one model: {live_weeks}.")

    if meta:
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
