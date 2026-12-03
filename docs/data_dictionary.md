# Data dictionary

## Google Sheet tabs

All tabs live in one Google Sheet. `Forecasts` is written by `forecasting/publish_forecasts.py`; the others by `forecasting/publish_dashboard_data.py`. Tabs marked *rewritten* are rebuilt on every run, so do not edit them by hand.

### Forecasts (appended)

Every forecast ever made, one row per (forecast week, model).

| Column | Description |
| --- | --- |
| `forecast_run_date` | Date the pipeline ran (YYYY-MM-DD) |
| `forecast_week_ending` | Sunday that ends the forecast week |
| `model_id` | Model folder name, e.g. `model_2_usd_php_ma7` |
| `model_name` | Readable model name |
| `predicted_usd_php` | Forecast closing rate for that week (PHP per USD) |

### Actuals (upserted)

One row per complete week. A carried-forward inflation value is replaced once the real value is published.

| Column | Description |
| --- | --- |
| `week_ending_date` | Sunday that ends the week |
| `usd_php` | Weekly close: last available USD/PHP rate of the week |
| `ma7` | Mean of this week's close and the six before it |
| `wti_price` | Weekly close of WTI (USD per barrel); blank until the EIA publishes it |
| `ph_inflation` | Philippine inflation (%) for the week's month |
| `us_inflation` | U.S. inflation (%) for the week's month |

### Latest (rewritten)

| Column | Description |
| --- | --- |
| `latest_week_ending` | Newest complete week |
| `latest_usd_php` | Its closing rate |
| `previous_usd_php` | Closing rate of the week before (blank if that week is missing) |
| `weekly_change` | Difference in PHP |
| `weekly_change_pct` | Difference as a fraction of the previous close |

### Evaluation (rewritten)

Each past forecast whose actual rate is known.

| Column | Description |
| --- | --- |
| `forecast_week_ending`, `forecast_week_start` | The forecast week |
| `forecast_run_date` | When the forecast was made |
| `made_in_advance` | TRUE if run before the week's Friday close |
| `model_id`, `model_name` | The model |
| `predicted_usd_php` | Forecast |
| `actual_usd_php` | Actual close of that week |
| `prior_actual_usd_php` | Actual close of the week before |
| `error` | Forecast minus actual |
| `abs_error` | Absolute error |
| `pct_error` | Error as % of the actual |
| `naive_predicted_usd_php` | Model 0's forecast for the same week |
| `beat_naive` | 1 if the model was closer than Model 0, else 0 (blank for Model 0) |
| `direction_correct` | 1 if the predicted up/down move matched the actual move |

### Forecast_View (rewritten)

The newest forecast of each model (models can have different forecast weeks).

| Column | Description |
| --- | --- |
| `forecast_week_ending`, `forecast_week` | Forecast week (date and readable label) |
| `model_id`, `model` | Model id and dashboard name |
| `group` | Reference, Comparable or Experimental |
| `predicted_usd_php` | Forecast |
| `last_actual_usd_php` | Latest actual close before the forecast week |
| `change_php` | Forecast minus last actual |
| `expects` | Up, Down, or Flat (within ±₱0.10) |
| `likely_low`, `likely_high` | Last actual plus the 10th and 90th percentiles of the last 52 weekly changes |
| `data_status` | Up to date, data N weeks behind, or week already ended |
| `data_note` | Data cut-off and any carried-forward inflation |
| `updated_on` | Run date |

### Forecast_Trend (rewritten)

The last 26 actual weeks plus each model's coming forecast, for one line chart: `week_ending_date`, `actual_usd_php`, `forecast_model_0` … `forecast_model_6`.

### Metrics (rewritten)

| Column | Description |
| --- | --- |
| `basis` | Backtest (77 test weeks from the notebook) or Live (forecasts made in advance) |
| `model_id`, `model`, `group` | The model |
| `weeks` | Number of weeks scored |
| `mae_php`, `rmse_php` | Errors in PHP |
| `mape` | Mean absolute percentage error as a fraction (0.0068 = 0.68%) |
| `vs_naive` | MAE relative to Model 0 minus 1 (0.038 = 3.8% more error) |
| `beat_naive_share` | Share of weeks closer than Model 0 |
| `verdict` | Plain-language verdict |
| `period` | Weeks covered |

### Run_Log (upserted)

| Column | Description |
| --- | --- |
| `run_date` | Date of the run |
| `as_of` | Reference date used |
| `latest_complete_week_ending` | Newest complete week in the all-input dataset |
| `forecast_week_ending` | Week being forecast |
| `weeks_behind_calendar` | How many weeks the data is behind the latest calendar week |
| `ph_inflation_latest_published_month`, `us_inflation_latest_published_month` | Latest month with a real value |
| `ph_inflation_carried_forward_months`, `us_inflation_carried_forward_months` | Months filled with the last published value |

## Output files (`output/`, git-ignored)

| File | Written by | Contents |
| --- | --- | --- |
| `prediction_dataset.csv` | `build_prediction_dataset.py` | Latest 12 complete weeks with all inputs (Models 5–6) |
| `prediction_dataset_core.csv` | `build_prediction_dataset.py` | Latest 12 complete weeks without WTI (Models 0–4) |
| `prediction_dataset_meta.json` | `build_prediction_dataset.py` | Window, data cut-off, weeks behind, carried-forward months |
| `weekly_forecasts.csv` | `predict.py` | One forecast per model for the coming week |
