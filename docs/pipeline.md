# Weekly pipeline

This page describes what happens on every scheduled run of `.github/workflows/weekly_pipeline.yml`. Training is described in [models.md](models.md).

## Schedule

| Trigger | When | Why |
| --- | --- | --- |
| `cron: "0 1 * * 1"` | Monday 9:00 AM PHT | Forecast for the coming week as soon as the previous week is complete |
| `cron: "0 1 * * 4"` | Thursday 9:00 AM PHT | The EIA publishes weekly WTI prices on Wednesday, so Models 5 and 6 catch up |
| `workflow_dispatch` | Manual | Run on demand, with an optional `as_of` date |

Only one run can be active at a time (`concurrency: usd-php-forecast`).

## Steps

1. **Set up.** Check out the repository, install Python 3.11 and `requirements.txt`, write the service-account JSON from the `GOOGLE_SERVICE_ACCOUNT_JSON` secret to `credentials/`, and confirm that `EIA_API_KEY` and `GOOGLE_SHEET_ID` are set.
2. **Retrieve.** `integration/build_prediction_dataset.py` reads the three Google Sheets (USD/PHP, Philippine inflation, U.S. inflation) through their CSV export and requests the most recent 26 weeks of WTI prices from the EIA API.
3. **Validate and preprocess.** The same cleaning rules used in training are applied (see [Data guards](#data-guards)). Days are grouped into Monday-to-Sunday weeks, each week keeps its last available rate, the 7-week moving average (MA7) is recomputed, and inflation is matched to each week.
4. **Build the inputs.** The latest 12 complete weeks are taken, in two versions:
   - `output/prediction_dataset_core.csv` — without WTI, for Models 0–4;
   - `output/prediction_dataset.csv` — with WTI, for Models 5–6.
   Because WTI arrives later, the all-input set can end one week earlier. `output/prediction_dataset_meta.json` records the data cut-off, how many weeks the data is behind and which inflation months were carried forward.
5. **Predict.** `forecasting/predict.py` loads each model folder from `forecasting/models/`, scales the inputs with the saved training scalers (never refitted), predicts next week's close and converts it back to pesos. Model 0 repeats the latest close. Nothing is retrained. Output: `output/weekly_forecasts.csv`.
6. **Publish forecasts.** `forecasting/publish_forecasts.py` writes the `Forecasts` tab. A forecast is identified by (forecast week, model). A re-run for the same week updates the row, unless the existing row was made in advance, which is kept unchanged.
7. **Publish dashboard data.** `forecasting/publish_dashboard_data.py` updates `Actuals` and `Run_Log` and rebuilds `Latest`, `Evaluation`, `Forecast_View`, `Forecast_Trend` and `Metrics`. Looker Studio reads these tabs. See [data_dictionary.md](data_dictionary.md).

## Data guards

If a guard stops the run, nothing is written to the Google Sheet and the dashboard keeps the last valid results.

| Guard | Condition | Action |
| --- | --- | --- |
| Invalid value | A non-blank cell that is not a number (for example `A52`), anywhere in a source sheet | Stop; the error names the source, date or month, and value |
| Weekend or placeholder rate | A USD/PHP rate dated on a weekend; a whole-number rate | Stop on weekend dates; warn on whole numbers |
| Incomplete week | The latest week has no observation on or after Friday | Exclude that week; warn |
| Unpublished inflation | The latest month has no value yet | Carry the last published value forward (at most 2 months); note it |
| Stale inflation | More than 2 months would be carried forward | Stop |
| Gap in history | A blank inflation month inside the published history | Stop |
| Window check | Not 12 consecutive Monday-to-Sunday weeks, or a missing or non-finite value | Stop |

## Made in advance and live accuracy

A forecast counts as **made in advance** if its run date is at least two days before its forecast week ends (before the Friday close):

```
made_in_advance = forecast_run_date < forecast_week_ending - 2 days
```

Only these forecasts are used for live accuracy in the `Metrics` tab. Live verdicts appear after 8 scored weeks ("Too early to judge" before that) and are marked "(early)" until 26 weeks. A live model is "About the same as naive" when its MAE is within ±5% of Model 0's on the same weeks.

## Troubleshooting

| Message | Meaning | Fix |
| --- | --- | --- |
| `Invalid ... value '...' for ... in the source sheet` | A typo or text in a value cell | Correct the cell and rerun |
| `... inflation is stale` | The inflation sheet has not been updated for more than 2 months | Add the latest published months |
| `Missing inflation rates INSIDE the historical timeline` | A blank month in the middle of an inflation sheet | Fill in the missing month |
| `latest usable week ends ..., N week(s) before the latest calendar week` (warning) | A source has not published the latest complete week yet | Usually wait; check the USD/PHP sheet has the Friday rate |
| `Missing EIA_API_KEY` / `Missing GOOGLE_SHEET_ID` | A secret is not set | Add it under Settings → Secrets and variables → Actions |
