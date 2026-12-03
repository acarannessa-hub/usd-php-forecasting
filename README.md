# USD/PHP Weekly Forecaster

An end-to-end data mining system that forecasts next week's USD/PHP closing rate (the last available rate of the following Monday-to-Sunday week) with LSTM models, runs automatically every Monday and Thursday through GitHub Actions, and publishes the results to Google Sheets and a Looker Studio dashboard.

CpEE 403 Cognate Elective 3 (Data Mining) final project, COGNATE Group 2, Batangas State University (Alangilan).

- **Live dashboard (Looker Studio):** https://lookerstudio.google.com/reporting/ae6eb215-30c2-4af8-bb89-00f1449b9f28
- **Project website:** [add the GitHub Pages link]

## Contents

- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Running the pipeline locally](#running-the-pipeline-locally)
- [Automated weekly run (GitHub Actions)](#automated-weekly-run-github-actions)
- [Models and results](#models-and-results)
- [Data validation](#data-validation)
- [Tests](#tests)
- [Further documentation](#further-documentation)

## How it works

The system has two parts that share the same data sources.

1. **Model training (offline, run once in Google Colab).** Daily USD/PHP rates, monthly Philippine and U.S. inflation, and daily WTI crude oil prices (October 2016 to August 2026) are cleaned, aggregated into 517 Monday-to-Sunday weeks, turned into 12-week input windows, and split by time into training (346), validation (75) and test (77) windows. A naive baseline and six LSTM configurations are tuned with Optuna and evaluated with MAE, RMSE, MAPE, the Diebold-Mariano test, SHAP and LIME. The trained models are saved in `forecasting/models/`.
2. **Weekly forecasting (automated).** Every Monday and Thursday at 9:00 AM (Philippine time), GitHub Actions fetches the latest data, validates it, builds the latest 12 complete weeks, loads the saved models (no retraining), predicts next week's close with all seven models, and publishes forecasts and accuracy metrics to Google Sheets, which Looker Studio reads.

| Data source | Frequency | How it is read |
| --- | --- | --- |
| USD/PHP reference rate (Bangko Sentral ng Pilipinas) | Daily | Google Sheet, CSV export (updated manually) |
| Philippine inflation (BSP) | Monthly | Google Sheet, CSV export (updated manually) |
| U.S. inflation (Trading Economics) | Monthly | Google Sheet, CSV export (updated manually) |
| WTI crude oil spot price, Cushing OK (U.S. EIA) | Daily | EIA API v2 (automatic) |

No free public API was available for the first three series, so they are kept in Google Sheets and updated by hand when new values are released.

See [docs/pipeline.md](docs/pipeline.md) for each step in detail.

## Repository structure

```
usd-php-forecasting/
├── .github/workflows/
│   └── weekly_pipeline.yml        # Monday and Thursday 9:00 AM PHT schedule + manual run
├── preprocessing/                 # source loaders (same cleaning rules as training)
│   ├── fetch_usd_php.py           # BSP calendar sheet -> daily rates
│   ├── fetch_ph_inflation.py      # Philippine monthly inflation
│   ├── fetch_us_inflation.py      # U.S. monthly inflation
│   ├── fetch_wti.py               # WTI daily prices from the EIA API
│   └── value_checks.py            # shared blank / invalid value rule
├── integration/
│   ├── build_weekly_dataset.py    # full weekly dataset (training-time integration)
│   └── build_prediction_dataset.py# latest 12 complete weeks for the weekly run
├── forecasting/
│   ├── predict.py                 # loads Models 0-6 and predicts next week
│   ├── publish_forecasts.py       # writes the Forecasts tab (keeps advance forecasts)
│   ├── publish_dashboard_data.py  # rebuilds the dashboard tabs
│   ├── verify_models.py           # checks the saved model folders (no TensorFlow needed)
│   └── models/                    # one folder per model: model.keras, scalers.pkl, config.json
├── tests/                         # pytest tests for the value checks
├── output/                        # generated files (git-ignored)
├── requirements.txt               # runtime dependencies
├── requirements-dev.txt           # test dependencies
└── .env.example                   # environment variables needed for local runs
```

The training and evaluation notebooks are described in [notebooks/README.md](notebooks/README.md).

## Setup

Requirements: Python 3.11, a Google service account with edit access to the project's Google Sheet, and an EIA API key (free at https://www.eia.gov/opendata/).

```powershell
# 1. Clone and enter the repository
git clone https://github.com/acarannessa-hub/usd-php-forecasting.git
cd usd-php-forecasting

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your .env from the template and fill in the values
copy .env.example .env              # macOS/Linux: cp .env.example .env
```

Put the service-account JSON file in `credentials/` (this folder is git-ignored) and point `GOOGLE_APPLICATION_CREDENTIALS` to it. Never commit `.env` or credential files.

Check the Google Sheets connection with:

```powershell
python test_google_sheets.py
```

## Running the pipeline locally

Run the four steps from the project root, in this order (the same order GitHub Actions uses):

```powershell
python integration/build_prediction_dataset.py   # optional: --as-of YYYY-MM-DD
python forecasting/predict.py
python forecasting/publish_forecasts.py
python forecasting/publish_dashboard_data.py
```

- `build_prediction_dataset.py` writes `output/prediction_dataset.csv` (all inputs, for Models 5-6), `output/prediction_dataset_core.csv` (no WTI, for Models 0-4) and `output/prediction_dataset_meta.json` (audit info). It stops with a clear message if the data fails a guard.
- `predict.py` writes `output/weekly_forecasts.csv`.
- The two publish scripts write to the Google Sheet.

To check the saved models after copying them from the notebook:

```powershell
python forecasting/verify_models.py --require-tuned
```

## Automated weekly run (GitHub Actions)

The workflow `.github/workflows/weekly_pipeline.yml` runs every Monday and Thursday at 01:00 UTC (9:00 AM Philippine time). The Thursday run exists because the EIA publishes weekly WTI prices on Wednesdays, so Models 5 and 6 can update within the same week. It can also be started by hand: **Actions → Weekly USD PHP Forecasting Pipeline → Run workflow** (with an optional `as_of` date).

Repository secrets required (**Settings → Secrets and variables → Actions**):

| Secret | Value |
| --- | --- |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | Full contents of the service-account JSON file |
| `GOOGLE_SHEET_ID` | ID of the project's Google Sheet (from its URL) |
| `EIA_API_KEY` | EIA API key |

If any guard fails, the run stops before anything is written, so the dashboard keeps the last valid results.

## Models and results

All models predict next week's close from the previous 12 weeks and were evaluated on the same 77 held-out test weeks (9 March 2025 to 23 August 2026).

| Model | Inputs | Test MAE (PHP) | RMSE | MAPE | DM p-value vs Model 0 | Group |
| --- | --- | --- | --- | --- | --- | --- |
| Model 0 | Naive: repeats the latest close | 0.3996 | 0.5285 | 0.680% | — | Reference |
| Model 2 | USD/PHP + 7-week moving average | 0.4149 | 0.5334 | 0.704% | 0.406 | Comparable |
| Model 4 | USD/PHP + U.S. inflation | 0.4247 | 0.5417 | 0.721% | 0.113 | Comparable |
| Model 3 | USD/PHP + Philippine inflation | 0.4273 | 0.5527 | 0.725% | 0.101 | Comparable |
| Model 1 | USD/PHP only | 0.4325 | 0.5544 | 0.732% | 0.140 | Comparable |
| Model 6 | All inputs | 0.5044 | 0.6302 | 0.852% | 0.010 | Experimental |
| Model 5 | USD/PHP + WTI | 0.5102 | 0.6480 | 0.862% | 0.002 | Experimental |

No LSTM beat the naive baseline. Model 2 came closest (3.8% higher MAE, not a significant difference) and is the model shown first on the dashboard. See [docs/models.md](docs/models.md) for inputs, hyperparameters and the full evaluation.

## Data validation

`integration/build_prediction_dataset.py` checks the Google Sheet sources before anything is written or published.

| Situation in the source sheet | What the run does |
| --- | --- |
| Blank latest day/week (USD/PHP) | Uses the latest complete week |
| Blank latest inflation month (PH/US) | Carries the latest published value forward, up to 2 months |
| Blank inflation month inside the history | Run stops |
| Invalid non-numeric value anywhere (e.g. `A52`) | Run stops with the cell named |

**Blank** means empty, spaces only, `..`, `...`, `nan`, `NaN` or `None`.
**Invalid** means any other cell that is not a number once surrounding spaces, a leading `$`, a trailing `%` and thousands commas (`1,234.5`) are removed. A decimal comma such as `58,12` is invalid. The error names the source, the date or month, and the bad value, for example:

```
Invalid USD/PHP value 'A52' for 2026-11-26 in the source sheet. Fix the cell and rerun.
```

The whole USD/PHP sheet is checked, not only the recent prediction window. The shared rule lives in `preprocessing/value_checks.py`. The other guards of the weekly run are listed in [docs/pipeline.md](docs/pipeline.md#data-guards).

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## Further documentation

- [docs/pipeline.md](docs/pipeline.md) — the weekly run step by step, data guards and the made-in-advance rule
- [docs/data_dictionary.md](docs/data_dictionary.md) — every Google Sheet tab and column, and the output files
- [docs/models.md](docs/models.md) — the seven models, hyperparameters and evaluation
- [notebooks/README.md](notebooks/README.md) — training and evaluation notebooks

Forecasts are model estimates, not guaranteed future rates or financial advice.
