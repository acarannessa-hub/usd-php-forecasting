# usd-php-forecasting
Weekly USD/PHP forecasting using LSTM and economic indicators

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

The whole USD/PHP sheet is checked, not only the recent prediction window. The shared rule lives in `preprocessing/value_checks.py`.

Run the tests with:

```
pip install -r requirements-dev.txt
python -m pytest
```
