# Models

## Overview

| Model | Folder (`forecasting/models/`) | Inputs | Group |
| --- | --- | --- | --- |
| Model 0 | `model_0_naive_baseline` | Latest weekly close (no training) | Reference |
| Model 1 | `model_1_usd_php_only` | usd_php | Comparable |
| Model 2 | `model_2_usd_php_ma7` | usd_php, ma7 | Comparable |
| Model 3 | `model_3_usd_php_inflation` | usd_php, ph_inflation | Comparable |
| Model 4 | `model_4_usd_php_us_inflation` | usd_php, us_inflation | Comparable |
| Model 5 | `model_5_usd_php_wti` | usd_php, wti_price | Experimental |
| Model 6 | `model_6_all_features` | usd_php, ma7, ph_inflation, us_inflation, wti_price | Experimental |

Groups come from the Diebold-Mariano test against Model 0: Comparable = no significant difference; Experimental = significantly worse.

Each LSTM folder holds:

- `model.keras` — trained network;
- `scalers.pkl` — dict with `feature_scaler` and `target_scaler` (MinMaxScaler, fitted on training windows only);
- `config.json` — features (in order), lookback (12), hyperparameters, seed, test metrics and validation MAE.

Model 0 has only `config.json`.

## Training setup

- Target: next week's closing rate; input: the previous 12 weeks.
- Data: 517 weekly observations (week ending 9 Oct 2016 to 30 Aug 2026), 498 usable windows.
- Chronological split (no shuffling): training targets 12 Feb 2017 – 24 Sep 2023 (346), validation 1 Oct 2023 – 2 Mar 2025 (75), test 9 Mar 2025 – 23 Aug 2026 (77).
- Default model: one LSTM layer (64 units), dropout 0.2, Adam (learning rate 0.001), MSE loss, batch size 32, up to 100 epochs, early stopping (patience 10, best weights restored), learning rate halved after 5 epochs without improvement.
- Tuning: Optuna, TPE sampler with median pruning, 30 trials per model, minimizing scaled validation MSE. Search space: 1–3 layers, 16–128 units (step 16), dropout 0.0–0.5, learning rate 0.0001–0.01 (log), batch size 16/32/64, Adam or RMSprop.
- The best settings were retrained with seeds 42, 7 and 123; the seed with the lowest validation MAE became the final model.

## Tuned hyperparameters

| Model | Layers (units) | Dropout | Learning rate | Batch | Optimizer |
| --- | --- | --- | --- | --- | --- |
| Model 1 | 2 (96, 48) | 0.3 | 0.00942 | 16 | Adam |
| Model 2 | 1 (80) | 0.1 | 0.00317 | 16 | RMSprop |
| Model 3 | 1 (96) | 0.1 | 0.00499 | 16 | RMSprop |
| Model 4 | 1 (128) | 0.0 | 0.00572 | 16 | RMSprop |
| Model 5 | 2 (80, 48) | 0.0 | 0.00747 | 16 | Adam |
| Model 6 | 1 (48) | 0.4 | 0.00859 | 32 | RMSprop |

## Test results (77 weeks)

| Model | Val. MAE | Test MAE | RMSE | MAPE | DM p-value | Direction | Beat Model 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Model 0 | 0.2908 | 0.3996 | 0.5285 | 0.680% | — | — | — |
| Model 2 | 0.3155 | 0.4149 | 0.5334 | 0.704% | 0.406 | 55.8% | 50.6% |
| Model 4 | 0.3034 | 0.4247 | 0.5417 | 0.721% | 0.113 | 54.5% | 48.1% |
| Model 3 | 0.2983 | 0.4273 | 0.5527 | 0.725% | 0.101 | 48.1% | 45.5% |
| Model 1 | 0.3130 | 0.4325 | 0.5544 | 0.732% | 0.140 | 53.2% | 46.8% |
| Model 6 | 0.3901 | 0.5044 | 0.6302 | 0.852% | 0.010 | 53.2% | 39.0% |
| Model 5 | 0.2977 | 0.5102 | 0.6480 | 0.862% | 0.002 | 49.4% | 37.7% |

Errors are in PHP. The Diebold-Mariano test uses absolute-error loss with the small-sample correction and a t distribution (76 degrees of freedom); p below 0.05 means a significant difference.

## Key findings

- No LSTM beat the naive baseline; weekly USD/PHP behaves close to a random walk.
- SHAP attributes 52–76% of each prediction to the most recent input week; MA7 carries about 28% in Model 2, and inflation under 1% in Models 3 and 4.
- Model 5 had the best validation MAE but the worst test MAE, so all seven models are kept in the deployed system and live forecasts are tracked separately.

## Model selection note

Within each configuration the final seed was chosen on validation MAE. Across configurations, Model 2 was chosen as the dashboard's main model by its average rank on test MAE, RMSE and MAPE, because the validation ranking did not carry over to the test period. This makes Model 2's reported test performance somewhat optimistic; it is disclosed as a limitation in the paper.

## Checking the saved models

```powershell
python forecasting/verify_models.py --require-tuned
```

This checks, without TensorFlow, that every folder has its three files, that features and lookback match `predict.py`, and that the recorded hyperparameters match the saved network.
