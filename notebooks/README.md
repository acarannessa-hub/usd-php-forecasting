# Notebooks

The models were trained and evaluated in Google Colab. Add the notebooks to this folder so the training can be reproduced (deliverable: training/evaluation notebooks).

| Notebook | Purpose |
| --- | --- |
| `01_usd_php_preprocessing.ipynb` | Unfold the BSP calendar sheet, clean daily rates, weekly close, MA7 |
| `02_ph_inflation_preprocessing.ipynb` | Clean Philippine monthly inflation |
| `03_us_inflation_preprocessing.ipynb` | Clean U.S. monthly inflation |
| `04_wti_preprocessing.ipynb` | Clean daily WTI prices and aggregate to weekly closes |
| `05_data_integration.ipynb` | Join the four series into 517 weeks |
| `06_lstm_preparation.ipynb` | Build 12-week windows, chronological split, scalers |
| Model development notebook (Lab 1 Part 2, Lab 2, Lab 3) | Default training, Optuna tuning, evaluation, SHAP and LIME, saving the models |

[Rename the files above to match the notebooks you upload.]

To rerun training, open the notebooks in Google Colab in order. The final cell of the model development notebook saves every model folder and checks that each saved file reproduces its test MAE. Copy the saved folders into `forecasting/models/`, then run:

```powershell
python forecasting/verify_models.py --require-tuned
```
