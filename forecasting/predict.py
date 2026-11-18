"""Generate next-week USD/PHP forecasts from the saved baseline and LSTM models.

Run from the project root (build the input first):
    python .\\integration\\build_prediction_dataset.py
    python .\\forecasting\\predict.py
    python .\\forecasting\\predict.py --input output\\integrated_weekly_dataset.csv

Each model forecasts the week after the newest complete week of ITS OWN inputs:
models that use oil price (WTI) read prediction_dataset.csv; the others read
prediction_dataset_core.csv, which can be one week newer because WTI publishes
late. Rows in the output can therefore have different forecast weeks.

Inputs:
    output/prediction_dataset.csv (latest 12 complete weeks, all inputs; default)
    output/prediction_dataset_core.csv (latest 12 complete weeks without WTI;
        optional: if missing, every model uses prediction_dataset.csv)
    forecasting/models/model_*/config.json (features, lookback; optional tuned/hyperparameters)
    forecasting/models/model_*/model.keras (LSTM models)
    forecasting/models/model_*/scalers.pkl (LSTM models)

Output:
    output/weekly_forecasts.csv

This script performs inference only. It does not train or update any model.
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "output" / "prediction_dataset.csv"
CORE_INPUT_FILE = PROJECT_ROOT / "output" / "prediction_dataset_core.csv"
MODELS_DIR = PROJECT_ROOT / "forecasting" / "models"
OUTPUT_FILE = PROJECT_ROOT / "output" / "weekly_forecasts.csv"

# Explicit folder names and feature order used during training.
MODEL_FOLDERS = {
    "model_1_usd_php_only": ["usd_php"],
    "model_2_usd_php_ma7": ["usd_php", "ma7"],
    "model_3_usd_php_inflation": ["usd_php", "ph_inflation"],
    "model_4_usd_php_us_inflation": ["usd_php", "us_inflation"],
    "model_5_usd_php_wti": ["usd_php", "wti_price"],
    "model_6_all_features": [
        "usd_php", "ma7", "ph_inflation", "us_inflation", "wti_price"
    ],
}
# The training notebook derives folder names from the model names, which gives
# "model_3_usd_php_ph_inflation". The pipeline (and the Google Sheet) use the id
# below, so an alias folder is accepted when the primary folder is missing.
FOLDER_ALIASES = {
    "model_3_usd_php_inflation": ["model_3_usd_php_ph_inflation"],
}
LOOKBACK = 12
REQUIRED_COLUMNS = [
    "week_start_date", "week_ending_date", "usd_php", "ma7",
    "wti_price", "ph_inflation", "us_inflation",
]
CORE_COLUMNS = [column for column in REQUIRED_COLUMNS if column != "wti_price"]


def load_integrated_data(
    input_file: Path = INPUT_FILE,
    required_columns: list[str] | None = None,
) -> pd.DataFrame:
    required_columns = required_columns or REQUIRED_COLUMNS
    if not input_file.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_file}\n"
            "Run integration/build_prediction_dataset.py first."
        )

    data = pd.read_csv(
        input_file,
        parse_dates=["week_start_date", "week_ending_date"],
    )
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Integrated dataset is missing columns: {missing}")
    if len(data) < LOOKBACK:
        raise ValueError(
            f"Need at least {LOOKBACK} weekly rows; found {len(data)}."
        )

    data = data.sort_values("week_ending_date").reset_index(drop=True)
    if data["week_ending_date"].duplicated().any():
        raise ValueError("Integrated dataset contains duplicate week-ending dates.")

    # The final lookback rows must be complete for every feature used by the models.
    latest_window = data.tail(LOOKBACK).copy()
    numeric_features = [column for column in required_columns if column not in {
        "week_start_date", "week_ending_date"
    }]
    latest_window[numeric_features] = latest_window[numeric_features].apply(
        pd.to_numeric, errors="coerce"
    )
    if latest_window[numeric_features].isna().any().any():
        bad = latest_window[numeric_features].columns[
            latest_window[numeric_features].isna().any()
        ].tolist()
        raise ValueError(
            "The latest 12 rows contain missing/non-numeric feature values in: "
            f"{bad}. Check the latest data and MA7 calculation."
        )
    if not np.isfinite(latest_window[numeric_features].to_numpy(dtype=float)).all():
        raise ValueError("The latest 12 rows contain infinite feature values.")

    # Column names/order must match what the models were trained on.
    if list(data.columns) != required_columns:
        raise ValueError(
            f"Unexpected columns/order: {list(data.columns)}; "
            f"expected {required_columns}."
        )

    # The 12 rows must be consecutive Monday-Sunday weeks (no gaps).
    if not (latest_window["week_start_date"].dt.dayofweek == 0).all() or not (
        latest_window["week_ending_date"].dt.dayofweek == 6
    ).all():
        raise ValueError("The latest 12 rows are not Monday-Sunday weeks.")
    if not (
        latest_window["week_ending_date"].diff().dropna() == pd.Timedelta(days=7)
    ).all():
        raise ValueError("The latest 12 weekly rows are not consecutive.")

    # Rows 7-12 of the window have 6 earlier rows inside it, so MA7 can be
    # recomputed and compared with the stored value.
    recomputed = latest_window["usd_php"].rolling(7).mean().iloc[6:]
    if not np.allclose(recomputed, latest_window["ma7"].iloc[6:], rtol=0, atol=1e-6):
        raise ValueError("Stored ma7 does not match the 7-week mean of usd_php.")

    # Freshness: warn (do not hide) if the data is behind the calendar.
    today = pd.Timestamp.today().normalize()
    expected_latest = today - pd.Timedelta(days=(today.dayofweek + 1) % 7)
    newest = pd.Timestamp(latest_window["week_ending_date"].iloc[-1])
    if newest < expected_latest:
        print(
            f"WARNING: latest week in {input_file.name} ends {newest.date()}, but the "
            f"latest complete calendar week ends {expected_latest.date()}. "
            "Rebuild the prediction dataset to use newer data."
        )

    return data


def resolve_model_dir(model_folder: str) -> Path:
    """Folder for a model id; falls back to a known notebook-derived alias."""
    primary = MODELS_DIR / model_folder
    if primary.exists():
        return primary
    for alias in FOLDER_ALIASES.get(model_folder, []):
        if (MODELS_DIR / alias).exists():
            print(f"NOTE: using alias folder '{alias}' for {model_folder}.")
            return MODELS_DIR / alias
    return primary  # missing: the caller reports the missing artifacts


def predict_lstm(model_folder: str, features: list[str], window: pd.DataFrame) -> float:
    """Load a saved LSTM/scalers and return prediction in original USD/PHP units."""
    folder = resolve_model_dir(model_folder)
    config_path = folder / "config.json"
    model_path = folder / "model.keras"
    scaler_path = folder / "scalers.pkl"

    for path in (config_path, model_path, scaler_path):
        if not path.exists():
            raise FileNotFoundError(f"Required model artifact not found: {path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    configured_features = config.get("features")
    if configured_features != features:
        raise ValueError(
            f"Feature order mismatch in {config_path.name}: expected {features}, "
            f"config contains {configured_features}"
        )
    if config.get("tuned"):
        print(f"NOTE: {model_folder} is a tuned model: {config.get('hyperparameters')}")
    lookback = int(config.get("lookback", LOOKBACK))
    if lookback != LOOKBACK:
        raise ValueError(
            f"{model_folder} uses lookback={lookback}, but this script expects {LOOKBACK}."
        )

    # scikit-learn warns if the runtime version differs from the version used to save
    # the scaler. This warning does not stop loading, but matching versions is safer.
    with scaler_path.open("rb") as file:
        scalers = pickle.load(file)
    if not isinstance(scalers, dict) or not {
        "feature_scaler", "target_scaler"
    }.issubset(scalers):
        raise ValueError(
            f"Unexpected scaler structure in {scaler_path}; expected a dictionary "
            "with feature_scaler and target_scaler."
        )

    feature_scaler = scalers["feature_scaler"]
    target_scaler = scalers["target_scaler"]
    if getattr(feature_scaler, "n_features_in_", None) != len(features):
        raise ValueError(
            f"{model_folder}: scaler expects "
            f"{getattr(feature_scaler, 'n_features_in_', 'unknown')} features, "
            f"but config defines {len(features)}."
        )

    feature_values = window[features].to_numpy(dtype=float)
    scaled_values = feature_scaler.transform(feature_values)
    model_input = scaled_values.reshape(1, lookback, len(features))

    # Import TensorFlow only when a trained model is needed.
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    expected_shape = (None, lookback, len(features))
    actual_shape = tuple(model.input_shape)
    if actual_shape != expected_shape:
        raise ValueError(
            f"{model_folder}: model.keras expects input {actual_shape}, but the "
            f"config/features imply {expected_shape}. The weights do not match the config."
        )
    scaled_prediction = np.asarray(model.predict(model_input, verbose=0)).reshape(-1)
    if scaled_prediction.size != 1:
        raise ValueError(
            f"Expected one prediction from {model_folder}; got shape "
            f"{scaled_prediction.shape}."
        )
    prediction = target_scaler.inverse_transform(
        np.array([[float(scaled_prediction[0])]], dtype=float)
    )[0, 0]
    if not np.isfinite(prediction):
        raise ValueError(f"{model_folder} returned a non-finite prediction.")
    return float(prediction)


def uses_wti(features: list[str]) -> bool:
    return "wti_price" in features


def main() -> None:
    parser = argparse.ArgumentParser(description="Next-week USD/PHP inference")
    parser.add_argument("--input", type=Path, default=INPUT_FILE,
                        help="All-input dataset (used by models that need WTI)")
    parser.add_argument("--core-input", type=Path, default=CORE_INPUT_FILE,
                        help="Dataset without WTI (used by the other models)")
    args = parser.parse_args()

    full = load_integrated_data(args.input)
    if args.core_input.exists():
        core = load_integrated_data(args.core_input, CORE_COLUMNS)
    else:
        print(f"NOTE: {args.core_input.name} not found; every model uses {args.input.name}.")
        core = full

    def week_info(data: pd.DataFrame) -> dict:
        last = pd.Timestamp(data.iloc[-1]["week_ending_date"])
        end = last + pd.Timedelta(days=7)
        return {
            "window": data.tail(LOOKBACK).copy(),
            "rate": float(data.iloc[-1]["usd_php"]),
            "last": last,
            "forecast_end": end,
            "forecast_start": end - pd.Timedelta(days=6),
        }

    def row(model_id, model_name, info, prediction):
        return {
            "model_id": model_id,
            "model_name": model_name,
            "forecast_week_start": info["forecast_start"].date().isoformat(),
            "forecast_week_ending": info["forecast_end"].date().isoformat(),
            "latest_observed_week_ending": info["last"].date().isoformat(),
            "latest_observed_usd_php": info["rate"],
            "predicted_usd_php": prediction,
            "status": "success",
        }

    full_info, core_info = week_info(full), week_info(core)
    # Naive baseline uses the newest complete week available for USD/PHP.
    results = [row("model_0_naive_baseline", "Naive Baseline", core_info, core_info["rate"])]

    for model_folder, features in MODEL_FOLDERS.items():
        info = full_info if uses_wti(features) else core_info
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prediction = predict_lstm(model_folder, features, info["window"])
        version_warnings = [
            str(item.message) for item in caught
            if "InconsistentVersionWarning" in item.category.__name__
        ]
        if version_warnings:
            print(
                f"WARNING: {model_folder} scaler was saved with a different "
                "scikit-learn version. Consider using scikit-learn==1.6.1."
            )
        results.append(row(model_folder, model_folder.replace("_", " ").title(),
                           info, prediction))

    forecast_df = pd.DataFrame(results)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(OUTPUT_FILE, index=False, float_format="%.6f")

    print("\nNext-week forecasts generated successfully.")
    print(f"Output: {OUTPUT_FILE}")
    print(forecast_df[["model_id", "forecast_week_ending", "latest_observed_week_ending",
                       "predicted_usd_php"]].to_string(index=False))


if __name__ == "__main__":
    main()
