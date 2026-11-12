"""Check that every saved model folder is consistent, WITHOUT TensorFlow.

Run from the project root after copying models from the training notebook:
    python .\\forecasting\\verify_models.py
    python .\\forecasting\\verify_models.py --require-tuned
    python .\\forecasting\\verify_models.py --input output\\prediction_dataset.csv

For each model it checks:
  * model.keras, scalers.pkl and config.json exist and are not empty
  * config features/lookback match MODEL_FOLDERS in predict.py (order matters)
  * the network inside model.keras accepts (12, n_features) and has one output
  * the scalers have the right number of features
  * if config.hyperparameters is present, it matches the real architecture
    (layers, units, dropout, optimizer), so tuned metadata cannot be paired
    with the wrong weights
  * with --require-tuned: Models 1-6 must be the tuned versions (tuned=true) and
    should match models/tuned_reference.json (a mismatch there is a WARNING,
    because re-running the tuning can legitimately find different settings)
It also reports (as a NOTE, not an error) when the latest input values fall
outside the range the scalers were fitted on.

Exit code 1 if any ERROR is found; WARNING and NOTE never fail the check.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import (  # noqa: E402
    FOLDER_ALIASES,
    INPUT_FILE,
    LOOKBACK,
    MODEL_FOLDERS,
    MODELS_DIR,
    resolve_model_dir,
)

REFERENCE_FILE = MODELS_DIR / "tuned_reference.json"
REFERENCE_KEYS = ("n_layers", "units_l0", "units_l1", "dropout", "optimizer")


def read_keras_architecture(path: Path) -> dict:
    """Parse the architecture from the JSON stored inside a .keras file."""
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))

    layers = config["config"]["layers"]
    input_shape = None
    lstm_units, dropouts, dense_units = [], [], []
    for layer in layers:
        name, cfg = layer["class_name"], layer.get("config", {})
        if name == "InputLayer":
            input_shape = tuple(cfg.get("batch_shape") or ())
        elif name == "LSTM":
            lstm_units.append(int(cfg["units"]))
            if input_shape is None:
                input_shape = tuple(layer.get("build_config", {}).get("input_shape") or ())
        elif name == "Dropout":
            dropouts.append(float(cfg["rate"]))
        elif name == "Dense":
            dense_units.append(int(cfg["units"]))

    optimizer = ((config.get("compile_config") or {}).get("optimizer") or {}).get("class_name")
    return {
        "input_shape": input_shape,
        "lstm_units": lstm_units,
        "dropouts": dropouts,
        "dense_units": dense_units,
        "optimizer": optimizer.lower() if optimizer else None,
    }


def check_model(model_id: str, features: list[str], latest: pd.DataFrame | None,
                issues: dict, require_tuned: bool = False, reference: dict | None = None) -> dict:
    def error(msg): issues["errors"].append(f"{model_id}: {msg}")
    def warn(msg): issues["warnings"].append(f"{model_id}: {msg}")
    def note(msg): issues["notes"].append(f"{model_id}: {msg}")

    folder = resolve_model_dir(model_id)
    row = {"model": model_id, "features": ",".join(features), "tuned": "", "architecture": ""}

    paths = {n: folder / n for n in ("config.json", "model.keras", "scalers.pkl")}
    for name, path in paths.items():
        if not path.exists() or path.stat().st_size == 0:
            error(f"missing or empty {name}")
    if any(not p.exists() or p.stat().st_size == 0 for p in paths.values()):
        return row

    config = json.loads(paths["config.json"].read_text(encoding="utf-8"))
    if config.get("features") != features:
        error(f"config features {config.get('features')} != expected {features}")
    if int(config.get("lookback", -1)) != LOOKBACK:
        error(f"config lookback {config.get('lookback')} != {LOOKBACK}")
    if int(config.get("forecast_horizon", 1)) != 1:
        error("forecast_horizon must be 1")
    if config.get("model_id") not in (model_id, *FOLDER_ALIASES.get(model_id, [])):
        warn(f"config model_id '{config.get('model_id')}' differs from the pipeline id")

    arch = read_keras_architecture(paths["model.keras"])
    row["architecture"] = (
        f"LSTM{arch['lstm_units']} drop{arch['dropouts']} {arch['optimizer'] or '?'}"
    )
    expected_input = (None, LOOKBACK, len(features))
    if arch["input_shape"] != expected_input:
        error(f"model.keras input {arch['input_shape']} != expected {expected_input}")
    if arch["dense_units"][-1:] != [1]:
        error(f"model.keras must end with Dense(1); found {arch['dense_units']}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with paths["scalers.pkl"].open("rb") as file:
            scalers = pickle.load(file)
    if any("InconsistentVersionWarning" in w.category.__name__ for w in caught):
        note("scalers saved with a different scikit-learn version (project pins 1.6.1)")
    if not isinstance(scalers, dict) or not {"feature_scaler", "target_scaler"} <= set(scalers):
        error("scalers.pkl must be a dict with feature_scaler and target_scaler")
        return row
    f_scaler, t_scaler = scalers["feature_scaler"], scalers["target_scaler"]
    if getattr(f_scaler, "n_features_in_", None) != len(features):
        error(f"feature_scaler has {getattr(f_scaler, 'n_features_in_', '?')} features, "
              f"expected {len(features)}")
    if getattr(t_scaler, "n_features_in_", None) != 1:
        error("target_scaler must have exactly one feature")

    # Tuned metadata must describe the real network.
    tuned = bool(config.get("tuned", False))
    params = config.get("hyperparameters")
    row["tuned"] = "yes" if tuned else "no"
    if tuned and not params:
        error("tuned=true but no hyperparameters recorded")
    if params:
        n_layers = int(params.get("n_layers", len(arch["lstm_units"])))
        if n_layers != len(arch["lstm_units"]):
            error(f"hyperparameters n_layers={n_layers} but model.keras has "
                  f"{len(arch['lstm_units'])} LSTM layer(s)")
        else:
            for i in range(n_layers):
                want = params.get(f"units_l{i}")
                if want is not None and int(want) != arch["lstm_units"][i]:
                    error(f"hyperparameters units_l{i}={want} but model.keras has "
                          f"{arch['lstm_units'][i]}")
        want_drop = float(params.get("dropout", 0.0))
        got_drop = arch["dropouts"][0] if arch["dropouts"] else 0.0
        if abs(want_drop - got_drop) > 1e-6:
            error(f"hyperparameters dropout={want_drop} but model.keras has {got_drop}")
        want_opt = str(params.get("optimizer", "")).lower()
        if want_opt and arch["optimizer"] and want_opt != arch["optimizer"]:
            error(f"hyperparameters optimizer={want_opt} but model.keras was compiled with "
                  f"{arch['optimizer']}")

    if require_tuned:
        if not tuned:
            error("not the tuned version (tuned=false). Copy the tuned folder saved by the "
                  "notebook over this one")
        elif params and reference and model_id in reference:
            for key in REFERENCE_KEYS:
                if key in reference[model_id] and params.get(key) != reference[model_id][key]:
                    warn(f"tuned {key}={params.get(key)} differs from tuned_reference.json "
                         f"({reference[model_id][key]}); fine if you re-ran the tuning")

    # Informational: values the scalers have never seen.
    if latest is not None and getattr(f_scaler, "data_max_", None) is not None:
        for j, feature in enumerate(features):
            low, high = float(f_scaler.data_min_[j]), float(f_scaler.data_max_[j])
            values = latest[feature].to_numpy(dtype=float)
            if values.max() > high or values.min() < low:
                note(f"{feature} in the latest window ({values.min():.3f} to {values.max():.3f}) "
                     f"is outside the scaler's training range ({low:.3f} to {high:.3f})")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify saved model folders (no TensorFlow)")
    parser.add_argument("--input", type=Path, default=INPUT_FILE,
                        help="prediction dataset used for the scaler-range note")
    parser.add_argument("--require-tuned", action="store_true",
                        help="fail unless every LSTM model is the tuned version")
    args = parser.parse_args()

    reference = {}
    if REFERENCE_FILE.exists():
        reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))

    latest = None
    if args.input.exists():
        latest = pd.read_csv(args.input).tail(LOOKBACK)
    else:
        print(f"(no input dataset at {args.input}; skipping the scaler-range note)")

    issues = {"errors": [], "warnings": [], "notes": []}

    baseline = MODELS_DIR / "model_0_naive_baseline" / "config.json"
    if not baseline.exists():
        issues["errors"].append("model_0_naive_baseline: missing config.json")
    elif json.loads(baseline.read_text(encoding="utf-8")).get("requires_trained_model") is not False:
        issues["errors"].append("model_0_naive_baseline: requires_trained_model must be false")

    rows = [
        check_model(mid, feats, latest, issues, args.require_tuned, reference)
        for mid, feats in MODEL_FOLDERS.items()
    ]

    print(pd.DataFrame(rows).to_string(index=False))
    for label in ("errors", "warnings", "notes"):
        if issues[label]:
            print(f"\n{label.upper()} ({len(issues[label])}):")
            for item in issues[label]:
                print(f"  - {item}")

    print(f"\nRESULT: {len(issues['errors'])} error(s), {len(issues['warnings'])} warning(s), "
          f"{len(issues['notes'])} note(s)")
    return 1 if issues["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
