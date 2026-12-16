
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "model_experiments"
OUT_DIR = MODEL_DIR / "hybrid_ensemble"

OUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = OUT_DIR / "hybrid_comparison.json"
REPORT_PATH = OUT_DIR / "hybrid_comparison.txt"
LOG_PATH = OUT_DIR / "error.log"

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)


# ============================================================
# DATA
# ============================================================

def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

    y_train = y_train.astype(str).to_numpy()
    y_test = y_test.astype(str).to_numpy()

    if len(X_train) != len(y_train):
        raise ValueError("Training feature and target counts differ.")

    if len(X_test) != len(y_test):
        raise ValueError("Test feature and target counts differ.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Training and test feature counts differ.")

    if set(y_test) - set(y_train):
        raise ValueError("Test set contains unknown disease labels.")

    columns = [
        f"symptom_{i}" for i in range(X_train.shape[1])
    ]

    X_train.columns = columns
    X_test.columns = columns

    X_train = X_train.apply(pd.to_numeric, errors="raise")
    X_test = X_test.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Training data contains invalid numeric values.")

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Test data contains invalid numeric values.")

    return X_train, X_test, y_train, y_test


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions):
    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "macro_precision": float(
            precision_score(
                y_true, predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, predictions,
                average="weighted",
                zero_division=0,
            )
        ),
    }


# ============================================================
# MODEL LOADING
# Each model is loaded independently.
# ============================================================

def load_candidate_models():
    models = []

    # DNN
    try:
        import tensorflow as tf

        folder = MODEL_DIR / "dnn"
        model_path = folder / "dnn_model.keras"
        encoder_path = folder / "label_encoder.joblib"

        if model_path.exists() and encoder_path.exists():
            model = tf.keras.models.load_model(model_path)
            encoder = joblib.load(encoder_path)

            models.append({
                "name": "DNN",
                "kind": "dnn",
                "model": model,
                "classes": [
                    str(label) for label in encoder.classes_
                ],
            })

            print("[OK] DNN loaded.")
        else:
            print("[SKIP] DNN files are missing.")

    except Exception:
        logging.exception("DNN loading failed.")
        print("[SKIP] Could not load DNN.")

    # Scikit-learn MLP
    try:
        folder = MODEL_DIR / "neural_network"
        model_path = folder / "neural_network.joblib"
        encoder_path = folder / "label_encoder.joblib"

        if model_path.exists() and encoder_path.exists():
            model = joblib.load(model_path)
            encoder = joblib.load(encoder_path)

            models.append({
                "name": "MLP",
                "kind": "sklearn",
                "model": model,
                "classes": [
                    str(label) for label in encoder.classes_
                ],
            })

            print("[OK] MLP loaded.")
        else:
            print("[SKIP] MLP files are missing.")

    except Exception:
        logging.exception("MLP loading failed.")
        print("[SKIP] Could not load MLP.")

    # XGBoost
    try:
        from xgboost import XGBClassifier

        folder = MODEL_DIR / "xgboost"
        model_path = folder / "xgboost_model.json"
        encoder_path = folder / "label_encoder.joblib"

        if model_path.exists() and encoder_path.exists():
            encoder = joblib.load(encoder_path)

            model = XGBClassifier()
            model.load_model(str(model_path))

            models.append({
                "name": "XGBoost",
                "kind": "xgboost",
                "model": model,
                "classes": [
                    str(label) for label in encoder.classes_
                ],
            })

            print("[OK] XGBoost loaded.")
        else:
            print("[SKIP] XGBoost files are missing.")

    except Exception:
        logging.exception("XGBoost loading failed.")
        print("[SKIP] Could not load XGBoost.")

    return models


# ============================================================
# PREDICTION PROBABILITIES
# Align class columns because models may use different encodings.
# ============================================================

def predict_aligned_probabilities(entry, X, all_classes):
    model = entry["model"]

    if entry["kind"] == "dnn":
        probabilities = model.predict(
            X.to_numpy(dtype=np.float32),
            batch_size=512,
            verbose=0,
        )
    else:
        probabilities = model.predict_proba(X)

    probabilities = np.asarray(
        probabilities, dtype=np.float64
    )

    if probabilities.ndim != 2:
        raise ValueError("Expected a 2D probability matrix.")

    if probabilities.shape[1] != len(entry["classes"]):
        raise ValueError("Probability columns do not match classes.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain invalid values.")

    aligned = np.zeros(
        (len(X), len(all_classes)),
        dtype=np.float64,
    )

    destination = {
        label: index for index, label in enumerate(all_classes)
    }

    for source_index, label in enumerate(entry["classes"]):
        if label in destination:
            aligned[:, destination[label]] = (
                probabilities[:, source_index]
            )

    row_sums = aligned.sum(axis=1, keepdims=True)

    if np.any(row_sums <= 0):
        raise ValueError("Some rows have no valid class probabilities.")

    aligned /= row_sums

    return aligned


# ============================================================
# EVALUATION HELPERS
# ============================================================

def evaluate_probabilities(probabilities, y_true, all_classes):
    predictions = np.asarray(all_classes)[
        np.argmax(probabilities, axis=1)
    ]

    return calculate_metrics(y_true, predictions)


def average_probabilities(model_names, probability_cache):
    selected = [
        probability_cache[name] for name in model_names
    ]

    return np.mean(np.stack(selected, axis=0), axis=0)


# ============================================================
# MAIN
# ============================================================

def main():
    started = time.time()

    print("=" * 65)
    print("AI HEALTHMATE - TARGETED HYBRID EXPERIMENT")
    print("=" * 65)

    try:
        X_train, X_test, y_train, y_test = load_data()

        # Same validation split used in previous experiments.
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.15,
            random_state=42,
            stratify=y_train,
        )

        all_classes = sorted(np.unique(y_train).tolist())

        print(f"\nFeatures: {X_train.shape[1]}")
        print(f"Disease classes: {len(all_classes)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples: {len(X_test)}")

        loaded = load_candidate_models()

        if not loaded:
            raise RuntimeError("No candidate models could be loaded.")

        # Cache validation probabilities and exclude a model
        # if it fails during validation prediction.
        valid_models = {}
        validation_probabilities = {}

        print("\nCalculating individual validation metrics...")

        for entry in loaded:
            try:
                probs = predict_aligned_probabilities(
                    entry, X_val, all_classes
                )

                metrics = evaluate_probabilities(
                    probs, y_val, all_classes
                )

                valid_models[entry["name"]] = entry
                validation_probabilities[entry["name"]] = probs

                print(
                    f"{entry['name']}: "
                    f"accuracy={metrics['accuracy']:.4f}, "
                    f"macro-F1={metrics['macro_f1']:.4f}"
                )

            except Exception:
                logging.exception(
                    "%s failed validation prediction.",
                    entry["name"],
                )
                print(
                    f"[SKIP] {entry['name']} failed prediction."
                )

        # These configurations are evaluated using validation data.
        proposed_combinations = [
            ["DNN"],
            ["DNN", "MLP"],
            ["DNN", "XGBoost"],
            ["DNN", "MLP", "XGBoost"],
        ]

        available_combinations = []

        for combination in proposed_combinations:
            if all(name in valid_models for name in combination):
                available_combinations.append(combination)
            else:
                missing = [
                    name for name in combination
                    if name not in valid_models
                ]
                print(
                    f"[SKIP] {combination}; unavailable: {missing}"
                )

        if not available_combinations:
            raise RuntimeError(
                "None of the requested combinations is available."
            )

        validation_results = {}
        validation_predictions_cache = {}

        print("\n" + "=" * 65)
        print("VALIDATION COMPARISON (EQUAL-WEIGHT SOFT VOTING)")
        print("=" * 65)

        for combination in available_combinations:
            probs = average_probabilities(
                combination, validation_probabilities
            )

            metrics = evaluate_probabilities(
                probs, y_val, all_classes
            )

            key = " + ".join(combination)

            validation_results[key] = metrics
            validation_predictions_cache[key] = probs

            print(f"\n{key}")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")

        # Select based on validation macro F1 only.
        # In a tie, prefer the simpler configuration.
        best_key = max(
            validation_results,
            key=lambda name: (
                validation_results[name]["macro_f1"],
                -len(name.split(" + ")),
            ),
        )

        best_combination = best_key.split(" + ")

        print("\n" + "=" * 65)
        print(f"BEST VALIDATION CONFIGURATION: {best_key}")
        print("=" * 65)

        print(
            "Selection metric: validation macro F1 = "
            f"{validation_results[best_key]['macro_f1']:.4f}"
        )

        # Also evaluate the DNN baseline on validation, if available.
        baseline_metrics = validation_results.get("DNN")

        # Load test probabilities only for the selected configuration
        # and the DNN baseline. Do not select configurations using test.
        selected_test_names = list(best_combination)

        if "DNN" not in selected_test_names and "DNN" in valid_models:
            selected_test_names.append("DNN")

        test_probabilities = {}

        print("\nEvaluating selected configuration on test data...")

        for name in selected_test_names:
            try:
                test_probabilities[name] = (
                    predict_aligned_probabilities(
                        valid_models[name],
                        X_test,
                        all_classes,
                    )
                )
            except Exception:
                logging.exception(
                    "%s failed test prediction.", name
                )
                print(f"[ERROR] {name} failed on test data.")

        test_results = {}

        # Evaluate the selected configuration if every component
        # successfully produced test probabilities.
        if all(name in test_probabilities for name in best_combination):
            selected_test_probs = average_probabilities(
                best_combination, test_probabilities
            )

            test_results[best_key] = evaluate_probabilities(
                selected_test_probs, y_test, all_classes
            )
        else:
            print(
                "[WARNING] Selected hybrid could not be evaluated "
                "because at least one component failed."
            )

        if "DNN" in test_probabilities:
            test_results["DNN"] = evaluate_probabilities(
                test_probabilities["DNN"], y_test, all_classes
            )

        elapsed = round(time.time() - started, 2)

        output = {
            "experiment": "DNN-centered equal-weight soft voting",
            "validation_selection_metric": "macro_f1",
            "individual_and_hybrid_validation_results": validation_results,
            "best_validation_configuration": best_key,
            "best_validation_metrics": validation_results[best_key],
            "dnn_validation_baseline": baseline_metrics,
            "selected_configuration_and_dnn_test_results_preliminary":
                test_results,
            "elapsed_seconds": elapsed,
            "note": (
                "The existing test set has been used in previous "
                "experiments. Test metrics are preliminary. For a "
                "final unbiased estimate, evaluate the selected model "
                "on a fresh untouched test set."
            ),
        }

        with open(METRICS_PATH, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4)

        lines = [
            "AI HEALTHMATE - HYBRID COMPARISON",
            "=" * 50,
            "",
            "VALIDATION RESULTS",
        ]

        for name, metrics in validation_results.items():
            lines.append(f"\n{name}")
            for metric, value in metrics.items():
                lines.append(f"  {metric}: {value:.4f}")

        lines.extend([
            "",
            f"Best validation configuration: {best_key}",
            "",
            "PRELIMINARY TEST RESULTS",
        ])

        for name, metrics in test_results.items():
            lines.append(f"\n{name}")
            for metric, value in metrics.items():
                lines.append(f"  {metric}: {value:.4f}")

        lines.extend([
            "",
            "Note: Existing test metrics are preliminary.",
            f"Elapsed time: {elapsed} seconds",
        ])

        REPORT_PATH.write_text(
            "\n".join(lines), encoding="utf-8"
        )

        print("\n" + "=" * 65)
        print("HYBRID EXPERIMENT COMPLETED")
        print("=" * 65)

        print(f"\nBest configuration: {best_key}")
        print("\nPreliminary test results:")

        for name, metrics in test_results.items():
            print(f"\n{name}")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")

        print(f"\nMetrics saved to: {METRICS_PATH}")
        print(f"Report saved to: {REPORT_PATH}")
        print(f"Elapsed time: {elapsed} seconds")

    except Exception as error:
        logging.exception("Hybrid experiment failed.")
        print(f"\nEXPERIMENT FAILED: {error}")
        print(f"Check log file: {LOG_PATH}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
