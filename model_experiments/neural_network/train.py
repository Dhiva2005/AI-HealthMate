
import json
import logging
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parent

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MODEL_PATH = MODEL_DIR / "neural_network.joblib"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"
LOG_PATH = MODEL_DIR / "error.log"


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            )
        ),
    }


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# --------------------------------------------------
# MAIN TRAINING
# --------------------------------------------------

def main():
    start_time = time.time()

    try:
        print("=" * 60)
        print("AI HEALTHMATE - NEURAL NETWORK TRAINING")
        print("=" * 60)

        # Check files before training
        required_files = [
            X_TRAIN_PATH,
            X_TEST_PATH,
            Y_TRAIN_PATH,
            Y_TEST_PATH,
        ]

        for file_path in required_files:
            if not file_path.exists():
                raise FileNotFoundError(
                    f"Required dataset file not found: {file_path}"
                )

        # Load datasets
        print("\nLoading datasets...")

        X_train = pd.read_csv(X_TRAIN_PATH)
        X_test = pd.read_csv(X_TEST_PATH)

        y_train_df = pd.read_csv(Y_TRAIN_PATH)
        y_test_df = pd.read_csv(Y_TEST_PATH)

        # Support target CSVs containing a single column
        if y_train_df.shape[1] != 1 or y_test_df.shape[1] != 1:
            raise ValueError(
                "Expected y_train.csv and y_test.csv to contain "
                "exactly one target column."
            )

        y_train = y_train_df.iloc[:, 0].astype(str)
        y_test = y_test_df.iloc[:, 0].astype(str)

        # Validate row counts and feature counts
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train row counts do not match.")

        if len(X_test) != len(y_test):
            raise ValueError("X_test and y_test row counts do not match.")

        if X_train.shape[1] != X_test.shape[1]:
            raise ValueError("Training and testing feature counts differ.")

        # Standardize feature names consistently
        feature_count = X_train.shape[1]

        X_train.columns = [
            f"symptom_{i}" for i in range(feature_count)
        ]
        X_test.columns = X_train.columns

        # Ensure valid numeric feature values
        X_train = X_train.apply(pd.to_numeric, errors="raise")
        X_test = X_test.apply(pd.to_numeric, errors="raise")

        if not np.isfinite(X_train.to_numpy()).all():
            raise ValueError("X_train contains NaN or infinite values.")

        if not np.isfinite(X_test.to_numpy()).all():
            raise ValueError("X_test contains NaN or infinite values.")

        # Check that test classes are represented in training data
        unseen_classes = set(y_test.unique()) - set(y_train.unique())

        if unseen_classes:
            raise ValueError(
                "Test set contains classes absent from training data: "
                f"{sorted(unseen_classes)}"
            )

        # Encode disease labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_train)

        # Validation split from training data only
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train,
            y_encoded,
            test_size=0.15,
            random_state=42,
            stratify=y_encoded,
        )

        print(f"Training samples:   {len(X_fit)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples:       {len(X_test)}")
        print(f"Input features:     {feature_count}")
        print(f"Disease classes:    {len(label_encoder.classes_)}")

        # Neural Network pipeline
        print("\nBuilding neural network...")

        model = Pipeline([
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "neural_network",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=0.0001,
                    batch_size=256,
                    learning_rate_init=0.001,
                    max_iter=40,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=42,
                    verbose=True,
                ),
            ),
        ])

        print("\nTraining started...")
        model.fit(X_fit, y_fit)

        # Validation evaluation
        print("\nEvaluating validation set...")
        y_val_pred = model.predict(X_val)
        validation_metrics = calculate_metrics(y_val, y_val_pred)

        # Test evaluation
        print("Evaluating test set...")
        y_test_encoded = label_encoder.transform(y_test)
        y_test_pred = model.predict(X_test)

        test_metrics = calculate_metrics(
            y_test_encoded, y_test_pred
        )

        # Human-readable classification report
        report = classification_report(
            y_test_encoded,
            y_test_pred,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
        )

        # Save model and metadata
        print("\nSaving model artifacts...")

        joblib.dump(model, MODEL_PATH)
        joblib.dump(label_encoder, ENCODER_PATH)

        elapsed_seconds = round(time.time() - start_time, 2)

        metrics = {
            "model_name": "Neural Network (MLPClassifier)",
            "algorithm": "Multilayer Perceptron",
            "hidden_layer_sizes": [128, 64],
            "activation": "relu",
            "max_iter": 40,
            "input_features": feature_count,
            "disease_classes": len(label_encoder.classes_),
            "training_samples": len(X_fit),
            "validation_samples": len(X_val),
            "test_samples": len(X_test),
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "iterations_completed": int(
                model.named_steps["neural_network"].n_iter_
            ),
            "training_time_seconds": elapsed_seconds,
            "model_file": str(MODEL_PATH.name),
            "label_encoder_file": str(ENCODER_PATH.name),
        }

        save_json(metrics, METRICS_PATH)

        with open(REPORT_PATH, "w", encoding="utf-8") as file:
            file.write(report)

        logging.info("Neural network training completed successfully.")
        logging.info("Validation metrics: %s", validation_metrics)
        logging.info("Test metrics: %s", test_metrics)

        print("\n" + "=" * 60)
        print("NEURAL NETWORK TRAINING COMPLETED")
        print("=" * 60)

        print("\nValidation metrics:")
        for metric, value in validation_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nTest metrics:")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        print(f"\nIterations completed: {metrics['iterations_completed']}")
        print(f"Training time: {elapsed_seconds} seconds")
        print(f"Model saved: {MODEL_PATH}")
        print(f"Metrics saved: {METRICS_PATH}")
        print(f"Classification report: {REPORT_PATH}")

    except Exception as error:
        logging.exception("Neural network training failed.")

        print("\nNEURAL NETWORK TRAINING FAILED")
        print(f"Reason: {error}")
        print(f"Check the error log: {LOG_PATH}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
