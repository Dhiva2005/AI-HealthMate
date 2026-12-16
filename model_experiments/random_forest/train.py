
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MODEL_PATH = MODEL_DIR / "random_forest.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"
LOG_PATH = MODEL_DIR / "error.log"

VALIDATION_SIZE = 0.15
RANDOM_STATE = 42

# Adjust these values if training is too slow.
MODEL_PARAMETERS = {
    "n_estimators": 150,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",
}


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logger = logging.getLogger("random_forest")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(
    LOG_PATH, encoding="utf-8"
)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


def main():
    start_time = time.time()

    print("\n" + "=" * 60)
    print("AI HEALTHMATE - RANDOM FOREST TRAINING")
    print("=" * 60)

    try:
        # ------------------------------------------
        # 1. VERIFY DATASET FILES
        # ------------------------------------------

        required_files = [
            X_TRAIN_PATH,
            X_TEST_PATH,
            Y_TRAIN_PATH,
            Y_TEST_PATH,
        ]

        missing_files = [
            str(path) for path in required_files
            if not path.exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Missing dataset files: "
                + ", ".join(missing_files)
            )

        # ------------------------------------------
        # 2. LOAD DATA
        # ------------------------------------------

        print("\n[1/6] Loading datasets...")
        logger.info("Loading processed datasets.")

        X_train = pd.read_csv(X_TRAIN_PATH)
        X_test = pd.read_csv(X_TEST_PATH)

        y_train_df = pd.read_csv(Y_TRAIN_PATH)
        y_test_df = pd.read_csv(Y_TEST_PATH)

        if y_train_df.shape[1] != 1:
            raise ValueError(
                "Expected exactly one target column in y_train.csv."
            )

        if y_test_df.shape[1] != 1:
            raise ValueError(
                "Expected exactly one target column in y_test.csv."
            )

        y_train = y_train_df.iloc[:, 0].astype(str)
        y_test = y_test_df.iloc[:, 0].astype(str)

        if len(X_train) != len(y_train):
            raise ValueError(
                "X_train and y_train have different row counts."
            )

        if len(X_test) != len(y_test):
            raise ValueError(
                "X_test and y_test have different row counts."
            )

        if list(X_train.columns) != list(X_test.columns):
            raise ValueError(
                "Training and test feature columns do not match."
            )

        if X_train.isnull().any().any():
            raise ValueError("X_train contains missing values.")

        if X_test.isnull().any().any():
            raise ValueError("X_test contains missing values.")

        if not np.isfinite(X_train.to_numpy(dtype=float)).all():
            raise ValueError(
                "X_train contains infinite or invalid numeric values."
            )

        if not np.isfinite(X_test.to_numpy(dtype=float)).all():
            raise ValueError(
                "X_test contains infinite or invalid numeric values."
            )

        # Give features consistent, safe names.
        # The same names are used for train and test.
        feature_names = [
            f"symptom_{i}"
            for i in range(X_train.shape[1])
        ]

        X_train.columns = feature_names
        X_test.columns = feature_names

        if not set(y_test.unique()).issubset(
            set(y_train.unique())
        ):
            raise ValueError(
                "The test set contains disease labels "
                "that do not appear in the training set."
            )

        print(f"Training rows: {len(X_train):,}")
        print(f"Test rows: {len(X_test):,}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Training classes: {y_train.nunique()}")

        # ------------------------------------------
        # 3. CREATE VALIDATION SPLIT
        # ------------------------------------------

        print("\n[2/6] Creating validation split...")

        X_subtrain, X_val, y_subtrain, y_val = (
            train_test_split(
                X_train,
                y_train,
                test_size=VALIDATION_SIZE,
                random_state=RANDOM_STATE,
                stratify=y_train,
            )
        )

        print(f"Model training rows: {len(X_subtrain):,}")
        print(f"Validation rows: {len(X_val):,}")

        # ------------------------------------------
        # 4. TRAIN MODEL
        # ------------------------------------------

        print("\n[3/6] Training Random Forest...")
        logger.info("Starting Random Forest training.")

        model = RandomForestClassifier(**MODEL_PARAMETERS)

        model.fit(X_subtrain, y_subtrain)

        print("Training completed successfully.")

        # ------------------------------------------
        # 5. VALIDATION
        # ------------------------------------------

        print("\n[4/6] Evaluating on validation data...")

        validation_predictions = model.predict(X_val)

        validation_metrics = {
            "accuracy": float(
                accuracy_score(y_val, validation_predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_val,
                    validation_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_val,
                    validation_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_val,
                    validation_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_val,
                    validation_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

        print("\nValidation results:")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        # ------------------------------------------
        # 6. FINAL TEST EVALUATION
        # ------------------------------------------

        print("\n[5/6] Evaluating on test data...")

        test_predictions = model.predict(X_test)

        test_metrics = {
            "accuracy": float(
                accuracy_score(y_test, test_predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_test,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_test,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_test,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_test,
                    test_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

        print("\nTest results:")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        # ------------------------------------------
        # SAVE MODEL AND RESULTS
        # ------------------------------------------

        print("\n[6/6] Saving model and results...")

        # Save to a temporary file first, then replace.
        temporary_model_path = MODEL_DIR / "random_forest.tmp"

        joblib.dump(model, temporary_model_path)
        temporary_model_path.replace(MODEL_PATH)

        report = classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )

        REPORT_PATH.write_text(report, encoding="utf-8")

        elapsed_seconds = time.time() - start_time

        results = {
            "model_name": "Random Forest",
            "status": "success",
            "features": int(X_train.shape[1]),
            "classes": int(y_train.nunique()),
            "training_samples": int(len(X_subtrain)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "parameters": MODEL_PARAMETERS,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "training_seconds": round(elapsed_seconds, 2),
            "feature_names": feature_names,
        }

        temporary_metrics_path = MODEL_DIR / "metrics.tmp"

        temporary_metrics_path.write_text(
            json.dumps(results, indent=4),
            encoding="utf-8",
        )
        temporary_metrics_path.replace(METRICS_PATH)

        print(f"\nModel saved: {MODEL_PATH}")
        print(f"Metrics saved: {METRICS_PATH}")
        print(f"Classification report: {REPORT_PATH}")
        print(f"Elapsed time: {elapsed_seconds:.1f} seconds")

        logger.info("Random Forest completed successfully.")
        return True

    except Exception as error:
        logger.exception("Random Forest training failed.")

        print("\nRANDOM FOREST FAILED")
        print(f"Reason: {error}")
        print(f"Check the log: {LOG_PATH}")
        print("Other model modules can still be run independently.")

        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
