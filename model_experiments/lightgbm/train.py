
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MODEL_PATH = MODEL_DIR / "lightgbm_model.txt"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"
LOG_PATH = MODEL_DIR / "error.log"

VALIDATION_SIZE = 0.15
RANDOM_STATE = 42

MODEL_PARAMETERS = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "max_depth": -1,
    "num_leaves": 31,
    "objective": "multiclass",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
}


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logger = logging.getLogger("lightgbm_training")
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


def main():
    start_time = time.time()

    print("\n" + "=" * 60)
    print("AI HEALTHMATE - LIGHTGBM TRAINING")
    print("=" * 60)

    try:
        # 1. Validate dataset files
        print("\n[1/6] Checking dataset files...")

        required_files = [
            X_TRAIN_PATH, X_TEST_PATH,
            Y_TRAIN_PATH, Y_TEST_PATH,
        ]

        missing = [
            str(path) for path in required_files
            if not path.exists()
        ]

        if missing:
            raise FileNotFoundError(
                "Missing files: " + ", ".join(missing)
            )

        # 2. Load and validate data
        print("\n[2/6] Loading datasets...")

        X_train = pd.read_csv(X_TRAIN_PATH)
        X_test = pd.read_csv(X_TEST_PATH)

        y_train = pd.read_csv(
            Y_TRAIN_PATH
        ).iloc[:, 0].astype(str)

        y_test = pd.read_csv(
            Y_TEST_PATH
        ).iloc[:, 0].astype(str)

        if len(X_train) != len(y_train):
            raise ValueError(
                "Training features and labels have different lengths."
            )

        if len(X_test) != len(y_test):
            raise ValueError(
                "Test features and labels have different lengths."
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
            raise ValueError("X_train contains invalid numeric values.")

        if not np.isfinite(X_test.to_numpy(dtype=float)).all():
            raise ValueError("X_test contains invalid numeric values.")

        feature_names = [
            f"symptom_{i}" for i in range(X_train.shape[1])
        ]

        X_train.columns = feature_names
        X_test.columns = feature_names

        if not set(y_test.unique()).issubset(set(y_train.unique())):
            raise ValueError(
                "Test labels contain classes absent from training."
            )

        print(f"Training samples: {len(X_train):,}")
        print(f"Test samples: {len(X_test):,}")
        print(f"Features: {X_train.shape[1]}")
        print(f"Diseases: {y_train.nunique()}")

        # 3. Encode labels and split validation data
        print("\n[3/6] Preparing labels and validation split...")

        encoder = LabelEncoder()
        y_train_encoded = encoder.fit_transform(y_train)

        class_to_index = {
            label: index
            for index, label in enumerate(encoder.classes_)
        }

        y_test_encoded = y_test.map(class_to_index)

        if y_test_encoded.isnull().any():
            raise ValueError("Unable to encode one or more test labels.")

        y_test_encoded = y_test_encoded.to_numpy(dtype=int)

        X_subtrain, X_val, y_subtrain, y_val = train_test_split(
            X_train,
            y_train_encoded,
            test_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_train_encoded,
        )

        print(f"Model training samples: {len(X_subtrain):,}")
        print(f"Validation samples: {len(X_val):,}")

        # 4. Train LightGBM
        print("\n[4/6] Training LightGBM...")
        logger.info("Starting LightGBM training.")

        model = lgb.LGBMClassifier(
            **MODEL_PARAMETERS,
            num_class=len(encoder.classes_),
        )

        model.fit(
            X_subtrain,
            y_subtrain,
            eval_set=[(X_val, y_val)],
        )

        print("LightGBM training completed.")

        # 5. Evaluate
        print("\nEvaluating validation data...")
        val_predictions = model.predict(X_val)
        validation_metrics = calculate_metrics(y_val, val_predictions)

        print("Evaluating test data...")
        test_predictions = model.predict(X_test)
        test_metrics = calculate_metrics(
            y_test_encoded, test_predictions
        )

        print("\nValidation metrics:")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nTest metrics:")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        # 6. Save model and results independently
        print("\n[6/6] Saving model and metrics...")

        temporary_model = MODEL_DIR / "lightgbm_model.tmp.txt"
        model.booster_.save_model(str(temporary_model))
        temporary_model.replace(MODEL_PATH)

        temporary_encoder = MODEL_DIR / "label_encoder.tmp"
        joblib.dump(encoder, temporary_encoder)
        temporary_encoder.replace(ENCODER_PATH)

        report = classification_report(
            y_test_encoded,
            test_predictions,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            zero_division=0,
        )
        REPORT_PATH.write_text(report, encoding="utf-8")

        elapsed_seconds = time.time() - start_time

        results = {
            "model_name": "LightGBM",
            "status": "success",
            "features": int(X_train.shape[1]),
            "classes": int(len(encoder.classes_)),
            "training_samples": int(len(X_subtrain)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "parameters": MODEL_PARAMETERS,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "training_seconds": round(elapsed_seconds, 2),
            "feature_names": feature_names,
            "class_names": encoder.classes_.tolist(),
        }

        temporary_metrics = MODEL_DIR / "metrics.tmp"
        temporary_metrics.write_text(
            json.dumps(results, indent=4),
            encoding="utf-8",
        )
        temporary_metrics.replace(METRICS_PATH)

        print(f"\nModel saved: {MODEL_PATH}")
        print(f"Encoder saved: {ENCODER_PATH}")
        print(f"Metrics saved: {METRICS_PATH}")
        print(f"Elapsed time: {elapsed_seconds:.1f} seconds")

        logger.info("LightGBM training completed successfully.")
        return True

    except Exception as error:
        logger.exception("LightGBM training failed.")

        print("\nLIGHTGBM FAILED")
        print(f"Reason: {error}")
        print(f"Check log: {LOG_PATH}")
        print("Random Forest and XGBoost files remain untouched.")

        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
