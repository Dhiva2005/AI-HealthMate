
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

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
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MODEL_PATH = MODEL_DIR / "xgboost_model.json"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"
LOG_PATH = MODEL_DIR / "error.log"

VALIDATION_SIZE = 0.15
RANDOM_STATE = 42

MODEL_PARAMETERS = {
    "n_estimators": 80,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "eval_metric": "mlogloss",
}


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logger = logging.getLogger("xgboost_training")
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
    print("AI HEALTHMATE - XGBOOST TRAINING")
    print("=" * 60)

    try:
        # ------------------------------------------
        # 1. VERIFY FILES
        # ------------------------------------------

        print("\n[1/6] Checking dataset files...")

        required_files = [
            X_TRAIN_PATH,
            X_TEST_PATH,
            Y_TRAIN_PATH,
            Y_TEST_PATH,
        ]

        missing_files = [
            str(path)
            for path in required_files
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

        print("\n[2/6] Loading datasets...")
        logger.info("Loading datasets.")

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
            f"symptom_{i}"
            for i in range(X_train.shape[1])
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

        # ------------------------------------------
        # 3. ENCODE DISEASE LABELS
        # ------------------------------------------

        print("\n[3/6] Encoding disease labels...")

        encoder = LabelEncoder()
        y_train_encoded = encoder.fit_transform(y_train)

        class_to_index = {
            label: index
            for index, label in enumerate(encoder.classes_)
        }

        y_test_encoded = y_test.map(class_to_index)

        if y_test_encoded.isnull().any():
            raise ValueError(
                "Could not encode one or more test labels."
            )

        y_test_encoded = y_test_encoded.to_numpy(dtype=int)

        X_subtrain, X_val, y_subtrain, y_val = (
            train_test_split(
                X_train,
                y_train_encoded,
                test_size=VALIDATION_SIZE,
                random_state=RANDOM_STATE,
                stratify=y_train_encoded,
            )
        )

        print(f"Model training samples: {len(X_subtrain):,}")
        print(f"Validation samples: {len(X_val):,}")

        # ------------------------------------------
        # 4. TRAIN XGBOOST
        # ------------------------------------------

        print("\n[4/6] Training XGBoost...")
        logger.info("Starting XGBoost training.")

        model = xgb.XGBClassifier(
            **MODEL_PARAMETERS,
            objective="multi:softprob",
            num_class=len(encoder.classes_),
        )

        model.fit(
            X_subtrain,
            y_subtrain,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        print("XGBoost training completed.")

        # ------------------------------------------
        # 5. EVALUATE
        # ------------------------------------------

        print("\nValidation evaluation...")

        val_predictions = model.predict(X_val)

        validation_metrics = {
            "accuracy": float(
                accuracy_score(y_val, val_predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_val,
                    val_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_val,
                    val_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_val,
                    val_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_val,
                    val_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

        print("\nTest evaluation...")

        test_predictions = model.predict(X_test)

        test_metrics = {
            "accuracy": float(
                accuracy_score(y_test_encoded, test_predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_test_encoded,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_test_encoded,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_test_encoded,
                    test_predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_test_encoded,
                    test_predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }

        print("\nValidation metrics:")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nTest metrics:")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        # ------------------------------------------
        # SAVE ARTIFACTS
        # ------------------------------------------

        print("\n[6/6] Saving model and metrics...")

        temporary_model = MODEL_DIR / "xgboost_model.tmp.json"
        model.save_model(str(temporary_model))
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
            "model_name": "XGBoost",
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
        print(f"Label encoder saved: {ENCODER_PATH}")
        print(f"Metrics saved: {METRICS_PATH}")
        print(f"Elapsed time: {elapsed_seconds:.1f} seconds")

        logger.info("XGBoost training completed successfully.")
        return True

    except Exception as error:
        logger.exception("XGBoost training failed.")

        print("\nXGBOOST FAILED")
        print(f"Reason: {error}")
        print(f"Check log: {LOG_PATH}")
        print("Random Forest files remain untouched.")

        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
