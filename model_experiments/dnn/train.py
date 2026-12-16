
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parent

X_TRAIN_PATH = DATA_DIR / "X_train.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"
Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MODEL_PATH = MODEL_DIR / "dnn_model.keras"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"
LOG_PATH = MODEL_DIR / "error.log"

tf.keras.utils.set_random_seed(42)

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
    }


# =========================================================
# MAIN
# =========================================================

def main():
    start_time = time.time()

    try:
        print("=" * 60)
        print("AI HEALTHMATE - DEEP NEURAL NETWORK")
        print("=" * 60)

        # Check required data
        for path in [
            X_TRAIN_PATH, X_TEST_PATH,
            Y_TRAIN_PATH, Y_TEST_PATH,
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Dataset file not found: {path}"
                )

        # Load data
        X_train_df = pd.read_csv(X_TRAIN_PATH)
        X_test_df = pd.read_csv(X_TEST_PATH)

        y_train_df = pd.read_csv(Y_TRAIN_PATH)
        y_test_df = pd.read_csv(Y_TEST_PATH)

        if y_train_df.shape[1] != 1 or y_test_df.shape[1] != 1:
            raise ValueError(
                "Target CSV files must each contain one column."
            )

        y_train_text = y_train_df.iloc[:, 0].astype(str)
        y_test_text = y_test_df.iloc[:, 0].astype(str)

        if len(X_train_df) != len(y_train_text):
            raise ValueError("Training row counts do not match.")

        if len(X_test_df) != len(y_test_text):
            raise ValueError("Test row counts do not match.")

        if X_train_df.shape[1] != X_test_df.shape[1]:
            raise ValueError("Feature counts do not match.")

        if set(y_test_text) - set(y_train_text):
            raise ValueError(
                "Test set includes disease labels absent from training."
            )

        # Standardize feature names
        feature_names = [
            f"symptom_{i}" for i in range(X_train_df.shape[1])
        ]

        X_train_df.columns = feature_names
        X_test_df.columns = feature_names

        # Numeric features
        X_train_df = X_train_df.apply(
            pd.to_numeric, errors="raise"
        )
        X_test_df = X_test_df.apply(
            pd.to_numeric, errors="raise"
        )

        X_all = X_train_df.to_numpy(dtype=np.float32)
        X_test = X_test_df.to_numpy(dtype=np.float32)

        if not np.isfinite(X_all).all():
            raise ValueError("Training features contain invalid values.")

        if not np.isfinite(X_test).all():
            raise ValueError("Test features contain invalid values.")

        # Encode disease labels
        from sklearn.preprocessing import LabelEncoder
        import joblib

        encoder = LabelEncoder()
        y_all = encoder.fit_transform(y_train_text)
        y_test = encoder.transform(y_test_text)

        number_of_features = X_all.shape[1]
        number_of_classes = len(encoder.classes_)

        # Validation split from training data only
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_all,
            y_all,
            test_size=0.15,
            random_state=42,
            stratify=y_all,
        )

        print(f"Training samples:   {len(X_fit)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples:       {len(X_test)}")
        print(f"Features:           {number_of_features}")
        print(f"Disease classes:    {number_of_classes}")

        # Build DNN
        model = tf.keras.Sequential([
            tf.keras.layers.Input(
                shape=(number_of_features,)
            ),

            tf.keras.layers.Dense(
                256, activation="relu"
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),

            tf.keras.layers.Dense(
                128, activation="relu"
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),

            tf.keras.layers.Dense(
                64, activation="relu"
            ),
            tf.keras.layers.Dropout(0.15),

            tf.keras.layers.Dense(
                number_of_classes,
                activation="softmax",
            ),
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=0.001
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        model.summary()

        # Save the best validation model
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        print("\nTraining DNN...")

        history = model.fit(
            X_fit,
            y_fit,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=256,
            callbacks=callbacks,
            verbose=1,
        )

        # Validation evaluation
        val_probabilities = model.predict(
            X_val, batch_size=512, verbose=0
        )
        y_val_pred = np.argmax(val_probabilities, axis=1)

        validation_metrics = calculate_metrics(
            y_val, y_val_pred
        )

        # Test evaluation
        test_probabilities = model.predict(
            X_test, batch_size=512, verbose=0
        )
        y_test_pred = np.argmax(test_probabilities, axis=1)

        test_metrics = calculate_metrics(
            y_test, y_test_pred
        )

        report = classification_report(
            y_test,
            y_test_pred,
            labels=np.arange(number_of_classes),
            target_names=encoder.classes_,
            zero_division=0,
        )

        # Save independent artifacts
        model.save(MODEL_PATH)
        joblib.dump(encoder, ENCODER_PATH)

        elapsed = round(time.time() - start_time, 2)

        results = {
            "model_name": "Deep Neural Network",
            "framework": "TensorFlow/Keras",
            "architecture": [
                number_of_features,
                256,
                128,
                64,
                number_of_classes,
            ],
            "activation": "ReLU",
            "output_activation": "Softmax",
            "loss": "Sparse categorical cross-entropy",
            "optimizer": "Adam",
            "epochs_completed": len(history.history["loss"]),
            "input_features": number_of_features,
            "disease_classes": number_of_classes,
            "training_samples": len(X_fit),
            "validation_samples": len(X_val),
            "test_samples": len(X_test),
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "training_time_seconds": elapsed,
            "model_file": MODEL_PATH.name,
            "label_encoder_file": ENCODER_PATH.name,
            "note": (
                "Test results are preliminary because the test set "
                "has been used in earlier model experiments."
            ),
        }

        with open(METRICS_PATH, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4)

        with open(REPORT_PATH, "w", encoding="utf-8") as file:
            file.write(report)

        logging.info("DNN training completed.")
        logging.info("Validation metrics: %s", validation_metrics)
        logging.info("Test metrics: %s", test_metrics)

        print("\n" + "=" * 60)
        print("DNN TRAINING COMPLETED")
        print("=" * 60)

        print("\nValidation metrics:")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nTest metrics:")
        for name, value in test_metrics.items():
            print(f"{name}: {value:.4f}")

        print(f"\nTraining time: {elapsed} seconds")
        print(f"Model saved: {MODEL_PATH}")
        print(f"Metrics saved: {METRICS_PATH}")
        print(f"Report saved: {REPORT_PATH}")

    except Exception as error:
        logging.exception("DNN training failed.")
        print("\nDNN TRAINING FAILED")
        print(f"Reason: {error}")
        print(f"Check log: {LOG_PATH}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
