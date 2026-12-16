
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "xgboost_benchmark"
MODEL_DIR = ROOT / "models" / "logistic_regression"
RESULT_DIR = ROOT / "results" / "logistic_regression"

LEADERBOARD_PATH = (
    ROOT / "results" / "model_comparison" / "leaderboard.csv"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "xgboost_clean_dataset.csv"
TRAIN_INDEX_PATH = DATA_DIR / "train_indices.npy"
TEST_INDEX_PATH = DATA_DIR / "test_indices.npy"
Y_TRAIN_PATH = DATA_DIR / "y_train_encoded.npy"
Y_TEST_PATH = DATA_DIR / "y_test_encoded.npy"
FEATURE_PATH = DATA_DIR / "feature_list.json"

EPOCHS = 10
ALPHA = 0.0001
RANDOM_SEED = 42
N_JOBS = 4

BENCHMARK_NAME = "clean_412_class_group_split"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_time(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    return f"{minutes}m {seconds}s"


def show_progress(stage, completed, total, start_time):
    elapsed = time.perf_counter() - start_time
    percentage = completed / total * 100

    estimated_total = elapsed / completed * total
    remaining = max(0, estimated_total - elapsed)

    bar_length = 30
    filled = int(bar_length * completed / total)
    bar = "#" * filled + "-" * (bar_length - filled)

    print(
        f"\r{stage}: [{bar}] {percentage:6.2f}% | "
        f"{completed}/{total} | "
        f"Elapsed: {format_time(elapsed)} | "
        f"Remaining: {format_time(remaining)}",
        end="",
        flush=True
    )

    if completed == total:
        print()


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    overall_start = time.perf_counter()

    print("=" * 75)
    print("LOGISTIC REGRESSION MULTICLASS TRAINING WITH LIVE PROGRESS")
    print("=" * 75)

    # --------------------------------------------------------
    # STAGE 1: LOAD DATA
    # --------------------------------------------------------

    print("\n[STAGE 1/6] Loading benchmark data...")

    stage_start = time.perf_counter()

    required_files = [
        DATASET_PATH,
        TRAIN_INDEX_PATH,
        TEST_INDEX_PATH,
        Y_TRAIN_PATH,
        Y_TEST_PATH,
        FEATURE_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    train_indices = np.load(TRAIN_INDEX_PATH)
    test_indices = np.load(TEST_INDEX_PATH)

    y_train = np.load(Y_TRAIN_PATH)
    y_test = np.load(Y_TEST_PATH)

    with open(FEATURE_PATH, "r", encoding="utf-8") as f:
        feature_list = json.load(f)

    df = pd.read_csv(DATASET_PATH)

    X_train = df.iloc[train_indices][feature_list].to_numpy(
        dtype=np.float32
    )

    X_test = df.iloc[test_indices][feature_list].to_numpy(
        dtype=np.float32
    )

    del df

    classes = np.unique(y_train)

    if not np.array_equal(np.unique(y_test), classes):
        raise ValueError(
            "Training and testing class labels do not match."
        )

    print(f"Training records : {len(X_train)}")
    print(f"Testing records  : {len(X_test)}")
    print(f"Features         : {X_train.shape[1]}")
    print(f"Disease classes  : {len(classes)}")

    print(
        f"Data loading completed in "
        f"{time.perf_counter() - stage_start:.2f} seconds."
    )

    print("\n[OVERALL] Data loading completed: 15%")

    # --------------------------------------------------------
    # STAGE 2: FEATURE SCALING
    # --------------------------------------------------------

    print("\n[STAGE 2/6] Scaling features...")

    stage_start = time.perf_counter()

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train).astype(
        np.float32, copy=False
    )

    X_test = scaler.transform(X_test).astype(
        np.float32, copy=False
    )

    print(
        f"Feature scaling completed in "
        f"{time.perf_counter() - stage_start:.2f} seconds."
    )

    print("\n[OVERALL] Feature scaling completed: 25%")

    # --------------------------------------------------------
    # STAGE 3: INITIALIZE MODEL
    # --------------------------------------------------------

    print("\n[STAGE 3/6] Initializing Logistic Regression...")

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=ALPHA,
        learning_rate="optimal",
        max_iter=1,
        tol=None,
        shuffle=True,
        random_state=RANDOM_SEED,
        average=True,
        n_jobs=N_JOBS
    )

    print("Model initialized successfully.")
    print(f"Epochs            : {EPOCHS}")
    print(f"Regularization    : {ALPHA}")
    print(f"Parallel workers  : {N_JOBS}")

    print("\n[OVERALL] Model initialization completed: 30%")

    # --------------------------------------------------------
    # STAGE 4: TRAINING
    # --------------------------------------------------------

    print("\n[STAGE 4/6] Starting Logistic Regression training...")
    print("\nLive training progress:\n")

    training_start = time.perf_counter()

    for epoch in range(EPOCHS):

        if epoch == 0:
            model.partial_fit(
                X_train,
                y_train,
                classes=classes
            )
        else:
            model.partial_fit(X_train, y_train)

        show_progress(
            "Logistic Regression Training",
            epoch + 1,
            EPOCHS,
            training_start
        )

    training_time = time.perf_counter() - training_start

    print(f"\nTraining completed in {training_time:.2f} seconds.")

    print("\n[OVERALL] Model training completed: 75%")

    # --------------------------------------------------------
    # STAGE 5: EVALUATION
    # --------------------------------------------------------

    print("\n[STAGE 5/6] Evaluating Logistic Regression...")

    prediction_start = time.perf_counter()

    print("Generating predictions...")

    y_pred = model.predict(X_test)

    prediction_time = time.perf_counter() - prediction_start

    print(f"Prediction completed in {prediction_time:.2f} seconds.")

    print("Calculating evaluation metrics...")

    accuracy = accuracy_score(y_test, y_pred)

    macro_precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    print("Generating classification report...")

    report_text = classification_report(
        y_test,
        y_pred,
        labels=classes,
        zero_division=0
    )

    report_json = classification_report(
        y_test,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    print("Generating confusion matrix...")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=classes
    )

    print("\n[OVERALL] Evaluation completed: 90%")

    # --------------------------------------------------------
    # STAGE 6: SAVE RESULTS
    # --------------------------------------------------------

    print("\n[STAGE 6/6] Saving model and experiment results...")

    save_start = time.perf_counter()

    model_path = MODEL_DIR / "logistic_regression_412_classes.joblib"

    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
            "feature_list": feature_list,
            "classes": classes
        },
        model_path,
        compress=3
    )

    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    metrics = {
        "model": "LogisticRegression",
        "benchmark": BENCHMARK_NAME,
        "records": int(len(X_train) + len(X_test)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "features": int(X_train.shape[1]),
        "classes": int(len(classes)),
        "accuracy_percent": float(accuracy * 100),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "balanced_accuracy": float(balanced_acc),
        "training_time_seconds": float(training_time),
        "prediction_time_seconds": float(prediction_time),
        "model_size_mb": float(model_size_mb),
        "epochs": EPOCHS,
        "alpha": ALPHA,
        "random_seed": RANDOM_SEED,
        "implementation": "SGDClassifier with log_loss"
    }

    metrics_path = RESULT_DIR / "logistic_regression_metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    report_path = (
        RESULT_DIR / "logistic_regression_classification_report.txt"
    )

    report_path.write_text(report_text, encoding="utf-8")

    report_json_path = (
        RESULT_DIR / "logistic_regression_classification_report.json"
    )

    report_json_path.write_text(
        json.dumps(report_json, indent=4),
        encoding="utf-8"
    )

    cm_path = (
        RESULT_DIR / "logistic_regression_confusion_matrix.csv"
    )

    pd.DataFrame(cm).to_csv(cm_path, index=False)

    # Update leaderboard without removing existing models.

    new_row = pd.DataFrame([{
        "model": "LogisticRegression",
        "benchmark": BENCHMARK_NAME,
        "records": len(X_train) + len(X_test),
        "classes": len(classes),
        "accuracy_percent": accuracy * 100,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_acc,
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "model_size_mb": model_size_mb
    }])

    if LEADERBOARD_PATH.exists():

        leaderboard = pd.read_csv(LEADERBOARD_PATH)

        leaderboard = leaderboard[
            leaderboard["model"].str.lower()
            != "logisticregression".lower()
        ]

        leaderboard = pd.concat(
            [leaderboard, new_row],
            ignore_index=True
        )

    else:
        leaderboard = new_row

    leaderboard.to_csv(LEADERBOARD_PATH, index=False)

    print(
        f"\nSaving completed in "
        f"{time.perf_counter() - save_start:.2f} seconds."
    )

    print("\n[OVERALL] Results saved: 100%")

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    total_time = time.perf_counter() - overall_start

    print("\n" + "=" * 75)
    print("FINAL LOGISTIC REGRESSION EVALUATION RESULTS")
    print("=" * 75)

    print(f"Accuracy          : {accuracy * 100:.2f}%")
    print(f"Macro Precision   : {macro_precision:.4f}")
    print(f"Macro Recall      : {macro_recall:.4f}")
    print(f"Macro F1-score    : {macro_f1:.4f}")
    print(f"Weighted F1-score : {weighted_f1:.4f}")
    print(f"Balanced Accuracy : {balanced_acc:.4f}")

    print(f"\nTraining Time     : {training_time:.2f} seconds")
    print(f"Prediction Time   : {prediction_time:.2f} seconds")
    print(f"Model Size        : {model_size_mb:.2f} MB")

    print(f"\nSaved model       : {model_path}")
    print(f"Saved metrics     : {metrics_path}")
    print(f"Saved report      : {report_path}")
    print(f"Saved confusion matrix: {cm_path}")
    print(f"Updated leaderboard: {LEADERBOARD_PATH}")

    print(f"\nTOTAL EXECUTION TIME: {total_time:.2f} seconds")

    print("LOGISTIC REGRESSION TRAINING AND EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
