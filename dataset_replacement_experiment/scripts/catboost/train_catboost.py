
import os
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_DIR = ROOT / "data" / "xgboost_benchmark"
MODEL_DIR = ROOT / "models" / "catboost"
RESULT_DIR = ROOT / "results" / "catboost"

LEADERBOARD_PATH = (
    ROOT / "results" / "model_comparison" / "leaderboard.csv"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = BENCHMARK_DIR / "xgboost_clean_dataset.csv"

# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

ITERATIONS = 100
LEARNING_RATE = 0.1
DEPTH = 5
RANDOM_SEED = 42
THREAD_COUNT = 4

# ============================================================
# 3. TIME FORMATTING
# ============================================================

def format_time(seconds):

    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


# ============================================================
# 4. CATBOOST CALLBACK WITH LIVE PROGRESS
# ============================================================

class TrainingProgress:

    def __init__(self, total_iterations):

        self.total = total_iterations
        self.start_time = None

    def after_iteration(self, info):

        if self.start_time is None:
            self.start_time = time.time()

        completed = info.iteration + 1

        elapsed = time.time() - self.start_time

        progress = min(completed / self.total, 1.0)

        if progress > 0:
            eta = (elapsed / progress) - elapsed
        else:
            eta = 0

        bar_length = 30

        filled = int(bar_length * progress)

        bar = (
            "#" * filled
            + "-" * (bar_length - filled)
        )

        print(
            f"\rCatBoost Training: [{bar}] "
            f"{progress * 100:6.2f}% | "
            f"{completed}/{self.total} | "
            f"Elapsed: {format_time(elapsed)} | "
            f"Remaining: {format_time(eta)}",
            end="",
            flush=True
        )

        if completed >= self.total:
            print()

        # True means CatBoost should continue training.
        return True


# ============================================================
# 5. OVERALL PROGRESS
# ============================================================

overall_start = time.time()


def show_stage(message, percentage):

    elapsed = time.time() - overall_start

    print(
        f"\n[OVERALL] {message}: {percentage:.1f}% | "
        f"Total elapsed: {format_time(elapsed)}"
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

print("=" * 75)
print("CATBOOST MULTICLASS TRAINING WITH LIVE PROGRESS")
print("=" * 75)


# ============================================================
# STAGE 1: LOAD DATA
# ============================================================

print("\n[STAGE 1/5] Loading benchmark data...")

load_start = time.time()

metadata = json.loads(
    (BENCHMARK_DIR / "split_metadata.json").read_text(
        encoding="utf-8"
    )
)

feature_list = json.loads(
    (BENCHMARK_DIR / "feature_list.json").read_text(
        encoding="utf-8"
    )
)

label_mapping = json.loads(
    (BENCHMARK_DIR / "label_mapping.json").read_text(
        encoding="utf-8"
    )
)

train_indices = np.load(
    BENCHMARK_DIR / "train_indices.npy"
)

test_indices = np.load(
    BENCHMARK_DIR / "test_indices.npy"
)

y_train = np.load(
    BENCHMARK_DIR / "y_train_encoded.npy"
)

y_test = np.load(
    BENCHMARK_DIR / "y_test_encoded.npy"
)

df = pd.read_csv(DATA_PATH)

X = df[feature_list].astype(np.uint8)

X_train = X.iloc[train_indices].reset_index(drop=True)
X_test = X.iloc[test_indices].reset_index(drop=True)

# ------------------------------------------------------------
# DATA VALIDATION
# ------------------------------------------------------------

assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

assert len(X_train) == metadata["train_records"]
assert len(X_test) == metadata["test_records"]

assert X_train.shape[1] == metadata["feature_count"]

assert len(label_mapping) == metadata["disease_classes"]

assert len(np.unique(y_train)) == metadata["train_classes"]
assert len(np.unique(y_test)) == metadata["test_classes"]

print(f"Training records : {len(X_train)}")
print(f"Testing records  : {len(X_test)}")
print(f"Features         : {X_train.shape[1]}")
print(f"Disease classes  : {len(label_mapping)}")

print(
    f"Data loading completed in "
    f"{time.time() - load_start:.2f} seconds."
)

show_stage("Data loading completed", 10)


# ============================================================
# STAGE 2: INITIALIZE MODEL
# ============================================================

print("\n[STAGE 2/5] Initializing CatBoost model...")

model = CatBoostClassifier(

    iterations=ITERATIONS,

    learning_rate=LEARNING_RATE,

    depth=DEPTH,

    loss_function="MultiClass",

    eval_metric="MultiClass",

    random_seed=RANDOM_SEED,

    task_type="CPU",

    thread_count=THREAD_COUNT,

    bootstrap_type="Bernoulli",

    subsample=0.8,

    verbose=False,

    allow_writing_files=False
)

print("Model initialized successfully.")

show_stage("Model initialization completed", 15)


# ============================================================
# STAGE 3: TRAIN MODEL
# ============================================================

print("\n[STAGE 3/5] Starting CatBoost training...")

print(f"Total iterations : {ITERATIONS}")
print(f"Tree depth       : {DEPTH}")
print(f"Thread count     : {THREAD_COUNT}")

print("\nLive training progress:\n")

progress_callback = TrainingProgress(ITERATIONS)

training_start = time.time()

model.fit(
    X_train,
    y_train,
    callbacks=[progress_callback],
    verbose=False
)

training_time = time.time() - training_start

best_iteration = model.get_best_iteration()

if best_iteration is None or best_iteration < 0:
    best_iteration = ITERATIONS - 1

print(
    f"\nTraining completed in "
    f"{training_time:.2f} seconds."
)

print(f"Best iteration: {best_iteration}")

show_stage("Model training completed", 80)


# ============================================================
# STAGE 4: EVALUATION
# ============================================================

print("\n[STAGE 4/5] Evaluating CatBoost model...")

evaluation_start = time.time()

print("Generating predictions...")

prediction_start = time.time()

y_pred = model.predict(X_test)

y_pred = np.asarray(y_pred).reshape(-1).astype(int)

prediction_time = time.time() - prediction_start

print(
    f"Prediction completed in "
    f"{prediction_time:.2f} seconds."
)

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

balanced_acc = balanced_accuracy_score(
    y_test, y_pred
)

class_names = [
    label_mapping[str(i)]
    for i in range(len(label_mapping))
]

class_labels = np.arange(len(class_names))

print("Generating classification report...")

report_text = classification_report(
    y_test,
    y_pred,
    labels=class_labels,
    target_names=class_names,
    zero_division=0
)

report_json = classification_report(
    y_test,
    y_pred,
    labels=class_labels,
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

print("Generating confusion matrix...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
)

evaluation_time = time.time() - evaluation_start

show_stage("Evaluation completed", 95)


# ============================================================
# STAGE 5: SAVE RESULTS
# ============================================================

print("\n[STAGE 5/5] Saving model and experiment results...")

save_start = time.time()

model_path = MODEL_DIR / "catboost_412_classes.cbm"

model.save_model(str(model_path))

model_size_mb = (
    os.path.getsize(model_path) / (1024 * 1024)
)

# ------------------------------------------------------------
# SAVE METRICS
# ------------------------------------------------------------

metrics = {

    "model": "CatBoost",

    "benchmark": "clean_412_class_group_split",

    "records": len(df),

    "training_records": len(X_train),

    "testing_records": len(X_test),

    "features": X_train.shape[1],

    "classes": len(label_mapping),

    "accuracy": float(accuracy),

    "accuracy_percent": float(accuracy * 100),

    "macro_precision": float(macro_precision),

    "macro_recall": float(macro_recall),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "balanced_accuracy": float(balanced_acc),

    "training_time_seconds": float(training_time),

    "prediction_time_seconds": float(prediction_time),

    "evaluation_time_seconds": float(evaluation_time),

    "model_size_mb": float(model_size_mb),

    "iterations": ITERATIONS,

    "best_iteration": int(best_iteration),

    "learning_rate": LEARNING_RATE,

    "depth": DEPTH,

    "thread_count": THREAD_COUNT,

    "random_seed": RANDOM_SEED
}

(RESULT_DIR / "catboost_metrics.json").write_text(
    json.dumps(metrics, indent=4),
    encoding="utf-8"
)

# ------------------------------------------------------------
# SAVE CLASSIFICATION REPORT
# ------------------------------------------------------------

(RESULT_DIR / "catboost_classification_report.txt").write_text(
    report_text,
    encoding="utf-8"
)

(RESULT_DIR / "catboost_classification_report.json").write_text(
    json.dumps(report_json, indent=4),
    encoding="utf-8"
)

# ------------------------------------------------------------
# SAVE CONFUSION MATRIX
# ------------------------------------------------------------

pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv(
    RESULT_DIR / "catboost_confusion_matrix.csv"
)

# ------------------------------------------------------------
# UPDATE LEADERBOARD
# ------------------------------------------------------------

leaderboard_row = {

    "model": "CatBoost",

    "benchmark": "clean_412_class_group_split",

    "records": len(df),

    "classes": len(label_mapping),

    "accuracy_percent": accuracy * 100,

    "macro_precision": macro_precision,

    "macro_recall": macro_recall,

    "macro_f1": macro_f1,

    "weighted_f1": weighted_f1,

    "balanced_accuracy": balanced_acc,

    "training_time_seconds": training_time,

    "prediction_time_seconds": prediction_time,

    "model_size_mb": model_size_mb
}

if LEADERBOARD_PATH.exists():

    leaderboard = pd.read_csv(LEADERBOARD_PATH)

    leaderboard = leaderboard[
        leaderboard["model"].astype(str).str.lower() != "catboost"
    ]

else:

    leaderboard = pd.DataFrame()

leaderboard = pd.concat(
    [
        leaderboard,
        pd.DataFrame([leaderboard_row])
    ],
    ignore_index=True
)

leaderboard.to_csv(
    LEADERBOARD_PATH,
    index=False
)

print(
    f"Saving completed in "
    f"{time.time() - save_start:.2f} seconds."
)

show_stage("Results saved", 100)


# ============================================================
# FINAL SUMMARY
# ============================================================

total_time = time.time() - overall_start

print("\n" + "=" * 75)
print("FINAL CATBOOST EVALUATION RESULTS")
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

print(f"Saved metrics     : {RESULT_DIR / 'catboost_metrics.json'}")

print(
    f"Saved report      : "
    f"{RESULT_DIR / 'catboost_classification_report.txt'}"
)

print(
    f"Saved confusion matrix: "
    f"{RESULT_DIR / 'catboost_confusion_matrix.csv'}"
)

print(f"Updated leaderboard: {LEADERBOARD_PATH}")

print(f"\nTOTAL EXECUTION TIME: {total_time:.2f} seconds")

print("CATBOOST TRAINING AND EVALUATION COMPLETED")

print("=" * 75)
