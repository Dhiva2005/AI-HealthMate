import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "xgboost_benchmark"
MODEL_DIR = BASE / "models" / "xgboost"
RESULT_DIR = BASE / "results" / "xgboost"
COMPARISON_DIR = BASE / "results" / "model_comparison"

for folder in [MODEL_DIR, RESULT_DIR, COMPARISON_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

TOTAL_ROUNDS = 150
START_TIME = time.time()


def show_progress(stage, completed, total, stage_start):
    percentage = completed / total * 100
    elapsed = time.time() - stage_start

    if completed > 0:
        estimated_total = elapsed / (completed / total)
        remaining = max(0, estimated_total - elapsed)
    else:
        remaining = 0

    bar_length = 30
    filled = int(bar_length * percentage / 100)
    bar = "#" * filled + "-" * (bar_length - filled)

    print(
        f"\r{stage}: [{bar}] {percentage:6.2f}% "
        f"| {completed}/{total} "
        f"| Elapsed: {elapsed:.1f}s "
        f"| Remaining: {remaining:.1f}s",
        end="",
        flush=True
    )

    if completed == total:
        print()


def overall_progress(stage, percentage):
    elapsed = time.time() - START_TIME
    print(
        f"\n[OVERALL] {stage}: {percentage:.1f}% "
        f"| Total elapsed: {elapsed:.1f}s",
        flush=True
    )


class ProgressCallback(xgb.callback.TrainingCallback):

    def __init__(self, total_rounds):
        self.total_rounds = total_rounds
        self.start_time = None

    def before_training(self, model):
        self.start_time = time.time()
        return model

    def after_iteration(self, model, epoch, evals_log):
        completed = epoch + 1
        show_progress(
            "XGBoost Training",
            completed,
            self.total_rounds,
            self.start_time
        )
        return False


print("=" * 75)
print("XGBOOST MULTICLASS TRAINING WITH LIVE PROGRESS")
print("=" * 75)

# STAGE 1: LOAD DATA
stage_start = time.time()
print("\n[STAGE 1/5] Loading benchmark data...")

df = pd.read_csv(DATA_DIR / "xgboost_clean_dataset.csv")

with open(DATA_DIR / "feature_list.json", encoding="utf-8") as f:
    features = json.load(f)

with open(DATA_DIR / "label_mapping.json", encoding="utf-8") as f:
    label_mapping = json.load(f)

train_idx = np.load(DATA_DIR / "train_indices.npy")
test_idx = np.load(DATA_DIR / "test_indices.npy")

y_train = np.load(DATA_DIR / "y_train_encoded.npy")
y_test = np.load(DATA_DIR / "y_test_encoded.npy")

X = df[features]
X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

num_classes = len(label_mapping)

print(f"Data loading completed in {time.time() - stage_start:.2f}s")
print(f"Training records : {len(X_train)}")
print(f"Testing records  : {len(X_test)}")
print(f"Features         : {len(features)}")
print(f"Disease classes  : {num_classes}")

overall_progress("Data loading completed", 10)

# STAGE 2: INITIALIZE MODEL
print("\n[STAGE 2/5] Initializing XGBoost model...")

model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    eval_metric="mlogloss",
    n_estimators=TOTAL_ROUNDS,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    tree_method="hist",
    device="cpu",
    n_jobs=-1,
    random_state=42,
    verbosity=0,
    callbacks=[ProgressCallback(TOTAL_ROUNDS)]
)

print("Model initialized.")
overall_progress("Model initialization completed", 15)

# STAGE 3: TRAIN MODEL
print("\n[STAGE 3/5] Starting model training...")
print(f"Total boosting rounds: {TOTAL_ROUNDS}")
print("Please wait while the model trains.\n")

training_start = time.time()

model.fit(X_train, y_train)

training_time = time.time() - training_start

print(f"\nTraining completed in {training_time:.2f} seconds.")
overall_progress("Model training completed", 80)

# STAGE 4: EVALUATION
print("\n[STAGE 4/5] Evaluating model...")

evaluation_start = time.time()

print("Generating predictions...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Prediction completed.")

macro_precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

balanced_accuracy = balanced_accuracy_score(y_test, y_pred)

target_names = [label_mapping[str(i)] for i in range(num_classes)]
labels = list(range(num_classes))

print("Generating classification report...")

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

report_text = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=target_names,
    zero_division=0
)

print("Generating confusion matrix...")

cm = confusion_matrix(y_test, y_pred, labels=labels)

pd.DataFrame(
    cm,
    index=target_names,
    columns=target_names
).to_csv(RESULT_DIR / "xgboost_confusion_matrix.csv")

with open(
    RESULT_DIR / "xgboost_classification_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

with open(
    RESULT_DIR / "xgboost_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report_text)

prediction_time = time.time() - evaluation_start

overall_progress("Evaluation completed", 95)

# STAGE 5: SAVE MODEL AND RESULTS
print("\n[STAGE 5/5] Saving model and experiment results...")

save_start = time.time()

model_path = MODEL_DIR / "xgboost_412_classes.json"
model.save_model(str(model_path))

metrics = {
    "model": "XGBoost",
    "dataset": "xgboost_clean_dataset.csv",
    "records": len(df),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "features": len(features),
    "disease_classes": num_classes,
    "accuracy": accuracy,
    "accuracy_percent": accuracy * 100,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "balanced_accuracy": balanced_accuracy,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "model_size_mb": model_path.stat().st_size / (1024 * 1024),
    "configuration": {
        "n_estimators": TOTAL_ROUNDS,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 2,
        "tree_method": "hist",
        "device": "cpu",
        "random_state": 42
    }
}

with open(
    RESULT_DIR / "xgboost_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

leaderboard_path = COMPARISON_DIR / "leaderboard.csv"

new_row = pd.DataFrame([{
    "model": "XGBoost",
    "benchmark": "clean_412_class_group_split",
    "records": len(df),
    "classes": num_classes,
    "accuracy_percent": accuracy * 100,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "balanced_accuracy": balanced_accuracy,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "model_size_mb": metrics["model_size_mb"]
}])

if leaderboard_path.exists():
    leaderboard = pd.read_csv(leaderboard_path)
    leaderboard = pd.concat(
        [
            leaderboard[leaderboard["model"] != "XGBoost"],
            new_row
        ],
        ignore_index=True
    )
else:
    leaderboard = new_row

leaderboard.to_csv(leaderboard_path, index=False)

save_time = time.time() - save_start

print(f"Saving completed in {save_time:.2f} seconds.")
overall_progress("Results saved", 100)

# FINAL RESULTS
print("\n" + "=" * 75)
print("FINAL XGBOOST EVALUATION RESULTS")
print("=" * 75)

print(f"Accuracy          : {accuracy * 100:.2f}%")
print(f"Macro Precision   : {macro_precision:.4f}")
print(f"Macro Recall      : {macro_recall:.4f}")
print(f"Macro F1-score    : {macro_f1:.4f}")
print(f"Weighted F1-score : {weighted_f1:.4f}")
print(f"Balanced Accuracy : {balanced_accuracy:.4f}")

print(f"\nTraining Time     : {training_time:.2f} seconds")
print(f"Prediction Time   : {prediction_time:.2f} seconds")
print(f"Model Size        : {metrics['model_size_mb']:.2f} MB")

print("\nSaved model       :", model_path)
print("Saved metrics     :", RESULT_DIR / "xgboost_metrics.json")
print("Saved report      :", RESULT_DIR / "xgboost_classification_report.txt")
print("Saved confusion matrix:", RESULT_DIR / "xgboost_confusion_matrix.csv")
print("Updated leaderboard:", leaderboard_path)

print("\nTOTAL EXECUTION TIME:", f"{time.time() - START_TIME:.2f} seconds")
print("XGBOOST TRAINING AND EVALUATION COMPLETED")
print("=" * 75)
