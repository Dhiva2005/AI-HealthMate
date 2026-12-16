
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = EXPERIMENT_DIR.parent

NEW_DATASET = EXPERIMENT_DIR / "data" / "new_disease_dataset.csv"
OLD_DATASET = PROJECT_DIR / "data" / "raw" / "Diseases_and_Symptoms_dataset.csv"

RESULTS_DIR = EXPERIMENT_DIR / "results"
MODELS_DIR = EXPERIMENT_DIR / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "diseases"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Match the main Random Forest settings in the original project.
N_ESTIMATORS = 150

# --------------------------------------------------
# 2. CHECK INPUT FILES
# --------------------------------------------------

print("=" * 65)
print("NEW DATASET - RANDOM FOREST EXPERIMENT")
print("=" * 65)

if not NEW_DATASET.exists():
    raise FileNotFoundError(
        f"New dataset not found: {NEW_DATASET}"
    )

if not OLD_DATASET.exists():
    raise FileNotFoundError(
        f"Original dataset not found: {OLD_DATASET}"
    )

start_time = time.time()

# Read headers only to identify the original feature set.
old_columns = pd.read_csv(OLD_DATASET, nrows=0).columns.tolist()
new_columns = pd.read_csv(NEW_DATASET, nrows=0).columns.tolist()

if TARGET not in old_columns or TARGET not in new_columns:
    raise ValueError(
        f"Both datasets must contain the target column '{TARGET}'."
    )

# Preserve the original feature order.
original_features = [
    col for col in old_columns if col != TARGET
]

missing_features = [
    col for col in original_features if col not in new_columns
]

if missing_features:
    raise ValueError(
        "Some original features are missing from the new dataset: "
        + ", ".join(missing_features[:20])
    )

print(f"Original symptom features: {len(original_features)}")
print("Loading the new dataset using only the required columns...")

# Load only the target and original 230 features.
df = pd.read_csv(
    NEW_DATASET,
    usecols=[TARGET] + original_features,
    low_memory=False,
)

# Normalize target labels and remove missing labels.
df[TARGET] = df[TARGET].astype("string").str.strip()
df = df.dropna(subset=[TARGET]).copy()
df = df[df[TARGET] != ""].copy()

# --------------------------------------------------
# 3. KEEP ONLY THE ORIGINAL 100 DISEASE CLASSES
# --------------------------------------------------

old_labels = set(
    pd.read_csv(OLD_DATASET, usecols=[TARGET])[TARGET]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

before_filter = len(df)
df = df[df[TARGET].isin(old_labels)].copy()

print(f"Rows before disease filtering: {before_filter:,}")
print(f"Rows for original disease classes: {len(df):,}")
print(f"Original disease classes available: {len(old_labels)}")
print(f"Classes present after filtering: {df[TARGET].nunique()}")

if df.empty:
    raise ValueError("No rows matched the original disease labels.")

# Convert symptoms to numeric values and verify they are binary.
for col in original_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[original_features].isna().any().any():
    raise ValueError(
        "Missing or non-numeric symptom values were found. "
        "Inspect the dataset before training."
    )

symptom_values = set(
    np.unique(df[original_features].to_numpy())
)

if not symptom_values.issubset({0, 1}):
    raise ValueError(
        f"Symptoms are not all binary. Values found: {symptom_values}"
    )

# --------------------------------------------------
# 4. REMOVE EXACT DUPLICATE RECORDS
# --------------------------------------------------

before_dedup = len(df)
df = df.drop_duplicates(subset=[TARGET] + original_features).copy()
removed_duplicates = before_dedup - len(df)

print(f"Exact duplicate records removed: {removed_duplicates:,}")
print(f"Rows remaining: {len(df):,}")

# Each disease needs enough records for a reliable split.
class_counts = df[TARGET].value_counts()
small_classes = class_counts[class_counts < 2]

if len(small_classes):
    raise ValueError(
        "Some disease classes have fewer than 2 records: "
        + str(small_classes.to_dict())
    )

# --------------------------------------------------
# 5. SPLIT BY SYMPTOM PATTERN
# --------------------------------------------------
# Identical symptom patterns must not appear in both sets.
# This helps reduce overly optimistic accuracy caused by
# the same symptom pattern appearing in training and testing.

X = df[original_features].astype("int8")
y = df[TARGET].astype(str)

groups = pd.util.hash_pandas_object(
    X, index=False
).to_numpy()

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

chosen_split = None
all_classes = set(y.unique())

for train_idx, test_idx in splitter.split(X, y, groups):
    train_classes = set(y.iloc[train_idx])
    test_classes = set(y.iloc[test_idx])

    if train_classes == all_classes and test_classes == all_classes:
        chosen_split = (train_idx, test_idx)
        break

if chosen_split is None:
    raise ValueError(
        "Could not find a group-based split containing every disease "
        "in both sets. No model was trained. Review class counts or "
        "choose a suitable evaluation strategy."
    )

train_idx, test_idx = chosen_split

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = set(groups[train_idx])
test_groups = set(groups[test_idx])
overlapping_groups = train_groups & test_groups

print("\nTRAIN / TEST SPLIT")
print("-" * 45)
print(f"Training rows: {len(X_train):,}")
print(f"Testing rows: {len(X_test):,}")
print(f"Training disease classes: {y_train.nunique()}")
print(f"Testing disease classes: {y_test.nunique()}")
print(f"Shared symptom patterns across sets: {len(overlapping_groups)}")

if overlapping_groups:
    raise RuntimeError(
        "Symptom-pattern overlap detected between train and test."
    )

# --------------------------------------------------
# 6. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")
print("Trees:", N_ESTIMATORS)
print("Random state:", RANDOM_STATE)

model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

model.fit(X_train, y_train)

# --------------------------------------------------
# 7. EVALUATE THE MODEL
# --------------------------------------------------

print("Evaluating model...")
y_pred = model.predict(X_test)

metrics = {
    "experiment": "new_dataset_shared_100_diseases",
    "dataset": str(NEW_DATASET),
    "target_column": TARGET,
    "number_of_features": len(original_features),
    "number_of_classes": int(y.nunique()),
    "total_rows_after_filtering_and_deduplication": int(len(df)),
    "duplicate_records_removed": int(removed_duplicates),
    "training_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "test_size_fraction": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "n_estimators": N_ESTIMATORS,
    "class_weight": "balanced_subsample",
    "split_method": "GroupShuffleSplit by symptom pattern",
    "overlapping_symptom_patterns": int(len(overlapping_groups)),
    "test_accuracy": float(accuracy_score(y_test, y_pred)),
    "test_macro_precision": float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    ),
    "test_macro_recall": float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    ),
    "test_macro_f1": float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    ),
    "test_weighted_f1": float(
        f1_score(y_test, y_pred, average="weighted", zero_division=0)
    ),
    "test_balanced_accuracy": float(
        balanced_accuracy_score(y_test, y_pred)
    ),
    "training_seconds": round(time.time() - start_time, 2),
}

# --------------------------------------------------
# 8. SAVE MODEL, METRICS, AND REPORTS
# --------------------------------------------------

model_path = MODELS_DIR / "new_random_forest_shared_100.joblib"
metrics_path = RESULTS_DIR / "new_random_forest_metrics.json"
report_path = RESULTS_DIR / "new_random_forest_classification_report.txt"
matrix_path = RESULTS_DIR / "new_random_forest_confusion_matrix.csv"

joblib.dump(model, model_path)

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

report = classification_report(
    y_test,
    y_pred,
    labels=sorted(all_classes),
    zero_division=0,
)

report_path.write_text(report, encoding="utf-8")

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=sorted(all_classes),
)

pd.DataFrame(
    matrix,
    index=sorted(all_classes),
    columns=sorted(all_classes),
).to_csv(matrix_path, encoding="utf-8")

# Save feature order so future prediction code uses the same columns.
feature_path = MODELS_DIR / "new_random_forest_features.json"
feature_path.write_text(
    json.dumps(original_features, indent=2),
    encoding="utf-8",
)

# --------------------------------------------------
# 9. PRINT FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("RANDOM FOREST TEST RESULTS")
print("=" * 65)

print(f"Test accuracy:          {metrics['test_accuracy']:.4%}")
print(f"Macro precision:        {metrics['test_macro_precision']:.4%}")
print(f"Macro recall:           {metrics['test_macro_recall']:.4%}")
print(f"Macro F1-score:         {metrics['test_macro_f1']:.4%}")
print(f"Weighted F1-score:      {metrics['test_weighted_f1']:.4%}")
print(f"Balanced accuracy:      {metrics['test_balanced_accuracy']:.4%}")
print(f"Training time:          {metrics['training_seconds']:.2f} seconds")

print("\nSaved files:")
print(f"Model:       {model_path}")
print(f"Metrics:     {metrics_path}")
print(f"Report:      {report_path}")
print(f"Confusion matrix: {matrix_path}")
print(f"Feature order:    {feature_path}")

print("\nExperiment completed. The original project files were not modified.")
