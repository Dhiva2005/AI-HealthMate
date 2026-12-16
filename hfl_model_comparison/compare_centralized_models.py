from pathlib import Path
import json
import time
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "hfl_model_comparison" / "data"
MODEL_DIR = ROOT / "hfl_model_comparison" / "models"
RESULT_DIR = ROOT / "hfl_model_comparison" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== LOADING DATA ==========")

df = pd.read_csv(DATA_DIR / "combined_hfl_dataset.csv")
metadata = json.loads(
    (DATA_DIR / "experiment_metadata.json").read_text(encoding="utf-8")
)

feature_columns = metadata["feature_columns"]
X = df[feature_columns]
y = df["disease_label"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", X.shape[1])
print("Classes:", y.nunique())

# Save the common split for reuse by later experiments.
split_dir = DATA_DIR / "splits"
split_dir.mkdir(exist_ok=True)

np.save(split_dir / "train_indices.npy", X_train.index.to_numpy())
np.save(split_dir / "test_indices.npy", X_test.index.to_numpy())

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=300,
        learning_rate=0.1,
        num_leaves=31,
        objective="multiclass",
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
}

results = []

for name, model in models.items():
    print(f"\n========== TRAINING {name.upper()} ==========")

    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    predictions = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_precision": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "training_time_seconds": training_time
    }

    results.append(metrics)

    filename = name.lower().replace(" ", "_")
    model_path = MODEL_DIR / f"{filename}.joblib"

    import joblib
    joblib.dump(model, model_path)

    report = classification_report(
        y_test, predictions, zero_division=0, output_dict=True
    )

    with open(RESULT_DIR / f"{filename}_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("Accuracy:", round(metrics["accuracy"] * 100, 2), "%")
    print("Macro F1:", round(metrics["macro_f1"], 4))
    print("Weighted F1:", round(metrics["weighted_f1"], 4))
    print("Training time:", round(training_time, 2), "seconds")
    print("Saved:", model_path)

results_df = pd.DataFrame(results)
results_df.to_csv(RESULT_DIR / "centralized_model_comparison.csv", index=False)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))
print("\nResults saved in:", RESULT_DIR)
print("Existing models were not modified.")
