from pathlib import Path
import json
import time
import joblib
import pandas as pd
import numpy as np

from lightgbm import LGBMClassifier, log_evaluation
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "federated_learning" / "data"
EXP_DATA = ROOT / "hfl_model_comparison" / "data"
OUTPUT = ROOT / "hfl_model_comparison" / "federated_lightgbm"

MODEL_DIR = OUTPUT / "local_models"
RESULT_DIR = OUTPUT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

def format_time(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m {seconds % 60}s"

print("\n========== FEDERATED LIGHTGBM TRAINING ==========")

metadata = json.loads(
    (EXP_DATA / "experiment_metadata.json").read_text(encoding="utf-8")
)

feature_columns = metadata["feature_columns"]
class_count = len(json.loads(
    (ROOT / "federated_learning" / "prepared_data" /
     "label_mapping.json").read_text(encoding="utf-8")
))

test_indices = np.load(EXP_DATA / "splits" / "test_indices.npy")
combined = pd.read_csv(EXP_DATA / "combined_hfl_dataset.csv")

X_test = combined.loc[test_indices, feature_columns].copy()
y_test = combined.loc[test_indices, "disease_label"].astype(int)

# LightGBM-safe feature names; original feature order is preserved.
safe_features = [f"feature_{i}" for i in range(len(feature_columns))]
X_test.columns = safe_features

mapping = json.loads(
    (ROOT / "federated_learning" / "prepared_data" /
     "label_mapping.json").read_text(encoding="utf-8")
)

if all(isinstance(v, (int, float)) for v in mapping.values()):
    label_map = mapping
else:
    label_map = {v: int(k) for k, v in mapping.items()}

local_models = []
training_times = []

for hospital in [1, 2, 3]:

    print(f"\n{'=' * 55}")
    print(f" HOSPITAL {hospital}/3 - LIGHTGBM TRAINING")
    print(f"{'=' * 55}")

    file = SOURCE / f"hospital_{hospital}.csv"
    df = pd.read_csv(file)

    target = next(
        c for c in df.columns
        if c.lower() in ["disease", "diseases", "prognosis", "target", "label"]
    )

    X = df[feature_columns].copy()
    X.columns = safe_features

    y = df[target].astype(str).map(label_map)

    if y.isna().any():
        raise ValueError(f"Unmapped disease labels in hospital {hospital}")

    y = y.astype(int)

    model = LGBMClassifier(
        objective="multiclass",
        num_class=class_count,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    start = time.time()

    model.fit(
        X,
        y,
        callbacks=[log_evaluation(period=10)]
    )

    elapsed = time.time() - start

    local_models.append(model)
    training_times.append(elapsed)

    model_path = MODEL_DIR / f"hospital_{hospital}_lightgbm.joblib"
    joblib.dump(model, model_path)

    print(f"\nHospital {hospital} completed: 100%")
    print("Training time:", format_time(elapsed))
    print("Model saved:", model_path)

# Federated probability ensemble.
print("\n========== FEDERATED ENSEMBLE ==========")

probabilities = []

for hospital, model in enumerate(local_models, start=1):

    print(f"Predicting with Hospital {hospital} model...")

    local_prob = model.predict_proba(X_test)

    aligned = np.zeros((len(X_test), class_count))

    for index, class_label in enumerate(model.classes_):
        aligned[:, int(class_label)] = local_prob[:, index]

    probabilities.append(aligned)

ensemble_probabilities = np.mean(probabilities, axis=0)
predictions = np.argmax(ensemble_probabilities, axis=1)

metrics = {
    "method": "Federated LightGBM Probability Ensemble",
    "accuracy": float(accuracy_score(y_test, predictions)),
    "macro_precision": float(
        precision_score(y_test, predictions, average="macro", zero_division=0)
    ),
    "macro_recall": float(
        recall_score(y_test, predictions, average="macro", zero_division=0)
    ),
    "macro_f1": float(
        f1_score(y_test, predictions, average="macro", zero_division=0)
    ),
    "weighted_f1": float(
        f1_score(y_test, predictions, average="weighted", zero_division=0)
    ),
    "total_local_training_time_seconds": float(sum(training_times)),
    "hospital_training_times_seconds": training_times
}

with open(RESULT_DIR / "federated_lightgbm_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open(RESULT_DIR / "classification_report.json", "w") as f:
    json.dump(
        classification_report(
            y_test, predictions, zero_division=0, output_dict=True
        ),
        f, indent=4
    )

np.save(
    RESULT_DIR / "federated_lightgbm_probabilities.npy",
    ensemble_probabilities
)

print("\n========== FINAL RESULTS ==========")
print(f"Accuracy:       {metrics['accuracy'] * 100:.2f}%")
print(f"Macro Precision: {metrics['macro_precision']:.4f}")
print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
print(f"Macro F1:        {metrics['macro_f1']:.4f}")
print(f"Weighted F1:     {metrics['weighted_f1']:.4f}")

print("\nHospital training times:")
for i, elapsed in enumerate(training_times, start=1):
    print(f"Hospital {i}: {format_time(elapsed)}")

print("\nTotal local training time:", format_time(sum(training_times)))
print("Results saved:", RESULT_DIR)
print("\nExisting models and datasets remain untouched.")
