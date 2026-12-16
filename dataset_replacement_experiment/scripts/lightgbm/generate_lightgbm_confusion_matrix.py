
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import confusion_matrix, accuracy_score


# ==========================================================
# 1. AUTOMATIC PROJECT PATH DETECTION
# ==========================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

EXPERIMENT_DIR = PROJECT_ROOT / "dataset_replacement_experiment"
DATA_DIR = EXPERIMENT_DIR / "data" / "xgboost_benchmark"

OUTPUT_DIR = EXPERIMENT_DIR / "results" / "lightgbm_confusion_matrix"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("AI HEALTHMATE - LIGHTGBM CONFUSION MATRIX")
print("=" * 65)

print("Project:", PROJECT_ROOT)
print("Dataset:", DATA_DIR)
print("Output:", OUTPUT_DIR)


# ==========================================================
# 2. CHECK REQUIRED DATA FILES
# ==========================================================

required_files = {
    "dataset": DATA_DIR / "xgboost_clean_dataset.csv",
    "test_labels": DATA_DIR / "y_test_encoded.npy",
    "test_indices": DATA_DIR / "test_indices.npy",
    "features": DATA_DIR / "feature_list.json",
    "label_mapping": DATA_DIR / "label_mapping.json"
}

for name, path in required_files.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} file: {path}"
        )

print("\nAll dataset files found.")


# ==========================================================
# 3. LOAD FEATURE LIST AND LABEL MAPPING
# ==========================================================

with open(required_files["features"], "r", encoding="utf-8") as f:
    feature_data = json.load(f)

# Support either a plain list or a dictionary.
if isinstance(feature_data, list):
    feature_list = feature_data

elif isinstance(feature_data, dict):
    possible_keys = ["features", "feature_list", "symptoms"]

    feature_list = None

    for key in possible_keys:
        if key in feature_data:
            feature_list = feature_data[key]
            break

    if feature_list is None:
        raise ValueError(
            "Could not identify feature names in feature_list.json"
        )
else:
    raise ValueError("Unexpected feature_list.json format.")


with open(required_files["label_mapping"], "r", encoding="utf-8") as f:
    label_mapping = json.load(f)


# Convert mapping into class ID -> disease name.
if all(str(v).lstrip("-").isdigit() for v in label_mapping.values()):
    inverse_mapping = {
        int(v): str(k)
        for k, v in label_mapping.items()
    }
else:
    inverse_mapping = {
        int(k): str(v)
        for k, v in label_mapping.items()
    }

class_ids = sorted(inverse_mapping.keys())

print("Number of features:", len(feature_list))
print("Number of disease classes:", len(class_ids))


# ==========================================================
# 4. LOAD DATASET AND SAVED TEST SPLIT
# ==========================================================

df = pd.read_csv(required_files["dataset"])

y_test = np.load(required_files["test_labels"])
test_indices = np.load(required_files["test_indices"])

y_test = np.asarray(y_test).reshape(-1).astype(int)

if len(test_indices) != len(y_test):
    raise ValueError(
        "Test indices and test labels have different lengths."
    )

missing_features = [
    col for col in feature_list if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing dataset features: {missing_features[:10]}"
    )

X_test = df.iloc[test_indices][feature_list]

print("Test samples:", len(y_test))
print("Test feature count:", X_test.shape[1])


# ==========================================================
# 5. AUTOMATICALLY FIND SAVED LIGHTGBM MODEL
# ==========================================================

model_extensions = {".pkl", ".joblib", ".txt", ".lgb", ".model"}

model_files = []

for path in EXPERIMENT_DIR.rglob("*"):
    if not path.is_file():
        continue

    if path.suffix.lower() not in model_extensions:
        continue

    name = path.name.lower()

    if "lightgbm" in name or "lgbm" in name:
        model_files.append(path)

if not model_files:
    raise FileNotFoundError(
        "\nNo saved LightGBM model was found.\n"
        "Search your experiment folder for the model file.\n"
        "It must be saved before generating the confusion matrix."
    )

# Prefer files whose names suggest a trained model.
model_files.sort(
    key=lambda p: (
        not any(word in p.name.lower()
                for word in ["model", "best", "final"]),
        len(str(p))
    )
)

print("\nCandidate LightGBM model files:")

for path in model_files:
    print(" -", path)

MODEL_PATH = model_files[0]

print("\nSelected model:", MODEL_PATH)


# ==========================================================
# 6. LOAD MODEL
# ==========================================================

if MODEL_PATH.suffix.lower() in {".pkl", ".joblib"}:
    model = joblib.load(MODEL_PATH)

elif MODEL_PATH.suffix.lower() in {".txt", ".lgb", ".model"}:
    model = lgb.Booster(model_file=str(MODEL_PATH))

else:
    raise ValueError("Unsupported LightGBM model format.")


# ==========================================================
# 7. GENERATE PREDICTIONS
# ==========================================================

print("\nGenerating predictions...")

if isinstance(model, lgb.Booster):

    probabilities = model.predict(X_test)

    if probabilities.ndim == 2:
        predicted_positions = np.argmax(probabilities, axis=1)

        # LightGBM Booster multiclass outputs are ordered
        # according to the model's class index.
        y_pred = np.asarray(class_ids)[predicted_positions]

    else:
        y_pred = np.asarray(probabilities).reshape(-1)

else:

    predictions = np.asarray(model.predict(X_test))

    # Some classifiers return class labels directly.
    # Others may return a probability matrix.
    if predictions.ndim == 2:
        predicted_positions = np.argmax(predictions, axis=1)

        if hasattr(model, "classes_"):
            y_pred = np.asarray(model.classes_)[predicted_positions]
        else:
            y_pred = np.asarray(class_ids)[predicted_positions]

    else:
        y_pred = predictions.reshape(-1)

y_pred = y_pred.astype(int)

if len(y_pred) != len(y_test):
    raise ValueError("Prediction count does not match test labels.")

if not set(np.unique(y_pred)).issubset(set(class_ids)):
    raise ValueError(
        "Predicted class IDs do not match label_mapping.json."
    )

if not set(np.unique(y_test)).issubset(set(class_ids)):
    raise ValueError(
        "Test class IDs do not match label_mapping.json."
    )


# ==========================================================
# 8. VERIFY ACCURACY
# ==========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 65)
print("LIGHTGBM EVALUATION")
print("=" * 65)

print(f"Test samples: {len(y_test)}")
print(f"Accuracy: {accuracy * 100:.4f}%")

if abs(accuracy - 94.3774 / 100) > 0.005:
    warnings.warn(
        "The reproduced accuracy differs from the reported "
        "94.38%. Verify model, feature order, preprocessing, "
        "test split, and label mapping before using the figures."
    )


# ==========================================================
# 9. GENERATE FULL 412 x 412 CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_ids
)

class_names = [
    inverse_mapping[class_id]
    for class_id in class_ids
]

print("\nConfusion matrix shape:", cm.shape)

# Save actual count matrix as CSV.
pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv(
    OUTPUT_DIR / "lightgbm_confusion_matrix_counts.csv"
)


# ==========================================================
# 10. RAW CONFUSION MATRIX
# ==========================================================

sns.set_theme(style="white")

fig, ax = plt.subplots(figsize=(30, 27))

sns.heatmap(
    cm,
    cmap="Blues",
    square=True,
    xticklabels=class_names,
    yticklabels=class_names,
    cbar_kws={"label": "Number of predictions"},
    linewidths=0,
    ax=ax
)

ax.set_title(
    "LightGBM Confusion Matrix (412 Disease Classes)",
    fontsize=19,
    pad=18
)

ax.set_xlabel("Predicted Disease", fontsize=14)
ax.set_ylabel("Actual Disease", fontsize=14)

ax.tick_params(axis="x", labelrotation=90, labelsize=5)
ax.tick_params(axis="y", labelrotation=0, labelsize=5)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "lightgbm_confusion_matrix_412.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "lightgbm_confusion_matrix_412.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================================
# 11. ROW-NORMALIZED CONFUSION MATRIX
# ==========================================================

row_totals = cm.sum(axis=1, keepdims=True)

cm_normalized = np.divide(
    cm.astype(float),
    row_totals,
    out=np.zeros_like(cm, dtype=float),
    where=row_totals != 0
) * 100

# Save normalized matrix as CSV.
pd.DataFrame(
    cm_normalized,
    index=class_names,
    columns=class_names
).to_csv(
    OUTPUT_DIR / "lightgbm_confusion_matrix_normalized.csv"
)

fig, ax = plt.subplots(figsize=(30, 27))

sns.heatmap(
    cm_normalized,
    cmap="Blues",
    square=True,
    xticklabels=class_names,
    yticklabels=class_names,
    vmin=0,
    vmax=100,
    cbar_kws={"label": "Correct/incorrect prediction percentage (%)"},
    linewidths=0,
    ax=ax
)

ax.set_title(
    "Normalized LightGBM Confusion Matrix (412 Disease Classes)",
    fontsize=19,
    pad=18
)

ax.set_xlabel("Predicted Disease", fontsize=14)
ax.set_ylabel("Actual Disease", fontsize=14)

ax.tick_params(axis="x", labelrotation=90, labelsize=5)
ax.tick_params(axis="y", labelrotation=0, labelsize=5)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "lightgbm_confusion_matrix_normalized.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "lightgbm_confusion_matrix_normalized.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================================
# 12. SAVE EXPERIMENT SUMMARY
# ==========================================================

summary = {
    "model": "LightGBM",
    "number_of_classes": len(class_ids),
    "number_of_test_samples": len(y_test),
    "accuracy_percent": round(float(accuracy * 100), 4),
    "confusion_matrix_shape": list(cm.shape),
    "model_path": str(MODEL_PATH)
}

with open(
    OUTPUT_DIR / "confusion_matrix_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)


print("\n" + "=" * 65)
print("CONFUSION MATRIX GENERATION COMPLETED")
print("=" * 65)

print("Output folder:", OUTPUT_DIR)

for file in OUTPUT_DIR.iterdir():
    print("Generated:", file.name)

print("\nCheck the reproduced accuracy before using the figures.")
