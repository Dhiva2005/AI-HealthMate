import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "data" / "xgboost_benchmark"
RESULT_DIR = BASE / "results" / "xgboost"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "xgboost_clean_dataset.csv"

print("=" * 65)
print("CREATING FIXED GROUP-AWARE TRAIN/TEST SPLIT")
print("=" * 65)

df = pd.read_csv(DATA_FILE)

X = df.drop(columns=["diseases"])
y = df["diseases"].astype(str)

# Identify identical symptom patterns.
groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

# Check that each hash corresponds to only one actual feature pattern.
pattern_check = pd.DataFrame({
    "pattern": groups,
    "features": X.astype(str).agg("|".join, axis=1)
})
collision_count = pattern_check.groupby("pattern")["features"].nunique().gt(1).sum()

if collision_count:
    raise ValueError(
        f"Detected {collision_count} hash collisions. "
        "Stop and use collision-safe grouping."
    )

classes = set(y.unique())
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

# Retry deterministic seeds until every class appears in both sets.
selected_split = None

for seed in range(42, 242):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=seed
    )

    train_idx, test_idx = next(splitter.split(X, y, groups))

    train_classes = set(y.iloc[train_idx].unique())
    test_classes = set(y.iloc[test_idx].unique())

    if train_classes == classes and test_classes == classes:
        selected_split = (train_idx, test_idx, seed)
        break

if selected_split is None:
    raise RuntimeError(
        "Could not find a split containing all disease classes "
        "in both train and test after 200 attempts."
    )

train_idx, test_idx, selected_seed = selected_split

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Verify no symptom pattern crosses the train/test boundary.
train_groups = set(groups[train_idx])
test_groups = set(groups[test_idx])
overlap = train_groups.intersection(test_groups)

if overlap:
    raise RuntimeError(
        f"Data leakage detected: {len(overlap)} patterns overlap."
    )

# Encode labels consistently for all models.
encoder = LabelEncoder()
encoder.fit(y)

y_train_encoded = encoder.transform(y_train)
y_test_encoded = encoder.transform(y_test)

np.save(DATA_DIR / "train_indices.npy", train_idx)
np.save(DATA_DIR / "test_indices.npy", test_idx)
np.save(DATA_DIR / "y_train_encoded.npy", y_train_encoded)
np.save(DATA_DIR / "y_test_encoded.npy", y_test_encoded)

with open(DATA_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
    json.dump(
        {str(i): str(label) for i, label in enumerate(encoder.classes_)},
        f,
        indent=2
    )

with open(DATA_DIR / "feature_list.json", "w", encoding="utf-8") as f:
    json.dump(list(X.columns), f, indent=2)

metadata = {
    "dataset": "xgboost_clean_dataset.csv",
    "total_records": len(df),
    "feature_count": X.shape[1],
    "disease_classes": len(classes),
    "train_records": len(train_idx),
    "test_records": len(test_idx),
    "test_size": 0.20,
    "random_state": selected_seed,
    "train_classes": len(train_classes),
    "test_classes": len(test_classes),
    "train_test_pattern_overlap": len(overlap),
    "hash_collision_count": int(collision_count),
    "label_encoding": "sklearn LabelEncoder"
}

with open(DATA_DIR / "split_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\nSPLIT SUMMARY")
print("-" * 65)
print(f"Total records       : {len(df)}")
print(f"Training records    : {len(train_idx)}")
print(f"Testing records     : {len(test_idx)}")
print(f"Features            : {X.shape[1]}")
print(f"Disease classes     : {len(classes)}")
print(f"Training classes    : {len(train_classes)}")
print(f"Testing classes     : {len(test_classes)}")
print(f"Selected random seed: {selected_seed}")
print(f"Pattern overlap     : {len(overlap)}")
print(f"Hash collisions     : {collision_count}")

print("\nSaved split files and metadata in:", DATA_DIR)
print("FIXED SPLIT CREATED SUCCESSFULLY")
