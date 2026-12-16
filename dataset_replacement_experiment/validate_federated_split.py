import json
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.model_selection import StratifiedKFold

DATA = Path("dataset_replacement_experiment/data/xgboost_benchmark")

train_idx = np.load(DATA / "train_indices.npy")
test_idx = np.load(DATA / "test_indices.npy")
y_train = np.load(DATA / "y_train_encoded.npy")
y_test = np.load(DATA / "y_test_encoded.npy")

with open(DATA / "label_mapping.json", encoding="utf-8") as f:
    label_mapping = json.load(f)

with open(DATA / "split_metadata.json", encoding="utf-8") as f:
    split_metadata = json.load(f)

print("=" * 65)
print("FEDERATED LEARNING SPLIT VALIDATION")
print("=" * 65)

print("\nExisting split metadata:")
print(json.dumps(split_metadata, indent=2))

print("\nDataset split:")
print("Training indices:", len(train_idx))
print("Testing indices :", len(test_idx))
print("Training labels :", len(y_train))
print("Testing labels  :", len(y_test))
print("Disease classes :", len(label_mapping))

print("\nIndex validation:")
print("Duplicate train indices:", len(train_idx) - len(np.unique(train_idx)))
print("Duplicate test indices :", len(test_idx) - len(np.unique(test_idx)))
print("Train/test overlap     :", len(np.intersect1d(train_idx, test_idx)))

counts = Counter(y_train)
print("\nTraining class distribution:")
print("Classes represented:", len(counts))
print("Minimum samples in a class:", min(counts.values()))
print("Maximum samples in a class:", max(counts.values()))
print("Average samples per class:", round(len(y_train) / len(counts), 2))

print("\nThree-hospital partition feasibility:")
if min(counts.values()) >= 3:
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for hospital, (_, validation_indices) in enumerate(
        splitter.split(np.zeros(len(y_train)), y_train), start=1
    ):
        hospital_labels = y_train[validation_indices]
        hospital_counts = Counter(hospital_labels)

        print(
            f"Hospital {hospital}: "
            f"{len(validation_indices)} records | "
            f"{len(hospital_counts)} classes | "
            f"minimum class samples: {min(hospital_counts.values())}"
        )
else:
    print("WARNING: Some classes have fewer than 3 training records.")
    print("We need to inspect rare-class distribution before partitioning.")

print("\nVALIDATION COMPLETED")
