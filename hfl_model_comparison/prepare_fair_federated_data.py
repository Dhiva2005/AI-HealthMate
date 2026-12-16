from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "federated_learning" / "data"
PREPARED = ROOT / "federated_learning" / "prepared_data"

OUTPUT = ROOT / "hfl_model_comparison" / "fair_federated_data"
OUTPUT.mkdir(parents=True, exist_ok=True)

mapping = json.loads(
    (PREPARED / "label_mapping.json").read_text(encoding="utf-8")
)

if all(isinstance(v, (int, float)) for v in mapping.values()):
    label_map = mapping
else:
    label_map = {v: int(k) for k, v in mapping.items()}

summary = []

for hospital in range(1, 4):

    print(f"\n========== HOSPITAL {hospital} ==========")

    df = pd.read_csv(SOURCE / f"hospital_{hospital}.csv")

    target = next(
        c for c in df.columns
        if c.lower() in ["disease", "diseases", "prognosis", "target", "label"]
    )

    feature_columns = [c for c in df.columns if c != target]

    X = df[feature_columns].copy()
    y = df[target].astype(str).map(label_map)

    if y.isna().any():
        raise ValueError(f"Unknown disease labels in Hospital {hospital}")

    y = y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    prefix = f"hospital_{hospital}"

    X_train.to_csv(OUTPUT / f"{prefix}_X_train.csv", index=False)
    X_test.to_csv(OUTPUT / f"{prefix}_X_test.csv", index=False)

    y_train.to_csv(OUTPUT / f"{prefix}_y_train.csv", index=False)
    y_test.to_csv(OUTPUT / f"{prefix}_y_test.csv", index=False)

    summary.append({
        "hospital": hospital,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "features": len(feature_columns),
        "training_classes": int(y_train.nunique()),
        "testing_classes": int(y_test.nunique())
    })

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training classes:", y_train.nunique())
    print("Testing classes:", y_test.nunique())

with open(OUTPUT / "split_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n========== FAIR FEDERATED SPLIT COMPLETED ==========")
print("Total training records:", sum(x["training_records"] for x in summary))
print("Total testing records:", sum(x["testing_records"] for x in summary))
print("Saved to:", OUTPUT)
print("Existing datasets and models were not modified.")
