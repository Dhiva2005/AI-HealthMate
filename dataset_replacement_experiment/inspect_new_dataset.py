import pandas as pd
import json
import os

file_path = r"dataset_replacement_experiment\data\new_disease_dataset.csv"
output_path = r"dataset_replacement_experiment\results_new_dataset\dataset_audit.json"

print("\nLoading new disease dataset...")
df = pd.read_csv(file_path, low_memory=False)

print("\n========== DATASET OVERVIEW ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Memory usage (MB):", round(df.memory_usage(deep=True).sum() / (1024**2), 2))

print("\n========== COLUMN NAMES ==========")
for col in df.columns:
    print(col)

print("\n========== DATA TYPES ==========")
print(df.dtypes.to_string())

print("\n========== DATA QUALITY ==========")
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

print("\n========== POSSIBLE TARGET COLUMNS ==========")
candidates = [
    col for col in df.columns
    if any(word in col.lower() for word in
           ["disease", "diagnosis", "prognosis", "target", "label"])
]

target_info = {}

for col in candidates:
    print(f"\nTarget candidate: {col}")
    print("Unique values:", df[col].nunique(dropna=True))
    print("Top 10 labels:")
    print(df[col].value_counts(dropna=False).head(10).to_string())

    target_info[col] = {
        "unique_values": int(df[col].nunique(dropna=True)),
        "top_labels": {
            str(k): int(v)
            for k, v in df[col].value_counts().head(10).items()
        }
    }

audit = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "column_names": df.columns.tolist(),
    "data_types": {k: str(v) for k, v in df.dtypes.items()},
    "missing_values": int(df.isnull().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "target_candidates": target_info
}

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=4, ensure_ascii=False)

print("\n========== AUDIT COMPLETED ==========")
print("Audit saved to:", output_path)
