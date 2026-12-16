from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "federated_learning" / "data"
PREPARED_DIR = ROOT / "federated_learning" / "prepared_data"
OUTPUT_DIR = ROOT / "hfl_model_comparison" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = [
    DATA_DIR / "hospital_1.csv",
    DATA_DIR / "hospital_2.csv",
    DATA_DIR / "hospital_3.csv"
]

reports = []
feature_sets = []
disease_sets = []

print("\n========== AI HEALTHMATE HFL DATA AUDIT ==========\n")

for file in files:
    if not file.exists():
        raise FileNotFoundError(f"Dataset not found: {file}")

    df = pd.read_csv(file)

    target = next(
        (c for c in df.columns if c.lower() in
         ["disease", "diseases", "prognosis", "target", "label"]),
        None
    )

    if target is None:
        raise ValueError(f"Disease column not found in {file.name}")

    features = [c for c in df.columns if c != target]

    feature_sets.append(set(features))
    disease_sets.append(set(df[target].astype(str).unique()))

    report = {
        "file": file.name,
        "rows": len(df),
        "features": len(features),
        "disease_classes": int(df[target].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": target
    }

    reports.append(report)

    print(f"FILE: {file.name}")
    print(f"Records: {report['rows']}")
    print(f"Features: {report['features']}")
    print(f"Disease classes: {report['disease_classes']}")
    print(f"Missing values: {report['missing_values']}")
    print(f"Duplicate rows: {report['duplicate_rows']}")
    print("-" * 45)

print("\n========== COMPATIBILITY CHECK ==========")

same_features = all(s == feature_sets[0] for s in feature_sets)
common_diseases = set.intersection(*disease_sets)
all_diseases = set.union(*disease_sets)

print("Same feature sets:", same_features)
print("Common disease classes:", len(common_diseases))
print("Total disease classes:", len(all_diseases))

mapping_file = PREPARED_DIR / "label_mapping.json"

if mapping_file.exists():
    with open(mapping_file, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    print("Existing label mapping classes:", len(mapping))
else:
    print("WARNING: Existing label mapping not found.")

prepared_file = PREPARED_DIR / "hospital_1_X_train.csv"

if prepared_file.exists():
    prepared_features = set(
        pd.read_csv(prepared_file, nrows=0).columns
    )
    print("Prepared feature count:", len(prepared_features))
    print("Raw/prepared feature sets match:",
          prepared_features == feature_sets[0])

result = {
    "hospitals": reports,
    "same_features": same_features,
    "common_disease_count": len(common_diseases),
    "total_disease_count": len(all_diseases)
}

output = OUTPUT_DIR / "data_audit.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4)

print("\nAudit saved:", output)
print("\n========== AUDIT COMPLETED ==========")
