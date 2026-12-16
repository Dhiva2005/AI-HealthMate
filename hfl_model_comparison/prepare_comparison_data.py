from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "federated_learning" / "data"
PREPARED = ROOT / "federated_learning" / "prepared_data"
OUTPUT = ROOT / "hfl_model_comparison" / "data"

OUTPUT.mkdir(parents=True, exist_ok=True)

hospital_files = [
    SOURCE / "hospital_1.csv",
    SOURCE / "hospital_2.csv",
    SOURCE / "hospital_3.csv"
]

frames = []
target_column = None
reference_features = None

for file in hospital_files:
    df = pd.read_csv(file)

    target = next(
        (c for c in df.columns
         if c.lower() in ["disease", "diseases", "prognosis", "target", "label"]),
        None
    )

    if target is None:
        raise ValueError(f"Target column missing in {file.name}")

    features = [c for c in df.columns if c != target]

    if reference_features is None:
        reference_features = features
        target_column = target
    elif features != reference_features:
        raise ValueError(f"Feature order mismatch in {file.name}")

    df = df[reference_features + [target]].copy()
    df["hospital_id"] = file.stem

    frames.append(df)

    print(f"Loaded {file.name}: {len(df)} records")

combined = pd.concat(frames, ignore_index=True)

# Preserve the existing disease label mapping.
mapping_file = PREPARED / "label_mapping.json"

if not mapping_file.exists():
    raise FileNotFoundError(f"Existing mapping not found: {mapping_file}")

with open(mapping_file, "r", encoding="utf-8") as f:
    mapping = json.load(f)

diseases = set(combined[target_column].astype(str).unique())
mapping_values = set(mapping.keys()) if all(
    isinstance(v, (int, float)) for v in mapping.values()
) else set(mapping.values())

if diseases != mapping_values:
    raise ValueError(
        "Disease labels do not match the existing mapping. "
        "No new mapping has been created."
    )

combined["disease_label"] = combined[target_column].astype(str).map(
    mapping if all(isinstance(v, (int, float)) for v in mapping.values())
    else {v: int(k) for k, v in mapping.items()}
)

combined.to_csv(OUTPUT / "combined_hfl_dataset.csv", index=False)

metadata = {
    "total_records": len(combined),
    "feature_count": len(reference_features),
    "disease_classes": len(diseases),
    "hospitals": {
        str(h): int((combined["hospital_id"] == h).sum())
        for h in combined["hospital_id"].unique()
    },
    "target_column": target_column,
    "feature_columns": reference_features,
    "hospital_column": "hospital_id",
    "encoded_target_column": "disease_label"
}

with open(OUTPUT / "experiment_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("\n========== DATASET CREATED ==========")
print("Total records:", len(combined))
print("Features:", len(reference_features))
print("Disease classes:", len(diseases))
print("Output:", OUTPUT)
print("Original datasets and models were not modified.")
