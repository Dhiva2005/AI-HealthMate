
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

MAPPING_PATH = (
    ROOT / "federated_learning" / "prepared_data"
    / "label_mapping.json"
)

RAW_DIR = ROOT / "data" / "raw"

FILES = {
    "description": ("description.csv", "Description"),
    "medications": ("medications.csv", "Medication"),
    "precautions": (
        "precautions.csv",
        ["Precaution_1", "Precaution_2",
         "Precaution_3", "Precaution_4"]
    ),
    "diet": ("diets.csv", "Diet"),
    "workout": ("workout.csv", "Workouts"),
}


def normalize(name):
    name = " ".join(str(name).strip().lower().split())

    if name == "copd":
        return "chronic obstructive pulmonary disease (copd)"

    return name


with open(MAPPING_PATH, "r", encoding="utf-8") as file:
    mapping = json.load(file)

federated_diseases = {
    normalize(name) for name in mapping
}

print("=" * 65)
print("FEDERATED RECOMMENDATION COVERAGE AUDIT")
print("=" * 65)

for category, (filename, columns) in FILES.items():
    df = pd.read_csv(RAW_DIR / filename)

    available = set(df["Disease"].dropna().map(normalize))

    matched = federated_diseases & available
    missing = sorted(federated_diseases - available)

    if isinstance(columns, str):
        valid_rows = df[
            df[columns].notna()
            & (df[columns].astype(str).str.strip() != "")
        ]
        available = set(valid_rows["Disease"].map(normalize))
    else:
        valid_rows = df[
            df[columns].notna().any(axis=1)
        ]
        available = set(valid_rows["Disease"].map(normalize))

    matched = federated_diseases & available
    missing = sorted(federated_diseases - matched)

    print(f"\n{category.upper()}")
    print(f"Available: {len(matched)}/100")
    print(f"Missing: {len(missing)}/100")
    print(f"Coverage: {len(matched) / 100 * 100:.2f}%")

    if missing:
        print("Missing diseases:")
        for disease in missing:
            print(" -", disease)

print("\nAudit completed.")
