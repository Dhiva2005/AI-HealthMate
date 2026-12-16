import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"

MAPPING_FILE = (
    ROOT
    / "dataset_replacement_experiment"
    / "data"
    / "xgboost_benchmark"
    / "label_mapping.json"
)


# --------------------------------------------------
# 1. Disease name normalization
# --------------------------------------------------

def normalize_disease_name(disease):
    disease = str(disease).strip().lower()

    aliases = {
        "copd": "chronic obstructive pulmonary disease (copd)"
    }

    return aliases.get(disease, disease)


# --------------------------------------------------
# 2. Load model disease classes
# --------------------------------------------------

with open(MAPPING_FILE, "r", encoding="utf-8") as f:
    label_mapping = json.load(f)

diseases = {
    normalize_disease_name(value)
    for value in label_mapping.values()
}


# --------------------------------------------------
# 3. Recommendation file configuration
# --------------------------------------------------

files = {
    "description": ("description.csv", ["Description"]),
    "medications": ("medications.csv", ["Medication"]),
    "precautions": (
        "precautions.csv",
        [
            "Precaution_1",
            "Precaution_2",
            "Precaution_3",
            "Precaution_4"
        ]
    ),
    "diet": ("diets.csv", ["Diet"]),
    "workout": ("workout.csv", ["Workouts"])
}


# --------------------------------------------------
# 4. Calculate category-wise coverage
# --------------------------------------------------

coverage = {}
missing = {}

for category, (filename, content_columns) in files.items():

    df = pd.read_csv(RAW_DIR / filename)

    df["disease_key"] = (
        df["Disease"].apply(normalize_disease_name)
    )

    available = set()

    for _, row in df.iterrows():

        disease = row["disease_key"]

        has_content = any(
            pd.notna(row[column])
            and str(row[column]).strip() != ""
            for column in content_columns
        )

        if has_content:
            available.add(disease)

    matched = diseases.intersection(available)
    missing_diseases = diseases - available

    coverage[category] = {
        "available": len(matched),
        "missing": len(missing_diseases),
        "percentage": round(
            len(matched) / len(diseases) * 100, 2
        )
    }

    missing[category] = sorted(missing_diseases)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\n========== RECOMMENDATION COVERAGE ==========")

for category, result in coverage.items():

    print(f"\n{category.upper()}")
    print("Available:", result["available"])
    print("Missing:", result["missing"])
    print("Coverage:", str(result["percentage"]) + "%")


# --------------------------------------------------
# 6. Calculate complete recommendation coverage
# --------------------------------------------------

print("\n========== SUMMARY ==========")

print("Total model diseases:", len(diseases))

complete = set.intersection(
    *[
        diseases - set(missing[category])
        for category in files
    ]
)

print("Diseases with all five categories:", len(complete))

print(
    "Complete coverage:",
    round(len(complete) / len(diseases) * 100, 2),
    "%"
)


# --------------------------------------------------
# 7. Save detailed JSON report
# --------------------------------------------------

report = {
    "total_model_diseases": len(diseases),
    "coverage": coverage,
    "complete_recommendation_count": len(complete),
    "complete_recommendation_diseases": sorted(complete),
    "missing_diseases": missing
}

output = ROOT / "recommendation_coverage_report.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\nDetailed report saved to:", output)