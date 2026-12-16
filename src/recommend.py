
from pathlib import Path
import ast
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

print("Loading recommendation datasets...")


def normalize_disease_name(disease):
    disease = " ".join(str(disease).strip().lower().split())

    aliases = {
        "copd": "chronic obstructive pulmonary disease (copd)"
    }

    return aliases.get(disease, disease)


def parse_list(value):
    if pd.isna(value):
        return []

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except (ValueError, SyntaxError):
            pass

        return [value]

    return [str(value).strip()] if str(value).strip() else []


def load_lookup(filename, content_columns):
    df = pd.read_csv(RAW_DIR / filename)

    required = {"Disease", *content_columns}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {sorted(missing)}"
        )

    lookup = {}

    for _, row in df.iterrows():
        disease = normalize_disease_name(row["Disease"])

        if not disease or disease == "nan":
            continue

        if disease not in lookup:
            lookup[disease] = row

    return lookup


# Load each dataset once and create lookup dictionaries.
description_lookup = load_lookup(
    "description.csv", ["Description"]
)

medication_lookup = load_lookup(
    "medications.csv", ["Medication"]
)

precaution_lookup = load_lookup(
    "precautions.csv",
    ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]
)

diet_lookup = load_lookup("diets.csv", ["Diet"])
workout_lookup = load_lookup("workout.csv", ["Workouts"])

print("Recommendation datasets loaded successfully!")


def get_recommendations(disease):

    disease_key = normalize_disease_name(disease)

    # Description
    description_row = description_lookup.get(disease_key)
    description = ""

    if description_row is not None:
        value = description_row["Description"]

        if pd.notna(value) and str(value).strip():
            description = str(value).strip()

    if not description:
        description = "Description not available."

    # Medications
    medication_row = medication_lookup.get(disease_key)

    medications = (
        parse_list(medication_row["Medication"])
        if medication_row is not None else []
    )

    # Precautions
    precaution_row = precaution_lookup.get(disease_key)
    precautions = []

    if precaution_row is not None:
        for column in [
            "Precaution_1",
            "Precaution_2",
            "Precaution_3",
            "Precaution_4"
        ]:
            value = precaution_row[column]

            if pd.notna(value) and str(value).strip():
                precautions.append(str(value).strip())

    # Diet
    diet_row = diet_lookup.get(disease_key)

    diet = (
        parse_list(diet_row["Diet"])
        if diet_row is not None else []
    )

    # Workout
    workout_row = workout_lookup.get(disease_key)

    workout = (
        parse_list(workout_row["Workouts"])
        if workout_row is not None else []
    )

    availability = {
        "description": description != "Description not available.",
        "medications": bool(medications),
        "precautions": bool(precautions),
        "diet": bool(diet),
        "workout": bool(workout)
    }

    return {
        "disease": str(disease),
        "description": description,
        "medications": medications,
        "precautions": precautions,
        "diet": diet,
        "workout": workout,
        "recommendation_availability": availability
    }


def display_list(items):
    if not items:
        print("Information not available.")
        return

    for item in items:
        print(f"• {item}")


if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("AI HEALTHMATE RECOMMENDATION TEST")
    print("=" * 60)

    disease = input("\nEnter disease name: ").strip()

    result = get_recommendations(disease)

    for category in [
        "description",
        "medications",
        "precautions",
        "diet",
        "workout"
    ]:
        print(f"\n{category.upper()}")

        value = result[category]

        if isinstance(value, list):
            display_list(value)
        else:
            print(value)

    print("\nRECOMMENDATION AVAILABILITY")
    for category, available in result[
        "recommendation_availability"
    ].items():
        print(f"{category}: {'Available' if available else 'Unavailable'}")

    print("\nEducational information only. "
          "Not a medical diagnosis or prescription.")
