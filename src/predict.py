from pathlib import Path

import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "X_train.csv"


# ============================================================
# SYMPTOM ALIASES
# ============================================================

SYMPTOM_ALIASES = {
    "head ache": "headache",
    "head pain": "headache",

    "pain in hand": "hand or finger pain",
    "pain in hands": "hand or finger pain",

    "pain in leg": "leg pain",
    "pain in legs": "leg pain",

    "pain in arm": "arm pain",
    "pain in arms": "arm pain",

    "pain in foot": "foot or toe pain",
    "pain in feet": "foot or toe pain",

    "pain in toe": "foot or toe pain",
    "pain in toes": "foot or toe pain",

    "pain in knee": "knee pain",
    "pain in knees": "knee pain",

    "pain in hip": "hip pain",
    "pain in hips": "hip pain",

    "pain in ankle": "ankle pain",
    "pain in ankles": "ankle pain",

    "pain in elbow": "elbow pain",
    "pain in elbows": "elbow pain",

    "shortness of breath": "shortness of breath",
    "breathing difficulty": "difficulty breathing",
    "difficulty breathing": "difficulty breathing",

    "stomach pain": "sharp abdominal pain",
    "abdominal pain": "sharp abdominal pain",

    "throwing up": "vomiting",
    "vomit": "vomiting",

    "loose motion": "diarrhea",
    "loose stools": "diarrhea",

    "high temperature": "fever",

    "tiredness": "fatigue",
    "tired": "fatigue",

    "skin itching": "itching of skin",
    "itching": "itching of skin",

    "blocked nose": "nasal congestion",
    "stuffy nose": "nasal congestion",

    "runny nose": "coryza",

    "sore throat": "sore throat",

    "chest pain": "sharp chest pain",

    "back ache": "back pain",
    "backache": "back pain",
}


# ============================================================
# LOAD SYMPTOM FEATURES
# ============================================================

def load_symptoms():
    """
    Load the symptom feature names from the processed dataset.

    This function loads only the feature names.
    It does not load or run any prediction model.
    """

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Symptom feature file not found: {FEATURES_PATH}"
        )

    X_train = pd.read_csv(FEATURES_PATH, nrows=1)
    symptoms = X_train.columns.tolist()

    if not symptoms:
        raise ValueError(
            "No symptom features were found in X_train.csv."
        )

    return symptoms


# ============================================================
# NORMALIZE USER SYMPTOM
# ============================================================

def normalize_symptom(user_symptom, symptoms=None):
    """
    Match a user-entered symptom to a supported symptom.

    Parameters:
        user_symptom: Symptom entered by the user.
        symptoms: Optional list of valid symptom feature names.

    Returns:
        The canonical symptom name if recognized; otherwise None.
    """

    if not isinstance(user_symptom, str):
        return None

    normalized_input = user_symptom.strip().lower()

    if not normalized_input:
        return None

    # Load the symptom names if they were not supplied.
    if symptoms is None:
        symptoms = load_symptoms()

    # Case-insensitive lookup preserving the original feature names.
    symptom_lookup = {
        symptom.strip().lower(): symptom
        for symptom in symptoms
    }

    # Direct match.
    if normalized_input in symptom_lookup:
        return symptom_lookup[normalized_input]

    # Alias match.
    target = SYMPTOM_ALIASES.get(normalized_input)

    if target:
        return symptom_lookup.get(target.strip().lower())

    return None


# ============================================================
# STANDALONE NORMALIZATION TEST
# ============================================================

if __name__ == "__main__":

    symptoms = load_symptoms()

    print("AI HealthMate Symptom Normalization Test")
    print(f"Available symptoms: {len(symptoms)}")

    while True:
        user_input = input(
            "\nEnter a symptom (or type 'exit'): "
        ).strip()

        if user_input.lower() == "exit":
            break

        result = normalize_symptom(user_input, symptoms)

        if result:
            print(f"Recognized symptom: {result}")
        else:
            print("Symptom not recognized.")

