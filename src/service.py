
from pathlib import Path
import json
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

EXPERIMENT_DIR = ROOT_DIR / "dataset_replacement_experiment"

MODEL_PATH = (
    EXPERIMENT_DIR
    / "models"
    / "lightgbm"
    / "lightgbm_412_classes.txt"
)

FEATURE_MAPPING_PATH = (
    EXPERIMENT_DIR
    / "models"
    / "lightgbm"
    / "lightgbm_feature_mapping.json"
)

FEATURE_LIST_PATH = (
    EXPERIMENT_DIR
    / "data"
    / "xgboost_benchmark"
    / "feature_list.json"
)

LABEL_MAPPING_PATH = (
    EXPERIMENT_DIR
    / "data"
    / "xgboost_benchmark"
    / "label_mapping.json"
)

SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import normalize_symptom
from recommend import get_recommendations


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_FEATURES = 377
EXPECTED_CLASSES = 412

MIN_SYMPTOMS_WARNING = 2
LOW_CONFIDENCE_THRESHOLD = 50.0

# ============================================================
# EMERGENCY / RED-FLAG SYMPTOMS
# ============================================================

EMERGENCY_SYMPTOMS = {
    "chest pain",
    "sharp chest pain",
    "difficulty breathing",
    "shortness of breath",
    "severe breathing difficulty",
    "loss of consciousness",
    "fainting",
    "severe bleeding",
    "vomiting blood",
    "blood in stool",
    "severe abdominal pain",
    "sudden severe headache",
    "weakness of one side of body",
    "slurred speech",
    "seizures",
}


# ============================================================
# LIGHTGBM PREDICTION SERVICE
# ============================================================

class HealthMateService:

    """
    AI HealthMate prediction service using the trained
    412-class LightGBM model.

    Model scores are not clinically calibrated probabilities.
    They must not be interpreted as medical diagnoses.
    """

    def __init__(self):

        self.model = None
        self.symptoms = []
        self.model_feature_names = []
        self.label_mapping = {}
        self.disease_classes = []

        self._load_model()
        self._load_features()
        self._load_label_mapping()
        self._validate_model_metadata()

    # ========================================================
    # LOAD LIGHTGBM MODEL
    # ========================================================

    def _load_model(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"LightGBM model not found: {MODEL_PATH}"
            )

        self.model = lgb.Booster(
            model_file=str(MODEL_PATH)
        )

        print("LightGBM model loaded successfully.")
        print("Model path:", MODEL_PATH)

    # ========================================================
    # LOAD FEATURE MAPPING
    # ========================================================

    def _load_features(self):

        required_files = [
            FEATURE_MAPPING_PATH,
            FEATURE_LIST_PATH
        ]

        missing_files = [
            str(path)
            for path in required_files
            if not path.exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Required feature files are missing:\n"
                + "\n".join(missing_files)
            )

        with open(
            FEATURE_MAPPING_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            feature_mapping = json.load(file)

        with open(
            FEATURE_LIST_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            feature_list = json.load(file)

        if not isinstance(feature_mapping, dict):
            raise ValueError(
                "Feature mapping must be a JSON object."
            )

        if not isinstance(feature_list, list):
            raise ValueError(
                "Feature list must be a JSON array."
            )

        # Sort by the numeric suffix:
        # symptom_0, symptom_1, ..., symptom_376

        def feature_index(name):

            match = re.fullmatch(
                r"symptom_(\d+)",
                name
            )

            if not match:
                raise ValueError(
                    f"Invalid internal feature name: {name}"
                )

            return int(match.group(1))

        ordered_keys = sorted(
            feature_mapping.keys(),
            key=feature_index
        )

        expected_keys = [
            f"symptom_{index}"
            for index in range(EXPECTED_FEATURES)
        ]

        if ordered_keys != expected_keys:
            raise ValueError(
                "Feature mapping does not contain the expected "
                "continuous sequence symptom_0 to symptom_376."
            )

        self.model_feature_names = ordered_keys

        self.symptoms = [
            str(feature_mapping[key]).strip()
            for key in ordered_keys
        ]

        if len(self.symptoms) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} symptoms, "
                f"found {len(self.symptoms)}."
            )

        if len(set(self.symptoms)) != len(self.symptoms):
            raise ValueError(
                "Duplicate symptom names found in feature mapping."
            )

        # Confirm that the feature list uses the same order.

        if feature_list != self.symptoms:
            raise ValueError(
                "feature_list.json and "
                "lightgbm_feature_mapping.json do not match "
                "in feature names or order."
            )

        print(
            f"Loaded {len(self.symptoms)} symptom features."
        )

    # ========================================================
    # LOAD DISEASE LABEL MAPPING
    # ========================================================

    def _load_label_mapping(self):

        if not LABEL_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Disease mapping not found: {LABEL_MAPPING_PATH}"
            )

        with open(
            LABEL_MAPPING_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            raw_mapping = json.load(file)

        if not isinstance(raw_mapping, dict):
            raise ValueError(
                "Disease label mapping must be a JSON object."
            )

        self.label_mapping = {}

        for encoded_label, disease in raw_mapping.items():

            index = int(encoded_label)
            disease_name = str(disease).strip()

            if not disease_name:
                raise ValueError(
                    f"Empty disease name for class {index}."
                )

            self.label_mapping[index] = disease_name

        expected_labels = set(range(EXPECTED_CLASSES))

        if set(self.label_mapping.keys()) != expected_labels:
            raise ValueError(
                "Disease mapping must contain exactly "
                f"{EXPECTED_CLASSES} labels from 0 to 411."
            )

        self.disease_classes = [
            self.label_mapping[index]
            for index in range(EXPECTED_CLASSES)
        ]

        if len(set(self.disease_classes)) != EXPECTED_CLASSES:
            raise ValueError(
                "Duplicate disease names found in label mapping."
            )

        print(
            f"Loaded {len(self.disease_classes)} disease classes."
        )

    # ========================================================
    # VALIDATE MODEL METADATA
    # ========================================================

    def _validate_model_metadata(self):

        model_features = self.model.num_feature()

        if model_features != EXPECTED_FEATURES:
            raise ValueError(
                f"LightGBM expects {model_features} features, "
                f"but the service has {EXPECTED_FEATURES}."
            )

        model_classes = self.model.num_model_per_iteration()

        if model_classes != EXPECTED_CLASSES:
            raise ValueError(
                f"LightGBM has {model_classes} output classes, "
                f"but the mapping contains {EXPECTED_CLASSES}."
            )

        # Check the actual feature names stored in the model.

        stored_feature_names = self.model.feature_name()

        if stored_feature_names != self.model_feature_names:
            raise ValueError(
                "Feature names in the LightGBM model do not "
                "match the saved feature mapping. "
                "Check the training feature order."
            )

        print("Model metadata validation successful.")
        print("Model features:", model_features)
        print("Model classes:", model_classes)

    # ========================================================
    # CONFIDENCE LEVEL
    # ========================================================

    def get_confidence_level(self, model_score):

        if model_score >= 70:
            return "high"

        if model_score >= 50:
            return "moderate"

        return "low"

    # ========================================================
    # EMERGENCY / RED-FLAG CHECK
    # ========================================================

    def check_emergency_symptoms(self, symptoms):

        emergency_matches = []

        for symptom in symptoms:

            if symptom is None:
                continue

            normalized = str(symptom).strip().lower()

            if (
                normalized in EMERGENCY_SYMPTOMS
                and normalized not in emergency_matches
            ):
                emergency_matches.append(normalized)

        return (
            len(emergency_matches) > 0,
            emergency_matches
        )

    # ========================================================
    # BUILD MODEL INPUT
    # ========================================================

    def _build_feature_vector(self, recognized_symptoms):

        """
        Build a DataFrame in the exact internal feature order
        used during LightGBM training.
        """

        selected_symptoms = set(recognized_symptoms)

        feature_values = [
            1 if symptom in selected_symptoms else 0
            for symptom in self.symptoms
        ]

        if len(feature_values) != EXPECTED_FEATURES:
            raise ValueError(
                "Incorrect input feature vector length."
            )

        feature_vector = pd.DataFrame(
            [feature_values],
            columns=self.model_feature_names
        )

        return feature_vector

    # ========================================================
    # LIGHTGBM PREDICTION
    # ========================================================

    def predict_lightgbm(self, feature_vector):

        """
        Generate disease scores using the trained
        multiclass LightGBM Booster.
        """

        predictions = np.asarray(
            self.model.predict(feature_vector),
            dtype=float
        )

        if predictions.ndim == 1:
            predictions = predictions.reshape(1, -1)

        if predictions.shape != (1, EXPECTED_CLASSES):
            raise ValueError(
                "Unexpected LightGBM output shape: "
                f"{predictions.shape}. Expected "
                f"(1, {EXPECTED_CLASSES})."
            )

        scores = predictions[0]

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "LightGBM produced invalid prediction scores."
            )

        if np.any(scores < 0):
            raise ValueError(
                "LightGBM returned negative scores. "
                "Verify that the saved model uses a "
                "multiclass probability objective."
            )

        top_indices = np.argsort(scores)[::-1][:3]

        top_predictions = [
            (
                self.disease_classes[index],
                float(scores[index] * 100)
            )
            for index in top_indices
        ]

        predicted_disease = top_predictions[0][0]
        model_score = top_predictions[0][1]

        return (
            predicted_disease,
            model_score,
            top_predictions
        )

    # ========================================================
    # MAIN PROCESSING FUNCTION
    # ========================================================

    def process_symptoms(self, user_symptoms):

        # ----------------------------------------------------
        # VALIDATE INPUT
        # ----------------------------------------------------

        if not user_symptoms:

            raise ValueError(
                "No symptoms were provided. "
                "Please enter at least one symptom."
            )

        cleaned_user_symptoms = []

        for symptom in user_symptoms:

            if symptom is None:
                continue

            symptom = str(symptom).strip()

            if symptom:
                cleaned_user_symptoms.append(symptom)

        if not cleaned_user_symptoms:

            raise ValueError(
                "No valid symptoms were provided."
            )

        # ----------------------------------------------------
        # EMERGENCY CHECK
        # ----------------------------------------------------

        emergency_warning, emergency_symptoms = (
            self.check_emergency_symptoms(
                cleaned_user_symptoms
            )
        )

        if emergency_warning:

            emergency_warning_message = (
                "Some reported symptoms may require urgent "
                "medical attention. Please seek immediate "
                "professional medical care rather than relying "
                "on this prediction."
            )

        else:
            emergency_warning_message = None

        # ----------------------------------------------------
        # NORMALIZE SYMPTOMS
        # ----------------------------------------------------

        recognized_symptoms = []
        unrecognized_symptoms = []

        for symptom in cleaned_user_symptoms:

            normalized = normalize_symptom(
                symptom,
                self.symptoms
            )

            if normalized:

                if normalized not in recognized_symptoms:
                    recognized_symptoms.append(normalized)

            else:

                if symptom not in unrecognized_symptoms:
                    unrecognized_symptoms.append(symptom)

        if not recognized_symptoms:

            raise ValueError(
                "No recognized symptoms were provided. "
                "Please enter valid symptoms."
            )

        # ----------------------------------------------------
        # MINIMUM SYMPTOM WARNING
        # ----------------------------------------------------

        symptom_warning = (
            len(recognized_symptoms) < MIN_SYMPTOMS_WARNING
        )

        if symptom_warning:

            symptom_warning_message = (
                "Prediction may be unreliable because fewer "
                "than 2 recognized symptoms were provided."
            )

        else:
            symptom_warning_message = None

        # ----------------------------------------------------
        # BUILD INPUT AND PREDICT
        # ----------------------------------------------------

        feature_vector = self._build_feature_vector(
            recognized_symptoms
        )

        disease, model_score, top_predictions = (
            self.predict_lightgbm(feature_vector)
        )

        # ----------------------------------------------------
        # CONFIDENCE INFORMATION
        # ----------------------------------------------------

        confidence_level = self.get_confidence_level(
            model_score
        )

        confidence_warning = (
            model_score < LOW_CONFIDENCE_THRESHOLD
        )

        if confidence_warning:

            confidence_warning_message = (
                "The model score is low. This prediction may "
                "be unreliable and should not be treated as "
                "a medical diagnosis."
            )

        else:
            confidence_warning_message = None

        # ----------------------------------------------------
        # FORMAT TOP PREDICTIONS
        # ----------------------------------------------------

        top_prediction_data = [
            {
                "disease": prediction_disease,
                "model_score": round(prediction_score, 2)
            }
            for prediction_disease, prediction_score
            in top_predictions
        ]

        # ----------------------------------------------------
        # RECOMMENDATIONS
        # ----------------------------------------------------

        recommendations = get_recommendations(disease)

        # ----------------------------------------------------
        # API-COMPATIBLE RESPONSE
        # ----------------------------------------------------

        return {

            "predicted_disease": disease,

            "model_score": round(model_score, 2),

            "confidence_level": confidence_level,
            "confidence_warning": confidence_warning,
            "confidence_warning_message": (
                confidence_warning_message
            ),

            "top_predictions": top_prediction_data,

            "recognized_symptoms": recognized_symptoms,
            "unrecognized_symptoms": unrecognized_symptoms,

            "symptom_warning": symptom_warning,
            "symptom_warning_message": (
                symptom_warning_message
            ),

            "emergency_warning": emergency_warning,
            "emergency_warning_message": (
                emergency_warning_message
            ),
            "emergency_symptoms": emergency_symptoms,

            "description": recommendations["description"],
            "medications": recommendations["medications"],
            "precautions": recommendations["precautions"],
            "diet": recommendations["diet"],
            "workout": recommendations["workout"]
        }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("AI HEALTHMATE - LIGHTGBM SERVICE TEST")
    print("=" * 65)

    try:

        service = HealthMateService()

        test_symptoms = [
            "fever",
            "headache",
            "vomiting"
        ]

        print("\nTest symptoms:")
        print(test_symptoms)

        result = service.process_symptoms(test_symptoms)

        print("\nPredicted Disease:")
        print(result["predicted_disease"])

        print("\nModel Score:")
        print(f'{result["model_score"]}%')

        print("\nConfidence Level:")
        print(result["confidence_level"])

        print("\nTop 3 Predictions:")

        for prediction in result["top_predictions"]:

            print(
                f'{prediction["disease"]}: '
                f'{prediction["model_score"]}%'
            )

        print("\nRecognized Symptoms:")
        print(result["recognized_symptoms"])

        print("\nUnrecognized Symptoms:")
        print(result["unrecognized_symptoms"])

        print("\nEmergency Warning:")
        print(result["emergency_warning"])

        print("\nDescription:")
        print(result["description"])

        print("\n" + "=" * 65)
        print("LIGHTGBM SERVICE TEST COMPLETED")
        print("=" * 65)

    except Exception as error:

        print("\nLightGBM service test failed:")
        print(f"{type(error).__name__}: {error}")

        raise
