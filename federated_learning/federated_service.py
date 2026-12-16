
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

FEDERATED_DIR = ROOT_DIR / "federated_learning"

PREPARED_DATA_DIR = FEDERATED_DIR / "prepared_data"

MODEL_PATH = (
    FEDERATED_DIR
    / "global_models"
    / "federated_global_model.keras"
)

FEATURE_PATH = (
    PREPARED_DATA_DIR
    / "hospital_1_X_train.csv"
)

LABEL_MAPPING_PATH = (
    PREPARED_DATA_DIR
    / "label_mapping.json"
)

SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Reuse existing symptom normalization and recommendations.
from predict import normalize_symptom
from recommend import get_recommendations


# ============================================================
# 2. CONFIGURATION
# ============================================================

EXPECTED_FEATURES = 230
EXPECTED_CLASSES = 100

MIN_SYMPTOMS_WARNING = 2
LOW_CONFIDENCE_THRESHOLD = 50.0


# ============================================================
# 3. EMERGENCY / RED-FLAG SYMPTOMS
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
# 4. FEDERATED HEALTHMATE SERVICE
# ============================================================

class FederatedHealthMateService:

    """
    AI HealthMate inference service using the trained
    100-class federated global neural network.

    This service uses the exact 230 symptom features and
    their order from the federated training dataset.

    Model scores are not clinically calibrated probabilities.
    Predictions must not be treated as medical diagnoses.
    """

    def __init__(self):

        self.model = None
        self.symptoms = []
        self.label_mapping = {}
        self.disease_classes = []

        self._load_features()
        self._load_label_mapping()
        self._load_model()
        self._validate_model_metadata()

    # ========================================================
    # 5. LOAD FEDERATED FEATURES
    # ========================================================

    def _load_features(self):

        if not FEATURE_PATH.exists():
            raise FileNotFoundError(
                f"Federated feature file not found: {FEATURE_PATH}"
            )

        # Read only the CSV header.
        feature_df = pd.read_csv(
            FEATURE_PATH,
            nrows=0
        )

        self.symptoms = feature_df.columns.tolist()

        if len(self.symptoms) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features, "
                f"found {len(self.symptoms)}."
            )

        if len(set(self.symptoms)) != len(self.symptoms):
            raise ValueError(
                "Duplicate symptom features were found."
            )

        print(
            f"Loaded {len(self.symptoms)} federated symptoms."
        )

    # ========================================================
    # 6. LOAD DISEASE LABEL MAPPING
    # ========================================================

    def _load_label_mapping(self):

        if not LABEL_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Label mapping not found: {LABEL_MAPPING_PATH}"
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

        # The saved mapping format is:
        # disease name -> numerical class index

        self.label_mapping = {}

        for disease, index in raw_mapping.items():

            disease_name = str(disease).strip()
            class_index = int(index)

            if not disease_name:
                raise ValueError(
                    "Empty disease name found in label mapping."
                )

            self.label_mapping[class_index] = disease_name

        expected_indices = set(range(EXPECTED_CLASSES))

        if set(self.label_mapping.keys()) != expected_indices:
            raise ValueError(
                "Expected exactly 100 disease labels "
                "with indices from 0 to 99."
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
    # 7. LOAD FEDERATED GLOBAL MODEL
    # ========================================================

    def _load_model(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Federated global model not found: {MODEL_PATH}"
            )

        self.model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        print("Federated global model loaded successfully.")
        print("Model path:", MODEL_PATH)

    # ========================================================
    # 8. VALIDATE MODEL METADATA
    # ========================================================

    def _validate_model_metadata(self):

        input_shape = self.model.input_shape
        output_shape = self.model.output_shape

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        if isinstance(output_shape, list):
            output_shape = output_shape[0]

        if input_shape[-1] != EXPECTED_FEATURES:
            raise ValueError(
                f"Model expects {input_shape[-1]} features, "
                f"but service provides {EXPECTED_FEATURES}."
            )

        if output_shape[-1] != EXPECTED_CLASSES:
            raise ValueError(
                f"Model produces {output_shape[-1]} classes, "
                f"but mapping contains {EXPECTED_CLASSES}."
            )

        print("Federated model metadata validation successful.")
        print("Input features:", input_shape[-1])
        print("Output classes:", output_shape[-1])

    # ========================================================
    # 9. CONFIDENCE LEVEL
    # ========================================================

    def get_confidence_level(self, model_score):

        if model_score >= 70:
            return "high"

        if model_score >= 50:
            return "moderate"

        return "low"

    # ========================================================
    # 10. EMERGENCY SYMPTOM CHECK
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
    # 11. BUILD FEDERATED INPUT VECTOR
    # ========================================================

    def _build_feature_vector(self, recognized_symptoms):

        selected_symptoms = set(recognized_symptoms)

        feature_values = [
            1 if symptom in selected_symptoms else 0
            for symptom in self.symptoms
        ]

        if len(feature_values) != EXPECTED_FEATURES:
            raise ValueError(
                "Incorrect federated input feature vector length."
            )

        feature_vector = np.asarray(
            [feature_values],
            dtype=np.float32
        )

        return feature_vector

    # ========================================================
    # 12. FEDERATED MODEL PREDICTION
    # ========================================================

    def predict_federated(self, feature_vector):

        predictions = np.asarray(
            self.model.predict(
                feature_vector,
                verbose=0
            ),
            dtype=float
        )

        if predictions.shape != (1, EXPECTED_CLASSES):
            raise ValueError(
                "Unexpected federated model output shape: "
                f"{predictions.shape}. Expected "
                f"(1, {EXPECTED_CLASSES})."
            )

        scores = predictions[0]

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "Federated model produced invalid scores."
            )

        if np.any(scores < 0):
            raise ValueError(
                "Federated model returned negative scores."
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
    # 13. MAIN SYMPTOM PROCESSING FUNCTION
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
                "Please enter valid federated model symptoms."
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
        # BUILD INPUT VECTOR
        # ----------------------------------------------------

        feature_vector = self._build_feature_vector(
            recognized_symptoms
        )

        # ----------------------------------------------------
        # FEDERATED PREDICTION
        # ----------------------------------------------------

        disease, model_score, top_predictions = (
            self.predict_federated(feature_vector)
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
        # SHARED RECOMMENDATION ENGINE
        # ----------------------------------------------------

        recommendations = get_recommendations(disease)

        # ----------------------------------------------------
        # FINAL API-COMPATIBLE RESPONSE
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
            "workout": recommendations["workout"],

            "recommendation_availability": (
                recommendations["recommendation_availability"]
            )
        }


# ============================================================
# 14. STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("AI HEALTHMATE - FEDERATED SERVICE TEST")
    print("=" * 65)

    try:

        service = FederatedHealthMateService()

        test_symptoms = [
            "anxiety and nervousness",
            "depression",
            "insomnia"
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

        print("\nRecommendation Availability:")

        for category, available in (
            result["recommendation_availability"].items()
        ):
            print(f"{category}: {available}")

        print("\nDescription:")
        print(result["description"])

        print("\n" + "=" * 65)
        print("FEDERATED SERVICE TEST COMPLETED")
        print("=" * 65)

    except Exception as error:

        print("\nFederated service test failed:")
        print(f"{type(error).__name__}: {error}")

        raise
