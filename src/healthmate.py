
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from service import HealthMateService


def display_list(items):
    if not items:
        print("Information not available.")
        return

    for item in items:
        print(f"- {item}")


def display_recommendations(result):
    print("\n" + "=" * 60)
    print("AI HEALTHMATE - RECOMMENDATIONS")
    print("=" * 60)

    print("\nPredicted condition:", result["predicted_disease"])

    sections = [
        ("DESCRIPTION", result.get("description", "")),
        ("MEDICATIONS", result.get("medications", [])),
        ("PRECAUTIONS", result.get("precautions", [])),
        ("DIET", result.get("diet", [])),
        ("WORKOUT", result.get("workout", [])),
    ]

    for heading, content in sections:
        print("\n" + "-" * 60)
        print(heading)
        print("-" * 60)

        if isinstance(content, list):
            display_list(content)
        else:
            print(content or "Information not available.")


def main():
    print("=" * 60)
    print("AI HEALTHMATE")
    print("DNN + MLP Hybrid Disease Prediction")
    print("=" * 60)

    try:
        service = HealthMateService()
    except Exception as error:
        print("\nUnable to load the prediction models.")
        print("Error:", error)
        return

    print(f"\nAvailable symptoms: {len(service.symptoms)}")
    print("\nEnter symptoms separated by commas.")
    print("Example: fever, headache, vomiting")

    user_input = input("\nEnter symptoms: ").strip()

    if not user_input:
        print("Please enter at least one symptom.")
        return

    symptoms = [
        symptom.strip()
        for symptom in user_input.split(",")
        if symptom.strip()
    ]

    try:
        result = service.process_symptoms(symptoms)
    except Exception as error:
        print("\nPrediction failed.")
        print("Error:", error)
        return

    print("\n" + "=" * 60)
    print("SYMPTOM ANALYSIS")
    print("=" * 60)

    print("\nRecognized symptoms:")
    display_list(result.get("recognized_symptoms", []))

    unrecognized = result.get("unrecognized_symptoms", [])

    if unrecognized:
        print("\nUnrecognized symptoms:")
        display_list(unrecognized)

    if len(result.get("recognized_symptoms", [])) < 2:
        print("\nWarning: Predictions with very few symptoms may be unreliable.")

    if result.get("emergency_warning"):
        print("\n" + "!" * 60)
        print("URGENT SAFETY ALERT")
        print("!" * 60)

        print(
            result.get(
                "emergency_warning_message",
                "Seek urgent medical attention if symptoms are severe or worsening."
            )
        )

        emergency_symptoms = result.get("emergency_symptoms", [])

        if emergency_symptoms:
            print("\nDetected warning symptoms:")
            display_list(emergency_symptoms)

    print("\n" + "=" * 60)
    print("HYBRID MODEL PREDICTION")
    print("=" * 60)

    print("\nPredicted condition:", result["predicted_disease"])
    print(f"Model score: {result['model_score']:.2f}%")
    print("Confidence label:", result.get("confidence_level", "Not available"))

    if result.get("confidence_warning"):
        print(
            "\nWarning:",
            result.get(
                "confidence_warning_message",
                "The model score is not a clinical probability."
            )
        )

    print("\nTop predictions:")

    for rank, prediction in enumerate(
        result.get("top_predictions", []), start=1
    ):
        print(
            f"{rank}. {prediction['disease']} - "
            f"Model score: {prediction['model_score']:.2f}%"
        )

    display_recommendations({
        "predicted_disease": result["predicted_disease"],
        "description": result.get("description", ""),
        "medications": result.get("medications", []),
        "precautions": result.get("precautions", []),
        "diet": result.get("diet", []),
        "workout": result.get("workout", []),
    })

    print("\n" + "=" * 60)
    print("IMPORTANT DISCLAIMER")
    print("=" * 60)
    print("AI HealthMate provides educational information only.")
    print("Predictions are not medical diagnoses.")
    print("Model scores are not calibrated clinical probabilities.")
    print("Medication information is not a prescription.")
    print("Consult a qualified healthcare professional.")
    print("=" * 60)


if __name__ == "__main__":
    main()
