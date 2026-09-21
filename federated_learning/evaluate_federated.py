from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PREPARED_DATA_DIR = (
    PROJECT_ROOT / "prepared_data"
)

GLOBAL_MODEL_DIR = (
    PROJECT_ROOT / "global_models"
)

ROUND_MODEL_DIR = (
    GLOBAL_MODEL_DIR / "round_models"
)

RESULTS_DIR = (
    PROJECT_ROOT / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


HOSPITALS = [1, 2, 3]

NUM_ROUNDS = 5


# ============================================================
# Load test data
# ============================================================

def load_hospital_test_data(hospital_id):
    """
    Load the test dataset for one hospital.
    """

    X_test_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_X_test.csv"
    )

    y_test_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_y_test.csv"
    )

    if not X_test_path.exists():
        raise FileNotFoundError(
            f"Test features not found:\n{X_test_path}"
        )

    if not y_test_path.exists():
        raise FileNotFoundError(
            f"Test labels not found:\n{y_test_path}"
        )

    X_test = pd.read_csv(
        X_test_path
    )

    y_test = pd.read_csv(
        y_test_path
    ).iloc[:, 0]

    X_test = X_test.astype(
        "float32"
    )

    y_test = y_test.astype(
        "int32"
    )

    return X_test, y_test


# ============================================================
# Combine all hospital test datasets
# ============================================================

def load_all_test_data():
    """
    Combine the test datasets from all three hospitals.

    The hospital test datasets are independent and were not
    used during local model training.
    """

    X_test_list = []
    y_test_list = []

    print("\n" + "=" * 70)
    print("LOADING HOSPITAL TEST DATA")
    print("=" * 70)

    for hospital_id in HOSPITALS:

        X_test, y_test = (
            load_hospital_test_data(
                hospital_id
            )
        )

        X_test_list.append(
            X_test
        )

        y_test_list.append(
            y_test
        )

        print(
            f"\nHospital {hospital_id}: "
            f"{len(X_test)} test samples"
        )

    # Combine all hospitals
    X_test = pd.concat(
        X_test_list,
        ignore_index=True
    )

    y_test = pd.concat(
        y_test_list,
        ignore_index=True
    )

    print(
        f"\nTotal test samples: "
        f"{len(X_test)}"
    )

    print(
        f"Total features: "
        f"{X_test.shape[1]}"
    )

    return X_test, y_test


# ============================================================
# Evaluate one model
# ============================================================

def evaluate_model(
    model_path,
    X_test,
    y_test,
    model_name
):
    """
    Evaluate a global federated model.
    """

    print("\n" + "=" * 70)
    print(
        f"EVALUATING {model_name}"
    )
    print("=" * 70)

    print(
        f"\nLoading model:"
    )

    print(
        model_path
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    probabilities = model.predict(
        X_test,
        batch_size=256,
        verbose=0
    )

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision_macro = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    precision_weighted = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall_weighted = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print(
        f"{model_name} RESULTS"
    )
    print("-" * 70)

    print(
        f"Accuracy           : "
        f"{accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print(
        f"Macro Precision    : "
        f"{precision_macro:.4f}"
    )

    print(
        f"Macro Recall       : "
        f"{recall_macro:.4f}"
    )

    print(
        f"Macro F1-score     : "
        f"{f1_macro:.4f}"
    )

    print(
        f"Weighted Precision : "
        f"{precision_weighted:.4f}"
    )

    print(
        f"Weighted Recall    : "
        f"{recall_weighted:.4f}"
    )

    print(
        f"Weighted F1-score  : "
        f"{f1_weighted:.4f}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    report_path = (
        RESULTS_DIR
        / f"{model_name.lower().replace(' ', '_')}_classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print(
        f"\nClassification report saved to:"
    )

    print(
        report_path
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    confusion_matrix_path = (
        RESULTS_DIR
        / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )

    pd.DataFrame(cm).to_csv(
        confusion_matrix_path,
        index=False
    )

    print(
        f"Confusion matrix saved to:"
    )

    print(
        confusion_matrix_path
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_precision": precision_macro,
        "macro_recall": recall_macro,
        "macro_f1": f1_macro,
        "weighted_precision": precision_weighted,
        "weighted_recall": recall_weighted,
        "weighted_f1": f1_weighted
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AI HEALTHMATE")
    print("FEDERATED LEARNING MODEL EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    X_test, y_test = (
        load_all_test_data()
    )

    results = []

    # --------------------------------------------------------
    # Evaluate every federated round
    # --------------------------------------------------------

    for round_number in range(
        1,
        NUM_ROUNDS + 1
    ):

        model_path = (
            ROUND_MODEL_DIR
            / f"global_model_round_{round_number}.keras"
        )

        if not model_path.exists():

            raise FileNotFoundError(
                f"Round model not found:\n"
                f"{model_path}"
            )

        result = evaluate_model(
            model_path,
            X_test,
            y_test,
            f"Round {round_number}"
        )

        result["round"] = round_number

        results.append(
            result
        )

    # --------------------------------------------------------
    # Evaluate final global model
    # --------------------------------------------------------

    final_model_path = (
        GLOBAL_MODEL_DIR
        / "federated_global_model.keras"
    )

    if not final_model_path.exists():

        raise FileNotFoundError(
            f"Final global model not found:\n"
            f"{final_model_path}"
        )

    final_result = evaluate_model(
        final_model_path,
        X_test,
        y_test,
        "Final Global Model"
    )

    final_result["round"] = NUM_ROUNDS

    results.append(
        final_result
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    results_dataframe = pd.DataFrame(
        results
    )

    summary_path = (
        RESULTS_DIR
        / "federated_evaluation_results.csv"
    )

    results_dataframe.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Print final summary
    # --------------------------------------------------------

    print("\n\n" + "=" * 70)
    print("FEDERATED EVALUATION SUMMARY")
    print("=" * 70)

    summary_columns = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    print(
        results_dataframe[
            summary_columns
        ].to_string(
            index=False
        )
    )

    print(
        "\nEvaluation results saved to:"
    )

    print(
        summary_path
    )

    print(
        "\nFederated model evaluation completed successfully."
    )


if __name__ == "__main__":
    main()