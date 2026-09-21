from pathlib import Path

import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = (
    PROJECT_ROOT / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Existing Centralized Random Forest
# ============================================================
#
# These are the already completed and verified results
# from the existing AI HealthMate centralized system.
#
# IMPORTANT:
# We do NOT retrain or modify the Random Forest here.

RANDOM_FOREST_RESULTS = {
    "model": "Centralized Random Forest",
    "accuracy": 0.8709,
    "macro_precision": None,
    "macro_recall": None,
    "macro_f1": 0.8694,
    "weighted_precision": None,
    "weighted_recall": None,
    "weighted_f1": 0.8710
}


# ============================================================
# Load Federated Learning Results
# ============================================================

def load_federated_results():

    results_path = (
        RESULTS_DIR
        / "federated_evaluation_results.csv"
    )

    if not results_path.exists():

        raise FileNotFoundError(
            f"Federated evaluation results not found:\n"
            f"{results_path}"
        )

    dataframe = pd.read_csv(
        results_path
    )

    # Find the final global model
    final_model = dataframe[
        dataframe["model"] == "Final Global Model"
    ]

    if final_model.empty:

        raise ValueError(
            "Final Global Model results were not found."
        )

    final_model = final_model.iloc[0]

    return {
        "model": "Federated Global Neural Network",
        "accuracy": final_model["accuracy"],
        "macro_precision": final_model["macro_precision"],
        "macro_recall": final_model["macro_recall"],
        "macro_f1": final_model["macro_f1"],
        "weighted_precision": final_model["weighted_precision"],
        "weighted_recall": final_model["weighted_recall"],
        "weighted_f1": final_model["weighted_f1"]
    }


# ============================================================
# Main comparison
# ============================================================

def main():

    print("=" * 75)
    print("AI HEALTHMATE")
    print("CENTRALIZED vs FEDERATED MODEL COMPARISON")
    print("=" * 75)

    # --------------------------------------------------------
    # Load federated results
    # --------------------------------------------------------

    federated_results = (
        load_federated_results()
    )

    # --------------------------------------------------------
    # Create comparison table
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        RANDOM_FOREST_RESULTS,
        federated_results
    ])

    # --------------------------------------------------------
    # Calculate differences
    # --------------------------------------------------------

    accuracy_difference = (
        federated_results["accuracy"]
        - RANDOM_FOREST_RESULTS["accuracy"]
    )

    macro_f1_difference = (
        federated_results["macro_f1"]
        - RANDOM_FOREST_RESULTS["macro_f1"]
    )

    weighted_f1_difference = (
        federated_results["weighted_f1"]
        - RANDOM_FOREST_RESULTS["weighted_f1"]
    )

    # --------------------------------------------------------
    # Print main comparison
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL PERFORMANCE")
    print("=" * 75)

    display_columns = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    display_table = comparison[
        display_columns
    ].copy()

    # Convert values to percentages for readability

    percentage_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    for column in percentage_columns:

        display_table[column] = (
            display_table[column] * 100
        ).round(2)

    print(
        "\n" +
        display_table.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Print differences
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FEDERATED vs RANDOM FOREST")
    print("=" * 75)

    print(
        f"\nAccuracy difference: "
        f"{accuracy_difference * 100:+.2f} percentage points"
    )

    print(
        f"Macro F1 difference: "
        f"{macro_f1_difference * 100:+.2f} percentage points"
    )

    print(
        f"Weighted F1 difference: "
        f"{weighted_f1_difference * 100:+.2f} percentage points"
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    comparison_path = (
        RESULTS_DIR
        / "centralized_vs_federated_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print(
        "\nComparison saved to:"
    )

    print(
        comparison_path
    )

    # --------------------------------------------------------
    # Save a human-readable report
    # --------------------------------------------------------

    report_path = (
        RESULTS_DIR
        / "centralized_vs_federated_comparison.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "AI HEALTHMATE\n"
        )

        file.write(
            "CENTRALIZED vs FEDERATED MODEL COMPARISON\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            "Centralized Random Forest:\n"
        )

        file.write(
            f"Accuracy: "
            f"{RANDOM_FOREST_RESULTS['accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"Macro F1: "
            f"{RANDOM_FOREST_RESULTS['macro_f1'] * 100:.2f}%\n"
        )

        file.write(
            f"Weighted F1: "
            f"{RANDOM_FOREST_RESULTS['weighted_f1'] * 100:.2f}%\n\n"
        )

        file.write(
            "Federated Global Neural Network:\n"
        )

        file.write(
            f"Accuracy: "
            f"{federated_results['accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"Macro Precision: "
            f"{federated_results['macro_precision'] * 100:.2f}%\n"
        )

        file.write(
            f"Macro Recall: "
            f"{federated_results['macro_recall'] * 100:.2f}%\n"
        )

        file.write(
            f"Macro F1: "
            f"{federated_results['macro_f1'] * 100:.2f}%\n"
        )

        file.write(
            f"Weighted F1: "
            f"{federated_results['weighted_f1'] * 100:.2f}%\n\n"
        )

        file.write(
            "Difference:\n"
        )

        file.write(
            f"Accuracy: "
            f"{accuracy_difference * 100:+.2f} percentage points\n"
        )

        file.write(
            f"Macro F1: "
            f"{macro_f1_difference * 100:+.2f} percentage points\n"
        )

        file.write(
            f"Weighted F1: "
            f"{weighted_f1_difference * 100:+.2f} percentage points\n"
        )

        file.write(
            "\nMethodological note:\n"
        )

        file.write(
            "The centralized Random Forest and federated "
            "neural network use different model architectures. "
            "The federated global model was evaluated on the "
            "combined hospital test datasets. Therefore, the "
            "comparison describes observed performance under "
            "the respective experimental setups and should not "
            "be interpreted as a controlled architecture-only comparison.\n"
        )

    print(
        "\nDetailed comparison report saved to:"
    )

    print(
        report_path
    )

    print(
        "\nComparison completed successfully."
    )


if __name__ == "__main__":
    main()