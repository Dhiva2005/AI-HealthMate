from pathlib import Path

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_ROOT / "results"

PREPARED_DATA_DIR = PROJECT_ROOT / "prepared_data"

PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "final_global_model_confusion_matrix.csv"
)

LABEL_MAPPING_PATH = (
    PREPARED_DATA_DIR
    / "label_mapping.json"
)


# ============================================================
# Load label mapping
# ============================================================

def load_label_mapping():

    if not LABEL_MAPPING_PATH.exists():

        raise FileNotFoundError(
            f"Label mapping not found:\n"
            f"{LABEL_MAPPING_PATH}"
        )

    with open(
        LABEL_MAPPING_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        mapping = json.load(file)

    # The mapping was created as:
    #
    # disease name -> integer label
    #
    # We reverse it so that:
    #
    # integer label -> disease name

    if all(
        str(key).isdigit()
        for key in mapping.keys()
    ):

        label_to_disease = {
            int(key): value
            for key, value in mapping.items()
        }

    else:

        label_to_disease = {
            int(value): key
            for key, value in mapping.items()
        }

    return label_to_disease


# ============================================================
# Load confusion matrix
# ============================================================

def load_confusion_matrix():

    if not CONFUSION_MATRIX_PATH.exists():

        raise FileNotFoundError(
            f"Confusion matrix not found:\n"
            f"{CONFUSION_MATRIX_PATH}"
        )

    confusion_matrix = pd.read_csv(
        CONFUSION_MATRIX_PATH
    )

    return confusion_matrix.to_numpy()


# ============================================================
# Analyze per-class performance
# ============================================================

def analyze_classes(
    confusion_matrix,
    label_to_disease
):

    number_of_classes = (
        confusion_matrix.shape[0]
    )

    results = []

    for class_index in range(
        number_of_classes
    ):

        # ----------------------------------------------------
        # Total actual samples for this disease
        # ----------------------------------------------------

        actual_samples = (
            confusion_matrix[class_index].sum()
        )

        # ----------------------------------------------------
        # Correct predictions
        # ----------------------------------------------------

        correct_predictions = (
            confusion_matrix[
                class_index,
                class_index
            ]
        )

        # ----------------------------------------------------
        # Recall
        # ----------------------------------------------------

        if actual_samples > 0:

            recall = (
                correct_predictions
                / actual_samples
            )

        else:

            recall = 0.0

        # ----------------------------------------------------
        # Disease name
        # ----------------------------------------------------

        disease_name = label_to_disease.get(
            class_index,
            f"Class {class_index}"
        )

        results.append({
            "label": class_index,
            "disease": disease_name,
            "samples": int(actual_samples),
            "correct_predictions": int(
                correct_predictions
            ),
            "recall": recall
        })

    return pd.DataFrame(
        results
    )


# ============================================================
# Plot confusion matrix
# ============================================================

def plot_confusion_matrix(
    confusion_matrix,
    label_to_disease
):

    plt.figure(
        figsize=(22, 20)
    )

    plt.imshow(
        confusion_matrix,
        interpolation="nearest",
        aspect="auto"
    )

    plt.title(
        "Final Global Model - Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    number_of_classes = (
        confusion_matrix.shape[0]
    )

    # --------------------------------------------------------
    # For 100 classes, displaying every disease name would
    # make the figure unreadable.
    #
    # Therefore, display class numbers on the axes.
    # The full disease-name mapping is saved separately.
    # --------------------------------------------------------

    tick_positions = np.arange(
        number_of_classes
    )

    plt.xticks(
        tick_positions,
        tick_positions,
        rotation=90,
        fontsize=6
    )

    plt.yticks(
        tick_positions,
        tick_positions,
        fontsize=6
    )

    colorbar = plt.colorbar()

    colorbar.set_label(
        "Number of Samples"
    )

    plt.tight_layout()

    output_path = (
        PLOTS_DIR
        / "final_global_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nConfusion matrix visualization saved to:"
    )

    print(
        output_path
    )


# ============================================================
# Save per-class results
# ============================================================

def save_class_results(
    class_results
):

    output_path = (
        RESULTS_DIR
        / "final_global_per_class_results.csv"
    )

    class_results.to_csv(
        output_path,
        index=False
    )

    print(
        "\nPer-class results saved to:"
    )

    print(
        output_path
    )

    return output_path


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print("AI HEALTHMATE")
    print("FINAL GLOBAL MODEL CONFUSION MATRIX ANALYSIS")
    print("=" * 75)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print(
        "\nLoading label mapping..."
    )

    label_to_disease = (
        load_label_mapping()
    )

    print(
        f"Number of disease classes: "
        f"{len(label_to_disease)}"
    )

    print(
        "\nLoading confusion matrix..."
    )

    confusion_matrix = (
        load_confusion_matrix()
    )

    print(
        f"Confusion matrix shape: "
        f"{confusion_matrix.shape}"
    )

    # --------------------------------------------------------
    # Verify matrix
    # --------------------------------------------------------

    if (
        confusion_matrix.shape[0]
        != confusion_matrix.shape[1]
    ):

        raise ValueError(
            "Confusion matrix must be square."
        )

    if (
        confusion_matrix.shape[0]
        != len(label_to_disease)
    ):

        raise ValueError(
            "Number of confusion-matrix classes "
            "does not match the label mapping."
        )

    print(
        "\nConfusion matrix verification passed."
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    plot_confusion_matrix(
        confusion_matrix,
        label_to_disease
    )

    # --------------------------------------------------------
    # Analyze classes
    # --------------------------------------------------------

    class_results = (
        analyze_classes(
            confusion_matrix,
            label_to_disease
        )
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    save_class_results(
        class_results
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PER-CLASS ANALYSIS")
    print("=" * 75)

    # --------------------------------------------------------
    # Classes with highest recall
    # --------------------------------------------------------

    best_classes = (
        class_results
        .sort_values(
            "recall",
            ascending=False
        )
        .head(10)
    )

    print(
        "\nTop 10 classes by recall:"
    )

    print(
        best_classes[
            [
                "label",
                "disease",
                "samples",
                "correct_predictions",
                "recall"
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Classes with lowest recall
    # --------------------------------------------------------

    lowest_classes = (
        class_results[
            class_results["samples"] > 0
        ]
        .sort_values(
            "recall",
            ascending=True
        )
        .head(10)
    )

    print(
        "\nBottom 10 classes by recall:"
    )

    print(
        lowest_classes[
            [
                "label",
                "disease",
                "samples",
                "correct_predictions",
                "recall"
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Overall matrix statistics
    # --------------------------------------------------------

    total_samples = (
        confusion_matrix.sum()
    )

    correct_predictions = (
        np.trace(confusion_matrix)
    )

    overall_accuracy = (
        correct_predictions
        / total_samples
    )

    print(
        "\n" + "=" * 75
    )

    print(
        "CONFUSION MATRIX SUMMARY"
    )

    print(
        "=" * 75
    )

    print(
        f"\nTotal samples: "
        f"{int(total_samples)}"
    )

    print(
        f"Correct predictions: "
        f"{int(correct_predictions)}"
    )

    print(
        f"Overall accuracy: "
        f"{overall_accuracy * 100:.2f}%"
    )

    print(
        "\nConfusion matrix analysis completed successfully."
    )


if __name__ == "__main__":
    main()