from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = (
    PROJECT_ROOT / "results"
)

OUTPUT_DIR = (
    RESULTS_DIR / "plots"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Load federated evaluation results
# ============================================================

def load_results():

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

    # Keep only the five federated rounds.
    # The final global model duplicates Round 5,
    # so it is excluded from the round-by-round graph.

    rounds = dataframe[
        dataframe["model"].str.startswith(
            "Round "
        )
    ].copy()

    rounds = rounds.sort_values(
        "round"
    )

    return rounds


# ============================================================
# Plot accuracy
# ============================================================

def plot_accuracy(dataframe):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        dataframe["round"],
        dataframe["accuracy"] * 100,
        marker="o"
    )

    plt.xlabel(
        "Federated Round"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    plt.title(
        "Federated Learning Accuracy Across Rounds"
    )

    plt.xticks(
        dataframe["round"]
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "federated_accuracy_by_round.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(
        f"Accuracy graph saved to:\n"
        f"{output_path}"
    )


# ============================================================
# Plot F1-score
# ============================================================

def plot_f1(dataframe):

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        dataframe["round"],
        dataframe["macro_f1"] * 100,
        marker="o",
        label="Macro F1"
    )

    plt.plot(
        dataframe["round"],
        dataframe["weighted_f1"] * 100,
        marker="s",
        label="Weighted F1"
    )

    plt.xlabel(
        "Federated Round"
    )

    plt.ylabel(
        "F1-score (%)"
    )

    plt.title(
        "Federated Learning F1-score Across Rounds"
    )

    plt.xticks(
        dataframe["round"]
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "federated_f1_by_round.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print(
        f"F1 graph saved to:\n"
        f"{output_path}"
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AI HEALTHMATE")
    print("FEDERATED LEARNING RESULT VISUALIZATION")
    print("=" * 70)

    dataframe = load_results()

    print(
        "\nFederated round results:"
    )

    print(
        dataframe[
            [
                "round",
                "accuracy",
                "macro_f1",
                "weighted_f1"
            ]
        ].to_string(
            index=False
        )
    )

    plot_accuracy(
        dataframe
    )

    plot_f1(
        dataframe
    )

    print(
        "\nVisualization completed successfully."
    )


if __name__ == "__main__":
    main()