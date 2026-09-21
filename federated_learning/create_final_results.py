from pathlib import Path

import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Existing Centralized Random Forest Results
# ============================================================

CENTRALIZED_ACCURACY = 0.8709
CENTRALIZED_MACRO_F1 = 0.8694
CENTRALIZED_WEIGHTED_F1 = 0.8710


# ============================================================
# Local Hospital Model Results
# ============================================================

LOCAL_RESULTS = [
    {
        "Model": "Hospital 1 Local Model",
        "Accuracy": 0.8896,
        "Macro Precision": None,
        "Macro Recall": None,
        "Macro F1": None,
        "Weighted F1": None
    },
    {
        "Model": "Hospital 2 Local Model",
        "Accuracy": 0.8776,
        "Macro Precision": None,
        "Macro Recall": None,
        "Macro F1": None,
        "Weighted F1": None
    },
    {
        "Model": "Hospital 3 Local Model",
        "Accuracy": 0.8878,
        "Macro Precision": None,
        "Macro Recall": None,
        "Macro F1": None,
        "Weighted F1": None
    }
]


# ============================================================
# Load Federated Results
# ============================================================

FEDERATED_RESULTS_PATH = (
    RESULTS_DIR
    / "federated_evaluation_results.csv"
)


def load_federated_results():

    if not FEDERATED_RESULTS_PATH.exists():

        raise FileNotFoundError(
            f"Federated evaluation results not found:\n"
            f"{FEDERATED_RESULTS_PATH}"
        )

    df = pd.read_csv(
        FEDERATED_RESULTS_PATH
    )

    print("\nFederated result columns:")

    for column in df.columns:
        print(f"  - {column}")

    print("\nFederated result data:")
    print(df.to_string(index=False))

    return df


# ============================================================
# Detect Round / Model Column
# ============================================================

def find_round_column(df):

    possible_columns = [
        "round",
        "Round",
        "ROUND",
        "model",
        "Model",
        "MODEL",
        "round_number",
        "Round Number"
    ]

    for column in possible_columns:

        if column in df.columns:
            return column

    raise ValueError(
        "\nCould not identify the round/model column.\n"
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# Find Final Global Model
# ============================================================

def get_final_global_result(df):

    round_column = find_round_column(df)

    values = (
        df[round_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # First try exact "final global model"
    # --------------------------------------------------------

    mask = (
        values == "final global model"
    )

    final_rows = df[mask]

    if not final_rows.empty:

        print(
            "\nFinal Global Model found."
        )

        return final_rows.iloc[0]

    # --------------------------------------------------------
    # Some result files may identify the final model using
    # "final", "global", or "final_global_model".
    # --------------------------------------------------------

    alternative_masks = [
        values == "final",
        values == "global",
        values == "final_global_model",
        values == "final global",
        values.str.contains(
            "final global",
            na=False
        )
    ]

    for alternative_mask in alternative_masks:

        final_rows = df[
            alternative_mask
        ]

        if not final_rows.empty:

            print(
                "\nFinal Global Model found "
                "using alternative label."
            )

            return final_rows.iloc[0]

    # --------------------------------------------------------
    # If the CSV contains exactly six rows and five of them
    # are numbered rounds, the sixth row is expected to be
    # the final global result.
    #
    # We identify it using non-numeric round labels.
    # --------------------------------------------------------

    numeric_rounds = pd.to_numeric(
        values,
        errors="coerce"
    )

    non_numeric_rows = df[
        numeric_rounds.isna()
    ]

    if len(non_numeric_rows) == 1:

        print(
            "\nFinal Global Model identified as "
            "the only non-numbered result row."
        )

        return non_numeric_rows.iloc[0]

    # --------------------------------------------------------
    # Last safe fallback:
    # If exactly 6 rows exist, use the sixth row because the
    # federated evaluation workflow generates Round 1-5
    # followed by the final global model.
    # --------------------------------------------------------

    if len(df) == 6:

        print(
            "\nFinal Global Model identified as "
            "the sixth result row."
        )

        return df.iloc[-1]

    raise ValueError(
        "\nFinal Global Model result could not be identified.\n"
        f"Column used: {round_column}\n"
        f"Values found: {list(df[round_column])}"
    )


# ============================================================
# Create Main Comparison Table
# ============================================================

def create_main_comparison_table(
    final_global
):

    rows = []

    # --------------------------------------------------------
    # Centralized Random Forest
    # --------------------------------------------------------

    rows.append({
        "Model": "Centralized Random Forest",
        "Accuracy": CENTRALIZED_ACCURACY,
        "Macro Precision": None,
        "Macro Recall": None,
        "Macro F1": CENTRALIZED_MACRO_F1,
        "Weighted F1": CENTRALIZED_WEIGHTED_F1
    })

    # --------------------------------------------------------
    # Local Hospital Models
    # --------------------------------------------------------

    for result in LOCAL_RESULTS:

        rows.append(result)

    # --------------------------------------------------------
    # Federated Global Model
    # --------------------------------------------------------

    rows.append({
        "Model": "Federated Global Model",
        "Accuracy": float(
            final_global["accuracy"]
        ),
        "Macro Precision": float(
            final_global["macro_precision"]
        ),
        "Macro Recall": float(
            final_global["macro_recall"]
        ),
        "Macro F1": float(
            final_global["macro_f1"]
        ),
        "Weighted F1": float(
            final_global["weighted_f1"]
        )
    })

    return pd.DataFrame(
        rows
    )


# ============================================================
# Create Federated Round Table
# ============================================================

def create_round_table(
    df
):

    round_column = find_round_column(
        df
    )

    values = (
        df[round_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    numeric_rounds = pd.to_numeric(
        values,
        errors="coerce"
    )

    round_df = df[
        numeric_rounds.notna()
    ].copy()

    round_df["round"] = (
        numeric_rounds[
            numeric_rounds.notna()
        ]
        .astype(int)
        .values
    )

    # --------------------------------------------------------
    # Make sure metric columns are numeric
    # --------------------------------------------------------

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    for column in metric_columns:

        if column in round_df.columns:

            round_df[column] = pd.to_numeric(
                round_df[column],
                errors="coerce"
            )

    round_df = (
        round_df
        .sort_values("round")
        .reset_index(drop=True)
    )

    required_columns = [
        "round",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    available_columns = [
        column
        for column in required_columns
        if column in round_df.columns
    ]

    return round_df[
        available_columns
    ]


# ============================================================
# Calculate Improvement
# ============================================================

def calculate_improvement(
    final_global
):

    federated_accuracy = float(
        final_global["accuracy"]
    )

    federated_macro_f1 = float(
        final_global["macro_f1"]
    )

    federated_weighted_f1 = float(
        final_global["weighted_f1"]
    )

    return {
        "Accuracy improvement": (
            federated_accuracy
            - CENTRALIZED_ACCURACY
        ),

        "Macro F1 improvement": (
            federated_macro_f1
            - CENTRALIZED_MACRO_F1
        ),

        "Weighted F1 improvement": (
            federated_weighted_f1
            - CENTRALIZED_WEIGHTED_F1
        )
    }


# ============================================================
# Save Text Summary
# ============================================================

def save_text_summary(
    comparison_df,
    round_df,
    improvements
):

    output_path = (
        RESULTS_DIR
        / "final_experimental_results.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "=" * 80
            + "\n"
        )

        file.write(
            "AI HEALTHMATE - FINAL EXPERIMENTAL RESULTS\n"
        )

        file.write(
            "=" * 80
            + "\n\n"
        )

        file.write(
            "MODEL COMPARISON\n"
        )

        file.write(
            "-" * 80
            + "\n"
        )

        file.write(
            comparison_df.to_string(
                index=False
            )
        )

        file.write(
            "\n\n"
        )

        file.write(
            "FEDERATED LEARNING ROUND RESULTS\n"
        )

        file.write(
            "-" * 80
            + "\n"
        )

        file.write(
            round_df.to_string(
                index=False
            )
        )

        file.write(
            "\n\n"
        )

        file.write(
            "FEDERATED VS CENTRALIZED OBSERVED DIFFERENCE\n"
        )

        file.write(
            "-" * 80
            + "\n"
        )

        for metric, value in improvements.items():

            file.write(
                f"{metric}: "
                f"{value * 100:.2f} percentage points\n"
            )

        file.write(
            "\n"
        )

        file.write(
            "Methodological note:\n"
        )

        file.write(
            "The centralized Random Forest and federated "
            "neural-network models use different model "
            "architectures and training procedures. "
            "Therefore, the comparison represents the "
            "observed experimental results rather than "
            "a controlled architecture-identical benchmark.\n"
        )

    return output_path


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 80)
    print("AI HEALTHMATE")
    print("FINAL EXPERIMENTAL RESULTS")
    print("=" * 80)

    # --------------------------------------------------------
    # Load federated results
    # --------------------------------------------------------

    print(
        "\nLoading federated evaluation results..."
    )

    federated_df = (
        load_federated_results()
    )

    print(
        f"\nLoaded {len(federated_df)} result rows."
    )

    # --------------------------------------------------------
    # Get final global model
    # --------------------------------------------------------

    final_global = (
        get_final_global_result(
            federated_df
        )
    )

    # --------------------------------------------------------
    # Main comparison
    # --------------------------------------------------------

    comparison_df = (
        create_main_comparison_table(
            final_global
        )
    )

    # --------------------------------------------------------
    # Round results
    # --------------------------------------------------------

    round_df = (
        create_round_table(
            federated_df
        )
    )

    # --------------------------------------------------------
    # Improvements
    # --------------------------------------------------------

    improvements = (
        calculate_improvement(
            final_global
        )
    )

    # --------------------------------------------------------
    # Display model comparison
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "MODEL COMPARISON"
    )

    print(
        "=" * 80
    )

    display_df = (
        comparison_df.copy()
    )

    metric_columns = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1"
    ]

    for column in metric_columns:

        display_df[column] = (
            display_df[column]
            .apply(
                lambda x:
                "N/A"
                if pd.isna(x)
                else f"{x * 100:.2f}%"
            )
        )

    print(
        display_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Display federated rounds
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "FEDERATED LEARNING ROUND RESULTS"
    )

    print(
        "=" * 80
    )

    round_display = (
        round_df.copy()
    )

    for column in round_display.columns:

        if column != "round":

            round_display[column] = (
                round_display[column]
                .apply(
                    lambda x:
                    "N/A"
                    if pd.isna(x)
                    else f"{x * 100:.2f}%"
                )
            )

    print(
        round_display.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Display improvements
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "OBSERVED FEDERATED VS CENTRALIZED DIFFERENCE"
    )

    print(
        "=" * 80
    )

    for metric, value in improvements.items():

        print(
            f"{metric}: "
            f"{value * 100:.2f} percentage points"
        )

    # --------------------------------------------------------
    # Save comparison CSV
    # --------------------------------------------------------

    comparison_path = (
        RESULTS_DIR
        / "final_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # Save round CSV
    # --------------------------------------------------------

    round_path = (
        RESULTS_DIR
        / "final_federated_round_results.csv"
    )

    round_df.to_csv(
        round_path,
        index=False
    )

    # --------------------------------------------------------
    # Save text report
    # --------------------------------------------------------

    text_path = (
        save_text_summary(
            comparison_df,
            round_df,
            improvements
        )
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "FILES CREATED"
    )

    print(
        "=" * 80
    )

    print(
        f"\n1. {comparison_path}"
    )

    print(
        f"2. {round_path}"
    )

    print(
        f"3. {text_path}"
    )

    print(
        "\nFinal experimental results generated successfully."
    )


if __name__ == "__main__":
    main()