from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data" / "raw"
    / "Diseases_and_Symptoms_dataset.csv"
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)

    X = df.drop(columns=["diseases"])
    y = df["diseases"].astype(str)

    # Count distinct disease labels for each symptom pattern.
    pattern_data = X.copy()
    pattern_data["_disease"] = y.to_numpy()

    pattern_groups = pattern_data.groupby(
        list(X.columns),
        sort=False,
        dropna=False
    )["_disease"]

    pattern_summary = pattern_groups.agg(
        record_count="size",
        disease_count="nunique",
        diseases=lambda values: " | ".join(
            sorted(set(values))
        )
    ).reset_index()

    # Patterns associated with multiple disease labels.
    conflicts = pattern_summary[
        pattern_summary["disease_count"] > 1
    ].copy()

    # Repeated symptom patterns, regardless of label.
    repeated = pattern_summary[
        pattern_summary["record_count"] > 1
    ].copy()

    print("\n" + "=" * 60)
    print("SYMPTOM PATTERN ANALYSIS")
    print("=" * 60)

    print(f"Total records: {len(df):,}")
    print(f"Unique symptom patterns: {len(pattern_summary):,}")
    print(f"Repeated symptom patterns: {len(repeated):,}")
    print(
        "Patterns with conflicting disease labels:",
        len(conflicts)
    )

    if not conflicts.empty:
        print("\nExamples of conflicting patterns:")
        print(
            conflicts[
                ["record_count", "disease_count", "diseases"]
            ].head(10).to_string(index=False)
        )

        conflicts.to_csv(
            RESULTS_DIR / "conflicting_symptom_patterns.csv",
            index=False
        )

    pattern_summary.to_csv(
        RESULTS_DIR / "symptom_pattern_summary.csv",
        index=False
    )

    print(f"\nResults saved in: {RESULTS_DIR}")
    print("Original dataset was not modified.")


if __name__ == "__main__":
    main()
