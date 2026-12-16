from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT
    / "data"
    / "raw"
    / "Diseases_and_Symptoms_dataset.csv"
)


def main():
    print("=" * 60)
    print("AI HEALTHMATE - DATA TUNING")
    print("DATASET VALIDATION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print("\nDataset not found!")
        print(f"Expected location: {DATASET_PATH}")
        print("Copy the CSV into data/raw/ and try again.")
        return

    df = pd.read_csv(DATASET_PATH)

    print(f"\nDataset shape: {df.shape}")
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Missing values: {df.isna().sum().sum():,}")
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")

    if "diseases" not in df.columns:
        print("\nERROR: The 'diseases' column is missing.")
        return

    X = df.drop(columns=["diseases"])
    y = df["diseases"]

    print(f"Symptom features: {X.shape[1]}")
    print(f"Disease classes: {y.nunique()}")

    invalid_features = [
        col for col in X.columns
        if not X[col].isin([0, 1]).all()
    ]

    print(
        "Features with non-binary values:",
        len(invalid_features)
    )

    if invalid_features:
        print("Examples:", invalid_features[:10])

    print("\nTop 10 disease classes:")
    print(y.value_counts().head(10).to_string())

    print("\nDataset validation finished.")
    print("No original project files were modified.")


if __name__ == "__main__":
    main()
