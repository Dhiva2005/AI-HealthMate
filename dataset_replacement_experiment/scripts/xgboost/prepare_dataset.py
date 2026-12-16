import pandas as pd
import json
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/new_disease_dataset.csv")
OUTPUT_DIR = Path("data/xgboost_benchmark")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MIN_INITIAL_PATTERNS = 30
MIN_FINAL_PATTERNS = 40

print("=" * 65)
print("XGBOOST BENCHMARK DATA PREPARATION")
print("=" * 65)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

features = [c for c in df.columns if c != "diseases"]

print("\nOriginal records:", len(df))
print("Original features:", len(features))
print("Original disease classes:", df["diseases"].nunique())

# --------------------------------------------------
# REMOVE EXACT DUPLICATES
# --------------------------------------------------

df = df.drop_duplicates().copy()

print("\nAfter exact duplicate removal:", len(df))

# --------------------------------------------------
# INITIAL DISEASE ELIGIBILITY
# --------------------------------------------------

initial_patterns = (
    df.groupby("diseases")[features]
    .apply(lambda x: len(x.drop_duplicates()))
)

eligible_diseases = initial_patterns[
    initial_patterns >= MIN_INITIAL_PATTERNS
].index

benchmark = df[
    df["diseases"].isin(eligible_diseases)
].copy()

print("\nInitial eligible diseases:", len(eligible_diseases))
print("Initial eligible records:", len(benchmark))

# --------------------------------------------------
# IDENTIFY SYMPTOM PATTERNS
# --------------------------------------------------

benchmark["_pattern"] = pd.util.hash_pandas_object(
    benchmark[features],
    index=False
).values

pattern_disease_counts = (
    benchmark.groupby("_pattern")["diseases"].nunique()
)

conflicting_patterns = pattern_disease_counts[
    pattern_disease_counts > 1
].index

# --------------------------------------------------
# REMOVE AMBIGUOUS PATTERNS
# --------------------------------------------------

clean = benchmark[
    ~benchmark["_pattern"].isin(conflicting_patterns)
].copy()

# --------------------------------------------------
# FINAL 40-PATTERN ELIGIBILITY
# --------------------------------------------------

final_pattern_counts = (
    clean.groupby("diseases")["_pattern"].nunique()
)

final_diseases = final_pattern_counts[
    final_pattern_counts >= MIN_FINAL_PATTERNS
].index

final_df = clean[
    clean["diseases"].isin(final_diseases)
].copy()

# Drop temporary pattern column
final_df.drop(columns=["_pattern"], inplace=True)

# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

final_counts = final_df["diseases"].value_counts()

print("\n" + "=" * 65)
print("FINAL BENCHMARK SUMMARY")
print("=" * 65)

print("Final records:", len(final_df))
print("Final features:", len(features))
print("Final disease classes:", final_df["diseases"].nunique())
print("Minimum unique patterns per disease:",
      final_pattern_counts.loc[final_diseases].min())
print("Maximum unique patterns per disease:",
      final_pattern_counts.loc[final_diseases].max())

print("\nMissing values:", int(final_df.isnull().sum().sum()))
print("Exact duplicates:", int(final_df.duplicated().sum()))

# --------------------------------------------------
# SAVE DATASET
# --------------------------------------------------

dataset_path = OUTPUT_DIR / "xgboost_clean_dataset.csv"
final_df.to_csv(dataset_path, index=False)

# --------------------------------------------------
# SAVE PREPARATION REPORT
# --------------------------------------------------

report = {
    "source_dataset": str(INPUT_FILE),
    "original_records": int(pd.read_csv(INPUT_FILE).shape[0]),
    "records_after_exact_duplicate_removal": int(len(df)),
    "initial_eligible_classes": int(len(eligible_diseases)),
    "initial_eligible_records": int(len(benchmark)),
    "conflicting_patterns_removed": int(len(conflicting_patterns)),
    "final_eligible_classes": int(final_df["diseases"].nunique()),
    "final_records": int(len(final_df)),
    "symptom_features": int(len(features)),
    "minimum_unique_patterns_per_disease": MIN_FINAL_PATTERNS,
    "random_state": 42
}

report_path = OUTPUT_DIR / "preparation_report.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\nSaved benchmark dataset:", dataset_path)
print("Saved preparation report:", report_path)

print("\nDATA PREPARATION COMPLETED")
print("=" * 65)
