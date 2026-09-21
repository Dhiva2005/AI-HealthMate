import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path


# ============================================================
# 1. FIND PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# 2. LOAD ORIGINAL DATASET
# ============================================================

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Diseases_and_Symptoms_dataset.csv"
)

print("Loading dataset from:")
print(DATASET_PATH)

df = pd.read_csv(DATASET_PATH)

print("\nOriginal dataset loaded successfully.")
print("Dataset shape:", df.shape)


# ============================================================
# 3. FIND THE DISEASE COLUMN
# ============================================================

print("\nSearching for the disease column...")


candidate_columns = []

for column in df.columns:

    unique_count = df[column].nunique(dropna=True)

    if df[column].dtype == "object" and unique_count > 2:

        candidate_columns.append(
            (column, unique_count)
        )


# ============================================================
# 4. DISPLAY POSSIBLE DISEASE COLUMNS
# ============================================================

print("\nPossible disease columns found:")

if len(candidate_columns) == 0:

    print("No text columns with more than 2 unique values were found.")

else:

    for column, unique_count in candidate_columns:

        print(
            f" - {column!r}: "
            f"{unique_count} unique values"
        )


# ============================================================
# 5. FIND COLUMN WITH 100 DISEASES
# ============================================================

matching_columns = [
    (column, unique_count)
    for column, unique_count in candidate_columns
    if unique_count == 100
]


if len(matching_columns) == 1:

    TARGET_COLUMN = matching_columns[0][0]

elif len(matching_columns) > 1:

    raise ValueError(
        "\nERROR: Multiple columns contain exactly "
        "100 unique values. Cannot safely choose "
        "the disease column automatically."
    )

else:

    raise ValueError(
        "\nERROR: Could not find a column containing "
        "exactly 100 disease classes."
    )


print(
    "\nDisease column detected:",
    repr(TARGET_COLUMN)
)


# ============================================================
# 6. VERIFY DISEASE COLUMN
# ============================================================

number_of_diseases = df[TARGET_COLUMN].nunique(
    dropna=True
)

print(
    "Number of disease classes:",
    number_of_diseases
)


if number_of_diseases != 100:

    raise ValueError(
        "\nERROR: Expected 100 disease classes, "
        f"but found {number_of_diseases}."
    )


print(
    "Disease column verification: PASSED"
)


# ============================================================
# 7. DISPLAY SAMPLE DISEASE VALUES
# ============================================================

print("\nSample disease values:")

sample_diseases = (
    df[TARGET_COLUMN]
    .dropna()
    .unique()[:10]
)

for disease in sample_diseases:

    print(" -", disease)


# ============================================================
# 8. CREATE THREE HOSPITAL DATASETS
# ============================================================

print("\nCreating hospital datasets...")


# Hospital 1 gets approximately one-third
# of the complete dataset.

hospital_1, remaining = train_test_split(
    df,
    test_size=2 / 3,
    stratify=df[TARGET_COLUMN],
    random_state=42
)


# Split the remaining data equally
# between Hospital 2 and Hospital 3.

hospital_2, hospital_3 = train_test_split(
    remaining,
    test_size=1 / 2,
    stratify=remaining[TARGET_COLUMN],
    random_state=42
)


# ============================================================
# 9. DISPLAY DATASET SIZES
# ============================================================

print("\nHospital datasets created.")

print("\nHospital 1:")
print("Rows:", len(hospital_1))
print("Columns:", len(hospital_1.columns))

print("\nHospital 2:")
print("Rows:", len(hospital_2))
print("Columns:", len(hospital_2.columns))

print("\nHospital 3:")
print("Rows:", len(hospital_3))
print("Columns:", len(hospital_3.columns))


# ============================================================
# 10. VERIFY TOTAL RECORDS
# ============================================================

total_hospital_records = (
    len(hospital_1)
    + len(hospital_2)
    + len(hospital_3)
)

print(
    "\nTotal hospital records:",
    total_hospital_records
)

print(
    "Original records:",
    len(df)
)


if total_hospital_records != len(df):

    raise ValueError(
        "\nERROR: Records were lost during splitting."
    )


print(
    "\nRecord count verification: PASSED"
)


# ============================================================
# 11. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "federated_learning"
    / "data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 12. SAVE HOSPITAL DATASETS
# ============================================================

hospital_1_path = (
    OUTPUT_DIR / "hospital_1.csv"
)

hospital_2_path = (
    OUTPUT_DIR / "hospital_2.csv"
)

hospital_3_path = (
    OUTPUT_DIR / "hospital_3.csv"
)


hospital_1.to_csv(
    hospital_1_path,
    index=False
)

hospital_2.to_csv(
    hospital_2_path,
    index=False
)

hospital_3.to_csv(
    hospital_3_path,
    index=False
)


# ============================================================
# 13. CHECK DISEASE DISTRIBUTION
# ============================================================

print("\n========================================")
print("DISEASE DISTRIBUTION CHECK")
print("========================================")


hospital_1_diseases = (
    hospital_1[TARGET_COLUMN]
    .nunique()
)

hospital_2_diseases = (
    hospital_2[TARGET_COLUMN]
    .nunique()
)

hospital_3_diseases = (
    hospital_3[TARGET_COLUMN]
    .nunique()
)


print(
    "Hospital 1 diseases:",
    hospital_1_diseases
)

print(
    "Hospital 2 diseases:",
    hospital_2_diseases
)

print(
    "Hospital 3 diseases:",
    hospital_3_diseases
)


# ============================================================
# 14. FINAL VERIFICATION
# ============================================================

if (
    hospital_1_diseases != 100
    or hospital_2_diseases != 100
    or hospital_3_diseases != 100
):

    raise ValueError(
        "\nERROR: One or more hospitals do not "
        "contain all 100 disease classes."
    )


print(
    "\nDisease distribution verification: PASSED"
)


# ============================================================
# 15. FINAL OUTPUT
# ============================================================

print("\n========================================")
print("FEDERATED DATASET CREATION COMPLETE")
print("========================================")

print("\nOriginal dataset:")
print(DATASET_PATH)

print("\nHospital 1:")
print(hospital_1_path)

print("\nHospital 2:")
print(hospital_2_path)

print("\nHospital 3:")
print(hospital_3_path)

print("\nFinal summary:")
print("Original records:", len(df))
print("Hospital 1 records:", len(hospital_1))
print("Hospital 2 records:", len(hospital_2))
print("Hospital 3 records:", len(hospital_3))
print("Total records:", total_hospital_records)
print("Disease classes:", number_of_diseases)

print(
    "\nFederated dataset preparation "
    "completed successfully!"
)