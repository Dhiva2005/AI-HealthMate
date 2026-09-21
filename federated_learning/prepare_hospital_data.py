import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEDERATED_DATA_DIR = (
    PROJECT_ROOT
    / "federated_learning"
    / "data"
)

PREPARED_DATA_DIR = (
    PROJECT_ROOT
    / "federated_learning"
    / "prepared_data"
)


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

PREPARED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. HOSPITAL FILES
# ============================================================

hospital_files = {
    "hospital_1": FEDERATED_DATA_DIR / "hospital_1.csv",
    "hospital_2": FEDERATED_DATA_DIR / "hospital_2.csv",
    "hospital_3": FEDERATED_DATA_DIR / "hospital_3.csv"
}


# ============================================================
# 4. LOAD ALL HOSPITAL DATASETS
# ============================================================

print("Loading hospital datasets...")

hospital_data = {}

for hospital_name, file_path in hospital_files.items():

    print(f"\nLoading {hospital_name}:")
    print(file_path)

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)

    hospital_data[hospital_name] = df


# ============================================================
# 5. CHECK DISEASE COLUMN
# ============================================================

TARGET_COLUMN = "diseases"

for hospital_name, df in hospital_data.items():

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"'{TARGET_COLUMN}' column was not found "
            f"in {hospital_name}."
        )


print("\nDisease column verification: PASSED")


# ============================================================
# 6. CREATE A COMMON DISEASE LABEL MAPPING
# ============================================================

print("\nCreating common disease label mapping...")


# Combine disease names from all hospitals
all_diseases = set()

for df in hospital_data.values():

    all_diseases.update(
        df[TARGET_COLUMN].unique()
    )


# Sort diseases to guarantee the same order
# for every hospital.

all_diseases = sorted(all_diseases)


print(
    "Number of unique diseases:",
    len(all_diseases)
)


if len(all_diseases) != 100:

    raise ValueError(
        "Expected 100 diseases, but found "
        f"{len(all_diseases)}."
    )


# Create:
#
# disease name → numerical label

label_mapping = {
    disease: index
    for index, disease in enumerate(all_diseases)
}


# ============================================================
# 7. SAVE LABEL MAPPING
# ============================================================

mapping_path = (
    PREPARED_DATA_DIR
    / "label_mapping.json"
)

with open(
    mapping_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        label_mapping,
        file,
        indent=4
    )


print(
    "Label mapping saved to:",
    mapping_path
)


# ============================================================
# 8. PROCESS EACH HOSPITAL
# ============================================================

for hospital_name, df in hospital_data.items():

    print("\n========================================")
    print(f"PROCESSING {hospital_name.upper()}")
    print("========================================")


    # --------------------------------------------------------
    # Separate features and target
    # --------------------------------------------------------

    X = df.drop(
        columns=[TARGET_COLUMN]
    )

    y = df[TARGET_COLUMN]


    # --------------------------------------------------------
    # Verify number of features
    # --------------------------------------------------------

    print(
        "Number of features:",
        X.shape[1]
    )


    if X.shape[1] != 230:

        raise ValueError(
            f"{hospital_name} should have 230 "
            f"features, but found {X.shape[1]}."
        )


    # --------------------------------------------------------
    # Convert disease names to numerical labels
    # --------------------------------------------------------

    y_encoded = y.map(label_mapping)


    # --------------------------------------------------------
    # Verify encoding
    # --------------------------------------------------------

    if y_encoded.isna().any():

        raise ValueError(
            f"Unknown disease found in {hospital_name}."
        )


    y_encoded = y_encoded.astype(int)


    # --------------------------------------------------------
    # Train/test split
    #
    # 80% training
    # 20% testing
    #
    # Stratified so all diseases are represented.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        stratify=y_encoded,
        random_state=42
    )


    # --------------------------------------------------------
    # Reset indexes
    # --------------------------------------------------------

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)


    # --------------------------------------------------------
    # Save training data
    # --------------------------------------------------------

    X_train_path = (
        PREPARED_DATA_DIR
        / f"{hospital_name}_X_train.csv"
    )

    X_test_path = (
        PREPARED_DATA_DIR
        / f"{hospital_name}_X_test.csv"
    )

    y_train_path = (
        PREPARED_DATA_DIR
        / f"{hospital_name}_y_train.csv"
    )

    y_test_path = (
        PREPARED_DATA_DIR
        / f"{hospital_name}_y_test.csv"
    )


    X_train.to_csv(
        X_train_path,
        index=False
    )

    X_test.to_csv(
        X_test_path,
        index=False
    )

    y_train.to_csv(
        y_train_path,
        index=False,
        header=True
    )

    y_test.to_csv(
        y_test_path,
        index=False,
        header=True
    )


    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        "Original samples:",
        len(df)
    )

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Testing samples:",
        len(X_test)
    )

    print(
        "Training features:",
        X_train.shape
    )

    print(
        "Testing features:",
        X_test.shape
    )


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("HOSPITAL DATA PREPARATION COMPLETE")
print("========================================")

print(
    "\nPrepared data saved in:"
)

print(
    PREPARED_DATA_DIR
)

print("\nFiles created:")

for file in sorted(
    PREPARED_DATA_DIR.iterdir()
):

    print(
        " -",
        file.name
    )


print("\nNumber of diseases:", len(all_diseases))

print(
    "\nAll three hospitals now have:"
)

print(
    "230 symptom features"
)

print(
    "100 common disease labels"
)

print(
    "80% training data"
)

print(
    "20% testing data"
)

print(
    "\nHospital data preparation completed successfully!"
)