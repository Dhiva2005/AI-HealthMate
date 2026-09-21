from pathlib import Path

import pandas as pd
import tensorflow as tf

from models.local_model import create_model


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PREPARED_DATA_DIR = PROJECT_ROOT / "prepared_data"
MODEL_DIR = PROJECT_ROOT / "local_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

HOSPITALS = [1, 2, 3]

EPOCHS = 5
BATCH_SIZE = 64


# ============================================================
# Load hospital data
# ============================================================

def load_hospital_data(hospital_id):
    """
    Load the prepared train/test data for one hospital.
    """

    X_train_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_X_train.csv"
    )

    X_test_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_X_test.csv"
    )

    y_train_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_y_train.csv"
    )

    y_test_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_y_test.csv"
    )

    X_train = pd.read_csv(X_train_path)
    X_test = pd.read_csv(X_test_path)

    y_train = pd.read_csv(y_train_path).iloc[:, 0]
    y_test = pd.read_csv(y_test_path).iloc[:, 0]

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# Train one hospital model
# ============================================================

def train_hospital(hospital_id):
    """
    Train a local neural-network model for one hospital.
    """

    print("\n" + "=" * 70)
    print(f"TRAINING HOSPITAL {hospital_id}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = load_hospital_data(
        hospital_id
    )

    print("\nData loaded successfully.")

    print(f"Training samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")
    print(f"Input features   : {X_train.shape[1]}")
    print(f"Output classes   : {y_train.nunique()}")

    # --------------------------------------------------------
    # Convert data to numeric arrays
    # --------------------------------------------------------

    X_train = X_train.astype("float32")
    X_test = X_test.astype("float32")

    y_train = y_train.astype("int32")
    y_test = y_test.astype("int32")

    # --------------------------------------------------------
    # Create the common neural network
    # --------------------------------------------------------

    model = create_model()

    print("\nLocal model created.")

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nStarting local training...\n")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print("\n" + "-" * 70)
    print(f"Hospital {hospital_id} Local Model Results")
    print("-" * 70)

    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy:.4f}")
    print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # Save local model
    # --------------------------------------------------------

    model_path = MODEL_DIR / f"hospital_{hospital_id}_model.keras"

    model.save(model_path)

    print(f"\nModel saved to:")
    print(model_path)

    return test_accuracy


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("AI HEALTHMATE - FEDERATED LEARNING")
    print("LOCAL HOSPITAL MODEL TRAINING")
    print("=" * 70)

    print(f"\nEpochs     : {EPOCHS}")
    print(f"Batch size : {BATCH_SIZE}")

    results = {}

    for hospital_id in HOSPITALS:

        accuracy = train_hospital(hospital_id)

        results[hospital_id] = accuracy

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n\n" + "=" * 70)
    print("LOCAL TRAINING SUMMARY")
    print("=" * 70)

    for hospital_id, accuracy in results.items():

        print(
            f"Hospital {hospital_id} "
            f"Accuracy: {accuracy * 100:.2f}%"
        )

    print("\nAll hospital models trained successfully.")


if __name__ == "__main__":
    main()