from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from models.local_model import create_model


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PREPARED_DATA_DIR = PROJECT_ROOT / "prepared_data"

GLOBAL_MODEL_DIR = PROJECT_ROOT / "global_models"

ROUND_MODEL_DIR = GLOBAL_MODEL_DIR / "round_models"

RESULTS_DIR = PROJECT_ROOT / "results"

GLOBAL_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ROUND_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Federated Learning Configuration
# ============================================================

HOSPITALS = [1, 2, 3]

NUM_ROUNDS = 5

LOCAL_EPOCHS = 2

BATCH_SIZE = 64


# Number of training samples for each hospital.
#
# These are the actual training sample counts produced
# during the hospital data preparation step.

TRAINING_SAMPLES = {
    1: 25623,
    2: 25623,
    3: 25624
}


# ============================================================
# Load hospital training data
# ============================================================

def load_hospital_training_data(hospital_id):
    """
    Load the training data belonging to one hospital.
    """

    X_train_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_X_train.csv"
    )

    y_train_path = (
        PREPARED_DATA_DIR
        / f"hospital_{hospital_id}_y_train.csv"
    )

    if not X_train_path.exists():
        raise FileNotFoundError(
            f"Training features not found:\n{X_train_path}"
        )

    if not y_train_path.exists():
        raise FileNotFoundError(
            f"Training labels not found:\n{y_train_path}"
        )

    X_train = pd.read_csv(X_train_path)

    y_train = pd.read_csv(
        y_train_path
    ).iloc[:, 0]

    # Convert to TensorFlow-compatible data types
    X_train = X_train.astype(
        "float32"
    )

    y_train = y_train.astype(
        "int32"
    )

    return X_train, y_train


# ============================================================
# Calculate FedAvg
# ============================================================

def federated_average(
    local_weights,
    sample_counts
):
    """
    Perform weighted Federated Averaging.

    Formula:

        Global Weight =
            Σ(Local Weight × Local Samples)
            --------------------------------
                  Total Samples
    """

    total_samples = sum(
        sample_counts
    )

    global_weights = []

    number_of_layers = len(
        local_weights[0]
    )

    for layer_index in range(
        number_of_layers
    ):

        # Start with zeros having the same
        # shape as the layer parameters.

        averaged_layer = np.zeros_like(
            local_weights[0][layer_index],
            dtype=np.float32
        )

        # Add the weighted parameters
        # from every hospital.

        for hospital_index in range(
            len(local_weights)
        ):

            hospital_weight = (
                sample_counts[hospital_index]
                / total_samples
            )

            averaged_layer += (
                hospital_weight
                * local_weights[
                    hospital_index
                ][layer_index]
            )

        global_weights.append(
            averaged_layer
        )

    return global_weights


# ============================================================
# Train one hospital locally
# ============================================================

def train_hospital(
    hospital_id,
    global_weights
):
    """
    Create a fresh local model, initialize it with
    the current global model weights, and train it
    using only that hospital's data.
    """

    print(
        f"\nHospital {hospital_id}: "
        f"loading local training data..."
    )

    X_train, y_train = (
        load_hospital_training_data(
            hospital_id
        )
    )

    print(
        f"Hospital {hospital_id}: "
        f"{len(X_train)} training samples"
    )

    # --------------------------------------------------------
    # Create a fresh copy of the common model
    # --------------------------------------------------------

    local_model = create_model()

    # --------------------------------------------------------
    # Start from the current global parameters
    # --------------------------------------------------------

    local_model.set_weights(
        global_weights
    )

    # --------------------------------------------------------
    # Local training
    # --------------------------------------------------------

    local_model.fit(
        X_train,
        y_train,
        epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    print(
        f"Hospital {hospital_id}: "
        f"local training completed."
    )

    return local_model


# ============================================================
# Save training history
# ============================================================

def save_round_history(history):
    """
    Save federated round results to CSV.
    """

    history_path = (
        RESULTS_DIR
        / "federated_round_results.csv"
    )

    dataframe = pd.DataFrame(
        history
    )

    dataframe.to_csv(
        history_path,
        index=False
    )

    return history_path


# ============================================================
# Main Federated Learning process
# ============================================================

def main():

    print("=" * 70)
    print("AI HEALTHMATE")
    print("FEDERATED LEARNING - MULTIPLE ROUNDS")
    print("=" * 70)

    print(
        f"\nNumber of hospitals : {len(HOSPITALS)}"
    )

    print(
        f"Number of rounds    : {NUM_ROUNDS}"
    )

    print(
        f"Local epochs/round  : {LOCAL_EPOCHS}"
    )

    print(
        f"Batch size          : {BATCH_SIZE}"
    )

    # --------------------------------------------------------
    # Create initial global model
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CREATING INITIAL GLOBAL MODEL")
    print("=" * 70)

    global_model = create_model()

    global_weights = (
        global_model.get_weights()
    )

    print(
        "\nInitial global model created."
    )

    print(
        f"Model parameters: "
        f"{global_model.count_params():,}"
    )

    # --------------------------------------------------------
    # Store round information
    # --------------------------------------------------------

    history = []

    # ========================================================
    # Federated rounds
    # ========================================================

    for round_number in range(
        1,
        NUM_ROUNDS + 1
    ):

        print("\n\n" + "=" * 70)
        print(
            f"FEDERATED ROUND {round_number}/{NUM_ROUNDS}"
        )
        print("=" * 70)

        # ----------------------------------------------------
        # Local training
        # ----------------------------------------------------

        local_models = []

        local_weights = []

        sample_counts = []

        print(
            "\nStarting local hospital training..."
        )

        for hospital_id in HOSPITALS:

            local_model = train_hospital(
                hospital_id,
                global_weights
            )

            local_models.append(
                local_model
            )

            local_weights.append(
                local_model.get_weights()
            )

            sample_counts.append(
                TRAINING_SAMPLES[
                    hospital_id
                ]
            )

        # ----------------------------------------------------
        # Federated Averaging
        # ----------------------------------------------------

        print(
            "\nPerforming FedAvg..."
        )

        global_weights = federated_average(
            local_weights,
            sample_counts
        )

        # ----------------------------------------------------
        # Update global model
        # ----------------------------------------------------

        global_model.set_weights(
            global_weights
        )

        print(
            "Global model updated successfully."
        )

        # ----------------------------------------------------
        # Save global model for this round
        # ----------------------------------------------------

        round_model_path = (
            ROUND_MODEL_DIR
            / f"global_model_round_{round_number}.keras"
        )

        global_model.save(
            round_model_path
        )

        print(
            f"Round {round_number} global model saved:"
        )

        print(
            round_model_path
        )

        # ----------------------------------------------------
        # Record round information
        # ----------------------------------------------------

        total_samples = sum(
            sample_counts
        )

        round_record = {
            "round": round_number,
            "hospital_1_samples": sample_counts[0],
            "hospital_2_samples": sample_counts[1],
            "hospital_3_samples": sample_counts[2],
            "total_training_samples": total_samples
        }

        history.append(
            round_record
        )

        # ----------------------------------------------------
        # Print round summary
        # ----------------------------------------------------

        print(
            "\nRound summary:"
        )

        print(
            f"Round: {round_number}"
        )

        print(
            f"Total training samples: "
            f"{total_samples}"
        )

        print(
            f"Global parameters: "
            f"{global_model.count_params():,}"
        )

    # ========================================================
    # Save final global model
    # ========================================================

    print("\n\n" + "=" * 70)
    print("SAVING FINAL GLOBAL MODEL")
    print("=" * 70)

    final_global_model_path = (
        GLOBAL_MODEL_DIR
        / "federated_global_model.keras"
    )

    global_model.save(
        final_global_model_path
    )

    print(
        f"\nFinal global model saved to:"
    )

    print(
        final_global_model_path
    )

    # --------------------------------------------------------
    # Save round history
    # --------------------------------------------------------

    history_path = save_round_history(
        history
    )

    print(
        f"\nFederated round history saved to:"
    )

    print(
        history_path
    )

    # ========================================================
    # Final summary
    # ========================================================

    print("\n" + "=" * 70)
    print("FEDERATED TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"\nCompleted rounds : {NUM_ROUNDS}"
    )

    print(
        f"Hospitals         : {len(HOSPITALS)}"
    )

    print(
        f"Local epochs      : {LOCAL_EPOCHS}"
    )

    print(
        "\nFinal global model:"
    )

    print(
        final_global_model_path
    )

    print(
        "\nFederated training completed successfully."
    )


if __name__ == "__main__":
    main()