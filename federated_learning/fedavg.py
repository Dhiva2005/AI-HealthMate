from pathlib import Path

import numpy as np
import tensorflow as tf

from models.local_model import create_model


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

LOCAL_MODEL_DIR = PROJECT_ROOT / "local_models"
GLOBAL_MODEL_DIR = PROJECT_ROOT / "global_models"

GLOBAL_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HOSPITALS = [1, 2, 3]


# Number of training samples used by each hospital.
#
# These values come from the prepared hospital datasets.
#
# Hospital 1: 25,623
# Hospital 2: 25,623
# Hospital 3: 25,624
#
# FedAvg uses these values to calculate weighted averages.

TRAINING_SAMPLES = {
    1: 25623,
    2: 25623,
    3: 25624
}


# ============================================================
# Load local model
# ============================================================

def load_local_model(hospital_id):
    """
    Load the trained local model for a hospital.
    """

    model_path = (
        LOCAL_MODEL_DIR
        / f"hospital_{hospital_id}_model.keras"
    )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Local model not found:\n{model_path}"
        )

    model = tf.keras.models.load_model(
        model_path
    )

    return model


# ============================================================
# Calculate FedAvg weights
# ============================================================

def calculate_fedavg_weights(
    local_weights,
    sample_counts
):
    """
    Calculate weighted FedAvg parameters.

    Formula:

        Global Weight =
        sum(
            Local Weight × Local Sample Count
        )
        /
        Total Sample Count
    """

    total_samples = sum(sample_counts)

    print("\n" + "=" * 70)
    print("FEDERATED AVERAGING")
    print("=" * 70)

    print("\nHospital sample counts:")

    for hospital_id, count in enumerate(
        sample_counts,
        start=1
    ):

        weight = count / total_samples

        print(
            f"Hospital {hospital_id}: "
            f"{count} samples "
            f"→ FedAvg weight: {weight:.6f}"
        )

    print(
        f"\nTotal samples: {total_samples}"
    )

    # --------------------------------------------------------
    # Initialize global weights
    # --------------------------------------------------------

    global_weights = []

    number_of_layers = len(
        local_weights[0]
    )

    # --------------------------------------------------------
    # Average every model parameter
    # --------------------------------------------------------

    for layer_index in range(
        number_of_layers
    ):

        weighted_layer = np.zeros_like(
            local_weights[0][layer_index],
            dtype=np.float32
        )

        for hospital_index in range(
            len(local_weights)
        ):

            hospital_weight = (
                sample_counts[hospital_index]
                / total_samples
            )

            weighted_layer += (
                hospital_weight
                * local_weights[hospital_index][layer_index]
            )

        global_weights.append(
            weighted_layer
        )

    return global_weights


# ============================================================
# Main FedAvg process
# ============================================================

def main():

    print("=" * 70)
    print("AI HEALTHMATE - FEDERATED AVERAGING")
    print("=" * 70)

    local_models = []
    local_weights = []
    sample_counts = []

    # --------------------------------------------------------
    # Load all hospital models
    # --------------------------------------------------------

    print("\nLoading local hospital models...")

    for hospital_id in HOSPITALS:

        print(
            f"\nLoading Hospital {hospital_id}..."
        )

        model = load_local_model(
            hospital_id
        )

        weights = model.get_weights()

        local_models.append(model)
        local_weights.append(weights)

        sample_counts.append(
            TRAINING_SAMPLES[hospital_id]
        )

        print(
            f"Hospital {hospital_id} model loaded."
        )

        print(
            f"Number of parameter arrays: "
            f"{len(weights)}"
        )

    # --------------------------------------------------------
    # Verify model compatibility
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VERIFYING MODEL COMPATIBILITY")
    print("=" * 70)

    first_model_weights = local_weights[0]

    for hospital_index in range(
        1,
        len(local_weights)
    ):

        current_weights = (
            local_weights[hospital_index]
        )

        if len(current_weights) != len(
            first_model_weights
        ):

            raise ValueError(
                "Local models have different "
                "numbers of parameter arrays."
            )

        for layer_index in range(
            len(first_model_weights)
        ):

            if (
                current_weights[layer_index].shape
                != first_model_weights[layer_index].shape
            ):

                raise ValueError(
                    "Local models have "
                    "incompatible layer shapes."
                )

    print(
        "\nAll hospital models have "
        "compatible architectures."
    )

    # --------------------------------------------------------
    # Calculate FedAvg
    # --------------------------------------------------------

    global_weights = calculate_fedavg_weights(
        local_weights,
        sample_counts
    )

    # --------------------------------------------------------
    # Create a fresh global model
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CREATING GLOBAL MODEL")
    print("=" * 70)

    global_model = create_model()

    # --------------------------------------------------------
    # Apply averaged parameters
    # --------------------------------------------------------

    global_model.set_weights(
        global_weights
    )

    print(
        "\nFedAvg parameters successfully "
        "applied to global model."
    )

    # --------------------------------------------------------
    # Save global model
    # --------------------------------------------------------

    global_model_path = (
        GLOBAL_MODEL_DIR
        / "global_model.keras"
    )

    global_model.save(
        global_model_path
    )

    print(
        f"\nGlobal model saved to:\n"
        f"{global_model_path}"
    )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    saved_global_model = (
        tf.keras.models.load_model(
            global_model_path
        )
    )

    global_weights_check = (
        saved_global_model.get_weights()
    )

    print("\n" + "=" * 70)
    print("GLOBAL MODEL VERIFICATION")
    print("=" * 70)

    print(
        f"\nNumber of parameter arrays: "
        f"{len(global_weights_check)}"
    )

    print(
        f"Global model parameters: "
        f"{saved_global_model.count_params():,}"
    )

    print(
        "\nFedAvg completed successfully."
    )

    print(
        "\nGlobal model is ready for evaluation."
    )


if __name__ == "__main__":
    main()