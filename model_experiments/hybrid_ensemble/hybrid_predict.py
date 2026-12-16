
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "model_experiments"

DNN_DIR = MODEL_DIR / "dnn"
MLP_DIR = MODEL_DIR / "neural_network"

DNN_MODEL_PATH = DNN_DIR / "dnn_model.keras"
DNN_ENCODER_PATH = DNN_DIR / "label_encoder.joblib"

MLP_MODEL_PATH = MLP_DIR / "neural_network.joblib"
MLP_ENCODER_PATH = MLP_DIR / "label_encoder.joblib"

LABEL_MAPPING_PATH = DATA_DIR / "label_mapping.csv"
X_TEST_PATH = DATA_DIR / "X_test.csv"


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

def load_models():
    required_files = [
        DNN_MODEL_PATH,
        DNN_ENCODER_PATH,
        MLP_MODEL_PATH,
        MLP_ENCODER_PATH,
        LABEL_MAPPING_PATH,
        X_TEST_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    dnn_model = tf.keras.models.load_model(
        DNN_MODEL_PATH,
        compile=False,
    )

    dnn_encoder = joblib.load(DNN_ENCODER_PATH)
    mlp_model = joblib.load(MLP_MODEL_PATH)
    mlp_encoder = joblib.load(MLP_ENCODER_PATH)

    mapping_df = pd.read_csv(LABEL_MAPPING_PATH)

    required_columns = {"encoded_label", "disease"}

    if not required_columns.issubset(mapping_df.columns):
        raise ValueError(
            "label_mapping.csv must contain "
            "'encoded_label' and 'disease'."
        )

    disease_names = {
        int(row["encoded_label"]): str(row["disease"])
        for _, row in mapping_df.iterrows()
    }

    return (
        dnn_model,
        dnn_encoder,
        mlp_model,
        mlp_encoder,
        disease_names,
    )


# --------------------------------------------------
# LOAD TEST SAMPLE
# --------------------------------------------------

def load_test_sample():
    X_test = pd.read_csv(X_TEST_PATH)

    if X_test.empty:
        raise ValueError("X_test.csv contains no samples.")

    sample = X_test.iloc[[0]].copy()

    sample = sample.apply(
        pd.to_numeric,
        errors="raise",
    ).astype(np.float32)

    if sample.shape[1] != 230:
        raise ValueError(
            f"Expected 230 features, found {sample.shape[1]}."
        )

    print(f"Input features: {sample.shape[1]}")

    return sample


# --------------------------------------------------
# ALIGN CLASS PROBABILITIES
# --------------------------------------------------

def align_probabilities(
    probabilities,
    source_encoder,
    target_classes,
):
    source_classes = list(source_encoder.classes_)
    target_classes = list(target_classes)

    if probabilities.shape[1] != len(source_classes):
        raise ValueError(
            "Prediction output columns do not match "
            "the model's label encoder."
        )

    source_indices = {
        label: index
        for index, label in enumerate(source_classes)
    }

    aligned = np.zeros(
        (probabilities.shape[0], len(target_classes)),
        dtype=np.float64,
    )

    for target_index, label in enumerate(target_classes):
        if label in source_indices:
            aligned[:, target_index] = probabilities[
                :, source_indices[label]
            ]

    return aligned


# --------------------------------------------------
# CONVERT ENCODED LABEL TO DISEASE NAME
# --------------------------------------------------

def get_disease_name(encoded_label, disease_names):
    try:
        label_id = int(encoded_label)
    except (ValueError, TypeError):
        return str(encoded_label)

    return disease_names.get(
        label_id,
        str(encoded_label),
    )


# --------------------------------------------------
# HYBRID PREDICTION
# --------------------------------------------------

def main():
    print("\nAI HealthMate - DNN + MLP Hybrid Prediction")
    print("-" * 55)

    (
        dnn_model,
        dnn_encoder,
        mlp_model,
        mlp_encoder,
        disease_names,
    ) = load_models()

    sample = load_test_sample()

    # The MLP was trained with feature names such as
    # symptom_0, symptom_1, ..., symptom_229.
    mlp_sample = sample.copy()
    mlp_sample.columns = [
        f"symptom_{i}" for i in range(mlp_sample.shape[1])
    ]

    # The DNN receives the same feature values in the
    # original column order as the processed test data.
    dnn_sample = sample.to_numpy(dtype=np.float32)

    print("Running MLP prediction...")
    mlp_probabilities = mlp_model.predict_proba(mlp_sample)

    print("Running DNN prediction...")
    dnn_probabilities = dnn_model.predict(
        dnn_sample,
        verbose=0,
    )

    # Ensure both models use the same class ordering.
    mlp_aligned = align_probabilities(
        mlp_probabilities,
        mlp_encoder,
        dnn_encoder.classes_,
    )

    if dnn_probabilities.shape != mlp_aligned.shape:
        raise ValueError(
            "DNN and MLP output shapes do not match. "
            f"DNN: {dnn_probabilities.shape}; "
            f"MLP: {mlp_aligned.shape}"
        )

    # Equal-weight soft voting.
    hybrid_probabilities = (
        0.5 * dnn_probabilities
        + 0.5 * mlp_aligned
    )

    scores = hybrid_probabilities[0]
    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop 3 predicted diseases:\n")

    for rank, index in enumerate(top_indices, start=1):
        encoded_label = dnn_encoder.classes_[index]

        disease = get_disease_name(
            encoded_label,
            disease_names,
        )

        score_percent = float(scores[index]) * 100

        print(
            f"{rank}. {disease.title()} "
            f"- Model score: {score_percent:.2f}%"
        )

    print("\nNote:")
    print(
        "Model scores are not clinically calibrated "
        "probabilities or medical diagnoses."
    )


if __name__ == "__main__":
    main()
