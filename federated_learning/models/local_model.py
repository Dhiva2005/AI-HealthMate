import tensorflow as tf


# ============================================================
# Federated Learning Neural Network
# ============================================================
# Input:
#   230 symptom features
#
# Output:
#   100 disease classes
#
# Every simulated hospital will use exactly this
# same model architecture.
# ============================================================


INPUT_FEATURES = 230
NUM_CLASSES = 100


def create_model():
    """
    Create and return the common neural network
    used by all hospitals in the federated learning system.
    """

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(INPUT_FEATURES,)),

        # First hidden layer
        tf.keras.layers.Dense(128, activation="relu"),

        # Helps reduce overfitting
        tf.keras.layers.Dropout(0.2),

        # Second hidden layer
        tf.keras.layers.Dense(64, activation="relu"),

        # Output layer
        # 100 disease classes
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    print("=" * 60)
    print("Testing Federated Learning Model")
    print("=" * 60)

    model = create_model()

    print("\nModel created successfully.\n")

    model.summary()

    print("\n" + "=" * 60)
    print("Model Configuration")
    print("=" * 60)

    print(f"Input features : {INPUT_FEATURES}")
    print(f"Output classes : {NUM_CLASSES}")
    print("Optimizer      : Adam")
    print("Learning rate  : 0.001")
    print("Loss function  : sparse_categorical_crossentropy")

    print("\nModel test completed successfully.")