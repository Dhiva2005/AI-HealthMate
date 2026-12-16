import os
import json
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "fair_federated_data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

NUM_HOSPITALS = 3
ROUNDS = 5
LOCAL_EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MU = 0.01
NUM_FEATURES = 230
NUM_CLASSES = 100
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================
# LOAD FAIR FEDERATED DATA
# ============================================================

print("\n" + "=" * 65)
print("             FEDPROX FEDERATED LEARNING")
print("=" * 65)

hospital_data = []
test_features = []
test_labels = []

for hospital_id in range(1, NUM_HOSPITALS + 1):

    prefix = f"hospital_{hospital_id}"

    X_train = pd.read_csv(
        os.path.join(DATA_DIR, f"{prefix}_X_train.csv")
    ).to_numpy(dtype=np.float32)

    y_train = pd.read_csv(
        os.path.join(DATA_DIR, f"{prefix}_y_train.csv")
    ).iloc[:, 0].to_numpy(dtype=np.int64)

    X_test = pd.read_csv(
        os.path.join(DATA_DIR, f"{prefix}_X_test.csv")
    ).to_numpy(dtype=np.float32)

    y_test = pd.read_csv(
        os.path.join(DATA_DIR, f"{prefix}_y_test.csv")
    ).iloc[:, 0].to_numpy(dtype=np.int64)

    if X_train.shape[1] != NUM_FEATURES:
        raise ValueError(f"{prefix}: Expected {NUM_FEATURES} features, got {X_train.shape[1]}")

    if X_test.shape[1] != NUM_FEATURES:
        raise ValueError(f"{prefix}: Test feature count mismatch")

    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError(f"{prefix}: Feature/label count mismatch")

    if y_train.min() < 0 or y_train.max() >= NUM_CLASSES:
        raise ValueError(f"{prefix}: Training labels are outside 0-{NUM_CLASSES - 1}")

    hospital_data.append({
        "X": X_train,
        "y": y_train,
        "samples": len(y_train)
    })

    test_features.append(X_test)
    test_labels.append(y_test)

    print(
        f"Hospital {hospital_id}: "
        f"Train={len(X_train):,} | Test={len(X_test):,}"
    )

X_test_all = np.concatenate(test_features, axis=0)
y_test_all = np.concatenate(test_labels, axis=0)

print("\nTotal training samples:",
      f"{sum(h['samples'] for h in hospital_data):,}")
print("Total held-out test samples:", f"{len(y_test_all):,}")
print("Input features:", NUM_FEATURES)
print("Disease classes:", NUM_CLASSES)

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def create_model():

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_FEATURES,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


global_model = create_model()

# ============================================================
# FEDPROX LOCAL TRAINING
# ============================================================

def train_batch(model, optimizer, X_batch, y_batch, global_weights):

    with tf.GradientTape() as tape:

        predictions = model(X_batch, training=True)

        classification_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                y_batch, predictions
            )
        )

        proximal_loss = tf.constant(0.0, dtype=tf.float32)

        for local_weight, global_weight in zip(
            model.trainable_variables, global_weights
        ):
            proximal_loss += tf.reduce_sum(
                tf.square(local_weight - global_weight)
            )

        proximal_loss = (MU / 2.0) * proximal_loss

        total_loss = classification_loss + proximal_loss

    gradients = tape.gradient(
        total_loss, model.trainable_variables
    )

    optimizer.apply_gradients(
        zip(gradients, model.trainable_variables)
    )

    return classification_loss, proximal_loss, total_loss


# ============================================================
# WEIGHTED FEDERATED AGGREGATION
# ============================================================

def aggregate_weights(local_weights, sample_counts):

    total_samples = sum(sample_counts)

    aggregated = []

    for weight_index in range(len(local_weights[0])):

        weighted_sum = np.zeros_like(
            local_weights[0][weight_index],
            dtype=np.float64
        )

        for hospital_index in range(NUM_HOSPITALS):

            weight = (
                sample_counts[hospital_index] / total_samples
            )

            weighted_sum += (
                weight * local_weights[hospital_index][weight_index]
            )

        aggregated.append(weighted_sum.astype(
            local_weights[0][weight_index].dtype
        ))

    return aggregated


# ============================================================
# TRAINING
# ============================================================

print("\nStarting FedProx training...")
print(f"Rounds: {ROUNDS} | Hospitals: {NUM_HOSPITALS}")
print(f"Local epochs: {LOCAL_EPOCHS} | Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE} | Mu: {MU}")

total_steps = ROUNDS * NUM_HOSPITALS * LOCAL_EPOCHS
completed_steps = 0

training_start = time.time()
round_results = []

sample_counts = [h["samples"] for h in hospital_data]

for round_number in range(1, ROUNDS + 1):

    print("\n" + "=" * 65)
    print(f"                    ROUND {round_number}/{ROUNDS}")
    print("=" * 65)

    global_weights = global_model.get_weights()

    global_trainable_weights = [
        tf.convert_to_tensor(weight, dtype=tf.float32)
        for weight in global_weights
    ]

    local_weights_all = []

    for hospital_index, hospital in enumerate(hospital_data):

        hospital_number = hospital_index + 1

        print(f"\nHospital {hospital_number}/{NUM_HOSPITALS} training...")

        local_model = create_model()
        local_model.set_weights(global_weights)

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        )

        dataset = tf.data.Dataset.from_tensor_slices(
            (hospital["X"], hospital["y"])
        )

        dataset = dataset.shuffle(
            buffer_size=len(hospital["y"]),
            seed=SEED + round_number * 10 + hospital_number,
            reshuffle_each_iteration=True
        ).batch(BATCH_SIZE)

        for epoch in range(1, LOCAL_EPOCHS + 1):

            epoch_start = time.time()
            loss_values = []

            for X_batch, y_batch in dataset:

                ce_loss, prox_loss, total_loss = train_batch(
                    local_model,
                    optimizer,
                    X_batch,
                    y_batch,
                    global_trainable_weights
                )

                loss_values.append(float(ce_loss.numpy()))

            completed_steps += 1

            elapsed = time.time() - training_start
            progress = completed_steps / total_steps
            remaining = (
                elapsed / progress - elapsed
                if progress > 0 else 0
            )

            epoch_time = time.time() - epoch_start

            print(
                f"Round {round_number}/{ROUNDS} | "
                f"Hospital {hospital_number}/{NUM_HOSPITALS} | "
                f"Epoch {epoch}/{LOCAL_EPOCHS} | "
                f"Progress: {progress * 100:.1f}% | "
                f"Loss: {np.mean(loss_values):.5f} | "
                f"Epoch time: {epoch_time:.1f}s | "
                f"Elapsed: {elapsed/60:.1f} min | "
                f"ETA: {remaining/60:.1f} min",
                flush=True
            )

        local_weights_all.append(local_model.get_weights())

        del local_model
        tf.keras.backend.clear_session()

    # Server-side weighted aggregation
    aggregated_weights = aggregate_weights(
        local_weights_all,
        sample_counts
    )

    global_model.set_weights(aggregated_weights)

    # Evaluate global model on held-out test data
    predictions = global_model.predict(
        X_test_all,
        batch_size=512,
        verbose=0
    )

    predicted_labels = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_test_all, predicted_labels)
    macro_precision = precision_score(
        y_test_all, predicted_labels,
        average="macro", zero_division=0
    )
    macro_recall = recall_score(
        y_test_all, predicted_labels,
        average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test_all, predicted_labels,
        average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_test_all, predicted_labels,
        average="weighted", zero_division=0
    )

    round_result = {
        "round": round_number,
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1)
    }

    round_results.append(round_result)

    round_model_path = os.path.join(
        MODEL_DIR, f"fedprox_round_{round_number}.keras"
    )

    global_model.save(round_model_path)

    print("\nROUND RESULTS")
    print(f"Accuracy:       {accuracy * 100:.2f}%")
    print(f"Macro F1:       {macro_f1:.4f}")
    print(f"Weighted F1:    {weighted_f1:.4f}")
    print(f"Model saved:    {round_model_path}")

# ============================================================
# FINAL EVALUATION AND SAVING
# ============================================================

final_predictions = global_model.predict(
    X_test_all,
    batch_size=512,
    verbose=0
)

final_labels = np.argmax(final_predictions, axis=1)

final_accuracy = accuracy_score(y_test_all, final_labels)
final_macro_f1 = f1_score(
    y_test_all, final_labels,
    average="macro", zero_division=0
)
final_weighted_f1 = f1_score(
    y_test_all, final_labels,
    average="weighted", zero_division=0
)

final_model_path = os.path.join(
    MODEL_DIR, "fedprox_global_model.keras"
)

global_model.save(final_model_path)

pd.DataFrame(round_results).to_csv(
    os.path.join(RESULT_DIR, "fedprox_round_metrics.csv"),
    index=False
)

report = classification_report(
    y_test_all,
    final_labels,
    output_dict=True,
    zero_division=0
)

with open(
    os.path.join(RESULT_DIR, "fedprox_classification_report.json"),
    "w"
) as file:
    json.dump(report, file, indent=4)

configuration = {
    "algorithm": "FedProx",
    "hospitals": NUM_HOSPITALS,
    "rounds": ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "mu": MU,
    "features": NUM_FEATURES,
    "classes": NUM_CLASSES,
    "training_samples": int(sum(sample_counts)),
    "test_samples": int(len(y_test_all)),
    "final_accuracy": float(final_accuracy),
    "macro_f1": float(final_macro_f1),
    "weighted_f1": float(final_weighted_f1),
    "elapsed_seconds": float(time.time() - training_start)
}

with open(
    os.path.join(RESULT_DIR, "fedprox_final_metrics.json"),
    "w"
) as file:
    json.dump(configuration, file, indent=4)

total_time = time.time() - training_start

print("\n" + "=" * 65)
print("                 FEDPROX COMPLETED")
print("=" * 65)

print(f"Final Accuracy:       {final_accuracy * 100:.2f}%")
print(f"Final Macro F1:        {final_macro_f1:.4f}")
print(f"Final Weighted F1:     {final_weighted_f1:.4f}")
print(f"Total Training Time:   {total_time / 60:.2f} minutes")
print(f"Final Model:           {final_model_path}")
print(f"Results Folder:        {RESULT_DIR}")
print("=" * 65)

