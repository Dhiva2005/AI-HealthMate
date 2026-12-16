import os
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "xgboost_benchmark")

DATA_FILE = os.path.join(DATA_DIR, "xgboost_clean_dataset.csv")
FEATURE_FILE = os.path.join(DATA_DIR, "feature_list.json")
TRAIN_INDEX_FILE = os.path.join(DATA_DIR, "train_indices.npy")
TEST_INDEX_FILE = os.path.join(DATA_DIR, "test_indices.npy")
Y_TRAIN_FILE = os.path.join(DATA_DIR, "y_train_encoded.npy")
Y_TEST_FILE = os.path.join(DATA_DIR, "y_test_encoded.npy")

NUM_HOSPITALS = 3
ROUNDS = 5
LOCAL_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 0.001
FEDPROX_MU = 0.01
RANDOM_STATE = 42

# Each execution gets a separate folder. Existing results are preserved.
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(
    BASE_DIR, "federated_new_dataset", f"run_{RUN_ID}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# REPRODUCIBILITY AND GPU CONFIGURATION
# ============================================================

tf.keras.utils.set_random_seed(RANDOM_STATE)

try:
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
except Exception:
    pass

print("=" * 65)
print("AI HEALTHMATE - FEDERATED LEARNING EXPERIMENT")
print("=" * 65)
print("TensorFlow version:", tf.__version__)
print("Output directory:", OUTPUT_DIR)

# ============================================================
# LOAD EXISTING PREPARED DATA
# ============================================================

required_files = [
    DATA_FILE,
    FEATURE_FILE,
    TRAIN_INDEX_FILE,
    TEST_INDEX_FILE,
    Y_TRAIN_FILE,
    Y_TEST_FILE
]

for file_path in required_files:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Required file not found: {file_path}")

print("\n[1/6] Loading prepared dataset and split files...")

df = pd.read_csv(DATA_FILE)

with open(FEATURE_FILE, "r", encoding="utf-8") as file:
    feature_data = json.load(file)

def find_feature_list(obj):
    if isinstance(obj, list) and obj and all(isinstance(x, str) for x in obj):
        return obj

    if isinstance(obj, dict):
        for key in ("features", "feature_names", "symptoms", "columns"):
            value = obj.get(key)
            if isinstance(value, list) and value and all(
                isinstance(x, str) for x in value
            ):
                return value

        for value in obj.values():
            result = find_feature_list(value)
            if result:
                return result

    return None

features = find_feature_list(feature_data)

if features is None:
    raise ValueError(
        "Could not identify the feature list in feature_list.json. "
        "Please check its structure."
    )

missing_features = [f for f in features if f not in df.columns]
if missing_features:
    raise ValueError(f"Features missing from dataset: {missing_features[:10]}")

X = df[features].to_numpy(dtype=np.float32)

train_idx = np.load(TRAIN_INDEX_FILE)
test_idx = np.load(TEST_INDEX_FILE)
y_train = np.load(Y_TRAIN_FILE).astype(np.int32)
y_test = np.load(Y_TEST_FILE).astype(np.int32)

if len(X) != len(train_idx) + len(test_idx):
    raise ValueError("Dataset size does not match the saved train/test indices.")

X_train = X[train_idx]
X_test = X[test_idx]

if len(X_train) != len(y_train):
    raise ValueError("Training feature and label counts do not match.")

if len(X_test) != len(y_test):
    raise ValueError("Testing feature and label counts do not match.")

NUM_CLASSES = int(max(y_train.max(), y_test.max())) + 1

print("Total records:", len(X))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of symptoms:", X_train.shape[1])
print("Number of disease classes:", NUM_CLASSES)

# ============================================================
# CREATE THREE DISJOINT STRATIFIED HOSPITAL PARTITIONS
# ============================================================

print("\n[2/6] Creating three simulated hospital partitions...")

skf = StratifiedKFold(
    n_splits=NUM_HOSPITALS,
    shuffle=True,
    random_state=RANDOM_STATE
)

hospital_indices = []

for _, hospital_idx in skf.split(np.zeros(len(y_train)), y_train):
    hospital_indices.append(hospital_idx)

combined_indices = np.concatenate(hospital_indices)

if len(np.unique(combined_indices)) != len(y_train):
    raise ValueError("Hospital partitions overlap or contain duplicate records.")

if len(combined_indices) != len(y_train):
    raise ValueError("Some training records were not assigned to a hospital.")

for i, indices in enumerate(hospital_indices):
    print(
        f"Hospital {i + 1}: {len(indices)} records | "
        f"{len(np.unique(y_train[indices]))} disease classes"
    )

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


# Create one common initialization for both algorithms.
tf.keras.utils.set_random_seed(RANDOM_STATE)
initial_model = build_model()
initial_weights = initial_model.get_weights()

loss_function = tf.keras.losses.SparseCategoricalCrossentropy()

# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, method, round_number):
    predictions = model.predict(X_test, batch_size=1024, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    metrics = {
        "method": method,
        "round": round_number,
        "accuracy": accuracy_score(y_test, predicted_labels),
        "macro_precision": precision_score(
            y_test, predicted_labels, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_test, predicted_labels, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_test, predicted_labels, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_test, predicted_labels, average="weighted", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predicted_labels
        )
    }

    print(
        f"{method} | Round {round_number} | "
        f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
        f"Macro F1: {metrics['macro_f1']:.4f} | "
        f"Weighted F1: {metrics['weighted_f1']:.4f}"
    )

    return metrics


# ============================================================
# FEDAVG LOCAL TRAINING
# ============================================================

def train_fedavg_client(global_weights, client_X, client_y):
    local_model = build_model()
    local_model.set_weights(global_weights)

    local_model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=loss_function,
        metrics=["accuracy"]
    )

    local_model.fit(
        client_X,
        client_y,
        epochs=LOCAL_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=0
    )

    return local_model.get_weights()


def aggregate_weights(client_weights, client_sizes):
    total_samples = float(sum(client_sizes))
    aggregated = []

    for layer_weights in zip(*client_weights):
        weighted_layer = np.zeros_like(layer_weights[0])

        for weights, sample_count in zip(layer_weights, client_sizes):
            weighted_layer += weights * (sample_count / total_samples)

        aggregated.append(weighted_layer)

    return aggregated


def run_fedavg():
    print("\n" + "=" * 65)
    print("STARTING FEDAVG")
    print("=" * 65)

    global_model = build_model()
    global_model.set_weights(initial_weights)

    history = []

    for round_number in range(1, ROUNDS + 1):
        start_time = time.time()
        print(f"\nFedAvg - Communication Round {round_number}/{ROUNDS}")

        client_weights = []
        client_sizes = []

        for client_number, indices in enumerate(hospital_indices, start=1):
            print(f"  Training Hospital {client_number}...")

            local_weights = train_fedavg_client(
                global_model.get_weights(),
                X_train[indices],
                y_train[indices]
            )

            client_weights.append(local_weights)
            client_sizes.append(len(indices))

        new_global_weights = aggregate_weights(
            client_weights, client_sizes
        )
        global_model.set_weights(new_global_weights)

        metrics = evaluate_model(
            global_model, "FedAvg", round_number
        )
        metrics["round_time_seconds"] = time.time() - start_time
        history.append(metrics)

    global_model.save(
        os.path.join(OUTPUT_DIR, "fedavg_global_model.keras")
    )

    return global_model, history


# ============================================================
# FEDPROX LOCAL TRAINING
# ============================================================

def train_fedprox_client(global_weights, client_X, client_y):
    local_model = build_model()
    local_model.set_weights(global_weights)

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    global_trainable_weights = [
        tf.convert_to_tensor(w)
        for w in global_weights
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (client_X, client_y)
    )

    dataset = dataset.shuffle(
        buffer_size=min(len(client_y), 10000),
        seed=RANDOM_STATE,
        reshuffle_each_iteration=True
    ).batch(BATCH_SIZE)

    for epoch in range(LOCAL_EPOCHS):
        for batch_X, batch_y in dataset:
            with tf.GradientTape() as tape:
                predictions = local_model(batch_X, training=True)

                classification_loss = loss_function(
                    batch_y, predictions
                )

                proximal_term = tf.add_n([
                    tf.reduce_sum(
                        tf.square(current_weight - global_weight)
                    )
                    for current_weight, global_weight in zip(
                        local_model.trainable_variables,
                        global_trainable_weights
                    )
                ])

                total_loss = (
                    classification_loss
                    + (FEDPROX_MU / 2.0) * proximal_term
                )

            gradients = tape.gradient(
                total_loss,
                local_model.trainable_variables
            )

            optimizer.apply_gradients(
                zip(gradients, local_model.trainable_variables)
            )

    return local_model.get_weights()


def run_fedprox():
    print("\n" + "=" * 65)
    print("STARTING FEDPROX")
    print("=" * 65)
    print("FedProx mu:", FEDPROX_MU)

    global_model = build_model()
    global_model.set_weights(initial_weights)

    history = []

    for round_number in range(1, ROUNDS + 1):
        start_time = time.time()
        print(f"\nFedProx - Communication Round {round_number}/{ROUNDS}")

        client_weights = []
        client_sizes = []

        for client_number, indices in enumerate(hospital_indices, start=1):
            print(f"  Training Hospital {client_number}...")

            local_weights = train_fedprox_client(
                global_model.get_weights(),
                X_train[indices],
                y_train[indices]
            )

            client_weights.append(local_weights)
            client_sizes.append(len(indices))

        new_global_weights = aggregate_weights(
            client_weights, client_sizes
        )
        global_model.set_weights(new_global_weights)

        metrics = evaluate_model(
            global_model, "FedProx", round_number
        )
        metrics["round_time_seconds"] = time.time() - start_time
        history.append(metrics)

    global_model.save(
        os.path.join(OUTPUT_DIR, "fedprox_global_model.keras")
    )

    return global_model, history


# ============================================================
# RUN EXPERIMENTS AND SAVE RESULTS
# ============================================================

print("\n[3/6] Starting FedAvg experiment...")
fedavg_model, fedavg_history = run_fedavg()

print("\n[4/6] Starting FedProx experiment...")
fedprox_model, fedprox_history = run_fedprox()

print("\n[5/6] Saving experiment results...")

all_results = fedavg_history + fedprox_history
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "round_wise_metrics.csv"),
    index=False
)

final_results = results_df[
    results_df["round"] == ROUNDS
].copy()

final_results.to_csv(
    os.path.join(OUTPUT_DIR, "final_comparison.csv"),
    index=False
)

configuration = {
    "dataset": "xgboost_clean_dataset.csv",
    "total_records": int(len(X)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "features": int(X_train.shape[1]),
    "disease_classes": NUM_CLASSES,
    "hospital_count": NUM_HOSPITALS,
    "communication_rounds": ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "fedprox_mu": FEDPROX_MU,
    "random_state": RANDOM_STATE,
    "model_architecture": [
        "Dense(256, relu)",
        "Dropout(0.30)",
        "Dense(128, relu)",
        "Dropout(0.20)",
        f"Dense({NUM_CLASSES}, softmax)"
    ]
}

with open(
    os.path.join(OUTPUT_DIR, "experiment_configuration.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(configuration, file, indent=4)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n[6/6] EXPERIMENT COMPLETED")
print("=" * 65)
print("FINAL COMPARISON - LAST COMMUNICATION ROUND")
print("=" * 65)

for _, row in final_results.iterrows():
    print(f"\n{row['method']}")
    print(f"Accuracy          : {row['accuracy'] * 100:.2f}%")
    print(f"Macro Precision   : {row['macro_precision']:.4f}")
    print(f"Macro Recall      : {row['macro_recall']:.4f}")
    print(f"Macro F1-score    : {row['macro_f1']:.4f}")
    print(f"Weighted F1-score : {row['weighted_f1']:.4f}")
    print(f"Balanced Accuracy : {row['balanced_accuracy']:.4f}")

print("\nAll outputs saved in:")
print(OUTPUT_DIR)

print("\nSaved files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nFederated learning experiments finished successfully.")
