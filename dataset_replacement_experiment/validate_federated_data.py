import pandas as pd
import numpy as np

path = r"dataset_replacement_experiment\data\new_disease_dataset.csv"

print("Loading dataset...")
df = pd.read_csv(path, low_memory=False)

target = "diseases"
X = df.drop(columns=[target])
y = df[target]

print("\n========== DATASET SUMMARY ==========")
print("Rows:", len(df))
print("Features:", X.shape[1])
print("Disease classes:", y.nunique())
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

print("\n========== DISEASE DISTRIBUTION ==========")
counts = y.value_counts()
print("Minimum samples per disease:", counts.min())
print("Maximum samples per disease:", counts.max())
print("Average samples per disease:", round(counts.mean(), 2))
print("\nSmallest 10 classes:")
print(counts.tail(10).to_string())

print("\n========== FEATURE VALIDATION ==========")
non_binary = {}
for col in X.columns:
    values = set(X[col].dropna().unique())
    if not values.issubset({0, 1}):
        non_binary[col] = sorted(map(str, values))[:10]

print("Non-binary columns:", len(non_binary))
if non_binary:
    print(non_binary)

print("\n========== DUPLICATE FEATURE CHECK ==========")
duplicate_features = X.columns[X.T.duplicated()].tolist()
print("Identical feature columns:", duplicate_features)

print("\n========== COMPLETED ==========")
