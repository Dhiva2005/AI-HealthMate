from pathlib import Path
import pandas as pd

path = Path("data/new_disease_dataset.csv")

print("Loading new disease dataset...")
df = pd.read_csv(path)

print("\nDATASET CHECK")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Disease classes:", df["diseases"].nunique())
print("Missing values:", df.isna().sum().sum())

X = df.drop(columns=["diseases"])
y = df["diseases"]

print("\nREADY FOR MODEL TESTING")
print("Symptom features:", X.shape[1])
print("Target labels:", y.shape[0])
print("Dataset loaded successfully!")
