import pandas as pd
from pathlib import Path

path = Path("dataset_replacement_experiment/data/new_disease_dataset.csv")
out = Path("dataset_replacement_experiment/reports")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(path)
features = [c for c in df.columns if c != "diseases"]

# Duplicate and class summaries
duplicate_rows = int(df.duplicated().sum())
duplicate_features = int(df.duplicated(subset=features).sum())
class_counts = df["diseases"].value_counts()
feature_patterns = df.groupby(features, dropna=False).size()

# Same symptom pattern assigned to multiple diseases
pattern_labels = df.groupby(features, dropna=False)["diseases"].nunique()
conflicting_patterns = int((pattern_labels > 1).sum())

report = [
    "NEW DATASET QUALITY REPORT",
    "=" * 40,
    f"Rows: {len(df)}",
    f"Columns: {len(df.columns)}",
    f"Symptom features: {len(features)}",
    f"Unique diseases: {df['diseases'].nunique()}",
    f"Missing cells: {int(df.isna().sum().sum())}",
    f"Exact duplicate rows: {duplicate_rows}",
    f"Duplicate symptom patterns (including same-label repeats): {duplicate_features}",
    f"Unique symptom patterns: {len(feature_patterns)}",
    f"Symptom patterns associated with multiple diseases: {conflicting_patterns}",
    f"Diseases with fewer than 10 records: {int((class_counts < 10).sum())}",
    f"Diseases with fewer than 30 records: {int((class_counts < 30).sum())}",
    "",
    "10 least frequent diseases:",
    class_counts.sort_values().head(10).to_string(),
    "",
    "10 most frequent diseases:",
    class_counts.sort_values(ascending=False).head(10).to_string(),
]

text = "\n".join(report)
report_path = out / "new_dataset_quality_report.txt"
report_path.write_text(text, encoding="utf-8")

print(text)
print(f"\nReport saved to: {report_path}")
