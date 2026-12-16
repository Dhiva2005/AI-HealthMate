
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Diseases_and_Symptoms_dataset.csv"
OUT = ROOT / "results"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, low_memory=False)

    target = next(
        (c for c in df.columns if c.strip().lower() in
         ["diseases", "disease", "diagnosis", "target", "label"]),
        None
    )
    if target is None:
        raise ValueError("Disease column not found.")

    symptoms = [c for c in df.columns if c != target]
    X = df[symptoms]

    if X.isna().any().any():
        raise ValueError("Missing symptom values found.")
    if not np.isin(X.to_numpy(), [0, 1, False, True]).all():
        raise ValueError("Non-binary symptom values found.")

    matrix = X.to_numpy(dtype=np.uint8)
    keys = [row.tobytes() for row in np.packbits(matrix, axis=1)]
    work = pd.DataFrame({
        "pattern_key": keys,
        "disease": df[target].astype(str).str.strip(),
        "csv_line": np.arange(2, len(df) + 2)
    })

    # Store the symptom vector for each unique pattern.
    first_rows = {}
    ordered_keys = []
    for key, row in zip(keys, matrix):
        if key not in first_rows:
            first_rows[key] = row
            ordered_keys.append(key)

    pattern_ids = {
        key: f"PATTERN_{i:06d}"
        for i, key in enumerate(ordered_keys, start=1)
    }

    grouped = work.groupby("pattern_key", sort=False)
    result = grouped.agg(
        record_count=("disease", "size"),
        disease_count=("disease", "nunique"),
        disease_labels=(
            "disease",
            lambda s: " | ".join(sorted(set(s)))
        ),
        csv_line_numbers=(
            "csv_line",
            lambda s: ", ".join(map(str, s))
        )
    ).reset_index()

    result["pattern_id"] = result["pattern_key"].map(pattern_ids)
    result["symptom_count"] = result["pattern_key"].map(
        lambda k: int(first_rows[k].sum())
    )
    result["present_symptoms"] = result["pattern_key"].map(
        lambda k: " | ".join(
            symptoms[i] for i in np.flatnonzero(first_rows[k])
        )
    )

    columns = [
        "pattern_id", "record_count", "disease_count",
        "symptom_count", "disease_labels",
        "present_symptoms", "csv_line_numbers"
    ]

    repeated = result[result["record_count"] > 1][columns].copy()
    conflicting = result[
        (result["record_count"] > 1) &
        (result["disease_count"] > 1)
    ][columns].copy()

    repeated = repeated.sort_values(
        ["disease_count", "record_count"], ascending=False
    )
    conflicting = conflicting.sort_values(
        ["disease_count", "record_count"], ascending=False
    )

    # Separate disease-level details for each conflicting pattern.
    conflict_keys = set(
        work.groupby("pattern_key")["disease"]
        .nunique()
        .loc[lambda s: s > 1].index
    )

    details = (
        work[work["pattern_key"].isin(conflict_keys)]
        .groupby(["pattern_key", "disease"])
        .agg(
            record_count=("csv_line", "size"),
            csv_line_numbers=(
                "csv_line",
                lambda s: ", ".join(map(str, s))
            )
        )
        .reset_index()
    )

    details["pattern_id"] = details["pattern_key"].map(pattern_ids)
    details = details.drop(columns="pattern_key")
    details = details[
        ["pattern_id", "disease", "record_count", "csv_line_numbers"]
    ]

    repeated.to_csv(
        OUT / "repeated_symptom_patterns.csv", index=False
    )
    conflicting.to_csv(
        OUT / "conflicting_symptom_patterns.csv", index=False
    )
    details.to_csv(
        OUT / "conflicting_pattern_disease_details.csv", index=False
    )

    summary = f"""
AI HealthMate - Conflicting Symptom Pattern Analysis
====================================================
Dataset records: {len(df):,}
Symptom features: {len(symptoms)}
Disease classes: {df[target].nunique()}
Unique symptom patterns: {len(result):,}
Repeated symptom patterns: {len(repeated):,}
Conflicting symptom patterns: {len(conflicting):,}
Rows in conflicting patterns: {conflicting["record_count"].sum():,}

Generated files:
- repeated_symptom_patterns.csv
- conflicting_symptom_patterns.csv
- conflicting_pattern_disease_details.csv

Note:
Conflicting patterns require investigation. They do not automatically
mean that the dataset contains incorrect records. No source data
was modified.
"""

    (OUT / "conflict_analysis_summary.txt").write_text(
        summary, encoding="utf-8"
    )
    print(summary)
    print("Analysis completed successfully.")

if __name__ == "__main__":
    main()
