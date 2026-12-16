
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Diseases_and_Symptoms_dataset.csv"
OUT = ROOT / "results"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA, low_memory=False)

    target = next(
        (
            c for c in df.columns
            if c.strip().lower() in
            ["diseases", "disease", "diagnosis", "target", "label"]
        ),
        None
    )

    if target is None:
        raise ValueError("Disease column not found.")

    symptoms = [c for c in df.columns if c != target]

    # Convert each symptom row to a compact, consistent pattern key.
    X = df[symptoms].to_numpy(dtype=np.uint8)
    pattern_keys = [
        row.tobytes()
        for row in np.packbits(X, axis=1)
    ]

    work = pd.DataFrame({
        "pattern": pattern_keys,
        "disease": df[target].astype(str).str.strip()
    })

    # Count the records and distinct disease labels per pattern.
    pattern_stats = (
        work.groupby("pattern")
        .agg(
            record_count=("disease", "size"),
            disease_count=("disease", "nunique")
        )
        .reset_index()
    )

    # Attach per-pattern disease frequencies.
    label_counts = (
        work.groupby(["pattern", "disease"])
        .size()
        .rename("label_count")
        .reset_index()
    )

    label_counts = label_counts.merge(
        pattern_stats,
        on="pattern",
        how="left"
    )

    label_counts["label_percentage"] = (
        label_counts["label_count"] /
        label_counts["record_count"] * 100
    ).round(2)

    # Save disease-label counts for each ambiguous pattern.
    conflicting_keys = set(
        pattern_stats.loc[
            pattern_stats["disease_count"] > 1, "pattern"
        ]
    )

    details = label_counts[
        label_counts["pattern"].isin(conflicting_keys)
    ].copy()

    details.to_csv(
        OUT / "conflict_label_frequencies.csv",
        index=False
    )

    # Count which disease pairs most frequently share patterns.
    pair_rows = []

    for pattern, group in details.groupby("pattern", sort=False):
        labels = group["disease"].tolist()
        counts = dict(zip(group["disease"], group["label_count"]))

        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = sorted([labels[i], labels[j]])

                pair_rows.append({
                    "disease_1": a,
                    "disease_2": b,
                    "shared_pattern_count": 1,
                    "records_for_disease_1": counts[a],
                    "records_for_disease_2": counts[b]
                })

    if pair_rows:
        pairs = pd.DataFrame(pair_rows)

        pairs = (
            pairs.groupby(["disease_1", "disease_2"])
            .agg(
                shared_pattern_count=("shared_pattern_count", "sum"),
                records_for_disease_1=("records_for_disease_1", "sum"),
                records_for_disease_2=("records_for_disease_2", "sum")
            )
            .reset_index()
            .sort_values(
                "shared_pattern_count",
                ascending=False
            )
        )
    else:
        pairs = pd.DataFrame(columns=[
            "disease_1", "disease_2", "shared_pattern_count",
            "records_for_disease_1", "records_for_disease_2"
        ])

    pairs.to_csv(
        OUT / "most_common_conflicting_disease_pairs.csv",
        index=False
    )

    # Summarize how many conflicting patterns involve different numbers
    # of disease labels.
    conflict_stats = pattern_stats[
        pattern_stats["disease_count"] > 1
    ]

    distribution = (
        conflict_stats["disease_count"]
        .value_counts()
        .sort_index()
        .rename_axis("number_of_disease_labels")
        .reset_index(name="number_of_patterns")
    )

    distribution.to_csv(
        OUT / "conflict_label_count_distribution.csv",
        index=False
    )

    summary = f"""
AI HealthMate - Conflict Impact Analysis
========================================
Total dataset records: {len(df):,}
Unique symptom patterns: {len(pattern_stats):,}
Conflicting patterns: {len(conflict_stats):,}
Patterns with exactly 2 disease labels:
{int((conflict_stats["disease_count"] == 2).sum()):,}
Patterns with 3 or more disease labels:
{int((conflict_stats["disease_count"] >= 3).sum()):,}

Generated reports:
- conflict_label_frequencies.csv
- most_common_conflicting_disease_pairs.csv
- conflict_label_count_distribution.csv

This analysis identifies ambiguity in the dataset. It does not
determine which disease label is correct. No source data was modified.
"""

    (OUT / "conflict_impact_summary.txt").write_text(
        summary, encoding="utf-8"
    )

    print(summary)
    print("Top 10 disease pairs sharing symptom patterns:")
    print(pairs.head(10).to_string(index=False))
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
