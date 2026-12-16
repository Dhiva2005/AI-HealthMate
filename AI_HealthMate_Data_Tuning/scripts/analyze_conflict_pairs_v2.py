
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Diseases_and_Symptoms_dataset.csv"
OUT = ROOT / "results"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA, low_memory=False)

    target = next(
        (
            col for col in df.columns
            if col.strip().lower() in
            ["diseases", "disease", "diagnosis", "target", "label"]
        ),
        None
    )

    if target is None:
        raise ValueError("Disease column not found.")

    symptom_cols = [c for c in df.columns if c != target]
    X = df[symptom_cols]

    if X.isna().any().any():
        raise ValueError("Missing symptom values found.")

    values = X.to_numpy()
    if not np.isin(values, [0, 1, False, True]).all():
        raise ValueError("Symptom columns must contain only 0 and 1.")

    # Create one key per complete symptom pattern.
    packed = np.packbits(values.astype(np.uint8), axis=1)
    keys = [row.tobytes() for row in packed]

    work = pd.DataFrame({
        "pattern": keys,
        "disease": df[target].astype(str).str.strip()
    })

    # Collect the distinct labels for each repeated pattern.
    grouped = work.groupby("pattern", sort=False)["disease"]
    label_groups = grouped.agg(
        lambda s: sorted(set(s))
    )

    record_counts = grouped.size()

    conflicting = label_groups[
        (label_groups.map(len) > 1)
        & (record_counts > 1)
    ]

    pair_pattern_counts = Counter()
    pair_record_counts = defaultdict(lambda: [0, 0])

    # Count each disease pair once per conflicting symptom pattern.
    for pattern, labels in conflicting.items():
        label_frequency = (
            work.loc[work["pattern"] == pattern, "disease"]
            .value_counts()
            .to_dict()
        )

        for disease_a, disease_b in combinations(labels, 2):
            pair = (disease_a, disease_b)
            pair_pattern_counts[pair] += 1

            pair_record_counts[pair][0] += label_frequency[disease_a]
            pair_record_counts[pair][1] += label_frequency[disease_b]

    rows = []
    for pair, pattern_count in pair_pattern_counts.items():
        disease_a, disease_b = pair
        rows.append({
            "disease_1": disease_a,
            "disease_2": disease_b,
            "shared_pattern_count": pattern_count,
            "records_for_disease_1": pair_record_counts[pair][0],
            "records_for_disease_2": pair_record_counts[pair][1]
        })

    result = pd.DataFrame(rows)

    if result.empty:
        print("No conflicting disease pairs were found.")
        return

    result = result.sort_values(
        ["shared_pattern_count", "disease_1", "disease_2"],
        ascending=[False, True, True]
    )

    output_file = OUT / "most_common_conflicting_disease_pairs_v2.csv"
    result.to_csv(output_file, index=False)

    summary_file = OUT / "conflict_pairs_v2_summary.txt"

    summary = f"""
AI HealthMate - Corrected Conflicting Disease Pair Analysis
===========================================================
Total records: {len(df):,}
Unique symptom patterns: {len(label_groups):,}
Conflicting patterns: {len(conflicting):,}
Distinct disease pairs found: {len(result):,}

Top 20 disease pairs:
{result.head(20).to_string(index=False)}

Output:
{output_file}

The report measures shared symptom patterns, not clinical equivalence.
The original dataset was not modified.
"""

    summary_file.write_text(summary, encoding="utf-8")

    print(summary)
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
