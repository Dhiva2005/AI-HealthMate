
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
    X_df = df[symptoms]

    if X_df.isna().any().any():
        raise ValueError("Missing symptom values found.")

    X = X_df.to_numpy(dtype=np.float64)
    if not np.isin(X, [0, 1]).all():
        raise ValueError("Symptom features must contain only 0 and 1.")

    y = df[target].astype(str).str.strip()
    if y.eq("").any():
        raise ValueError("Blank disease labels found.")

    # 1. Disease distribution.
    counts = y.value_counts()
    distribution = pd.DataFrame({
        "disease": counts.index,
        "record_count": counts.values
    })

    distribution["percentage"] = (
        distribution["record_count"] / len(df) * 100
    ).round(4)

    mean_count = counts.mean()
    distribution["relative_to_mean"] = (
        distribution["record_count"] / mean_count
    ).round(4)

    distribution["rank"] = np.arange(1, len(distribution) + 1)

    distribution["imbalance_group"] = np.select(
        [
            distribution["record_count"] < mean_count * 0.5,
            distribution["record_count"] > mean_count * 1.5
        ],
        ["below_half_mean", "above_1_5x_mean"],
        default="near_mean"
    )

    distribution.to_csv(
        OUT / "disease_distribution.csv", index=False
    )

    # 2. Average presence rate of each symptom per disease.
    profile_data = X_df.copy()
    profile_data[target] = y.to_numpy()

    profiles = profile_data.groupby(target, sort=True)[symptoms].mean()
    profiles.index.name = "disease"

    profiles.to_csv(
        OUT / "disease_symptom_prevalence_profiles.csv",
        float_format="%.6f"
    )

    # 3. Cosine similarity between disease symptom profiles.
    A = profiles.to_numpy(dtype=np.float64)
    norms = np.linalg.norm(A, axis=1)
    denominator = np.outer(norms, norms)

    similarity = np.divide(
        A @ A.T,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    similarity = np.clip(similarity, -1.0, 1.0)
    np.fill_diagonal(similarity, -np.inf)

    diseases = profiles.index.to_list()
    i, j = np.triu_indices(len(diseases), k=1)
    values = similarity[i, j]

    # Save the 500 most similar unique disease pairs.
    top_n = min(500, len(values))
    order = np.argsort(values)[::-1][:top_n]

    pairs = pd.DataFrame({
        "disease_1": [diseases[i[k]] for k in order],
        "disease_2": [diseases[j[k]] for k in order],
        "cosine_similarity": np.round(values[order], 6)
    })

    pairs.to_csv(
        OUT / "disease_profile_similarity_top_pairs.csv",
        index=False
    )

    # 4. Summary report.
    summary = f"""
AI HealthMate - Disease Distribution and Similarity
===================================================
Dataset records: {len(df):,}
Symptom features: {len(symptoms)}
Disease classes: {y.nunique()}

Minimum records per disease:
{counts.min()} ({counts.idxmin()})

Maximum records per disease:
{counts.max()} ({counts.idxmax()})

Mean records per disease: {mean_count:.2f}
Standard deviation: {counts.std(ddof=0):.2f}
Maximum/minimum class ratio: {counts.max() / counts.min():.4f}

Similarity method:
Each disease is represented by average symptom presence rates.
Cosine similarity compares these profiles. High similarity indicates
similar patterns in this dataset, not clinical equivalence.

Generated files:
- disease_distribution.csv
- disease_symptom_prevalence_profiles.csv
- disease_profile_similarity_top_pairs.csv

No source data or model files were modified.
"""

    (OUT / "disease_distribution_similarity_summary.txt").write_text(
        summary, encoding="utf-8"
    )

    print(summary)
    print("Top 10 similar disease pairs:")
    print(pairs.head(10).to_string(index=False))
    print("Analysis completed successfully.")

if __name__ == "__main__":
    main()
