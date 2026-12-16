
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# AI HEALTHMATE - HYBRID MODEL PIE CHARTS
# ==================================================

# Folder where this Python file is located
BASE_DIR = Path(__file__).resolve().parent

# Output folder created automatically
OUTPUT_DIR = BASE_DIR / "pie_chart_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model configurations
models = [
    "DNN",
    "DNN + MLP",
    "DNN + XGBoost",
    "DNN + MLP + XGBoost"
]

# Validation results from your experiment
validation_accuracy = [88.67, 88.91, 88.14, 88.53]
validation_macro_f1 = [88.70, 88.91, 88.18, 88.55]


def generate_pie_chart(values, title, filename):
    """Generate and save a pie chart."""

    labels = [
        f"{model}\nScore: {score:.2f}%"
        for model, score in zip(models, values)
    ]

    plt.figure(figsize=(10, 7))

    plt.pie(
        values,
        labels=labels,
        autopct="%1.2f%%",
        startangle=90,
        counterclock=False
    )

    plt.title(title, fontsize=14)
    plt.axis("equal")
    plt.tight_layout()

    output_path = OUTPUT_DIR / filename
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Chart saved: {output_path}")

    plt.show()
    plt.close()


def main():
    # Chart 1: Validation Accuracy
    generate_pie_chart(
        validation_accuracy,
        "AI HealthMate - Validation Accuracy",
        "validation_accuracy_pie.png"
    )

    # Chart 2: Validation Macro F1
    generate_pie_chart(
        validation_macro_f1,
        "AI HealthMate - Validation Macro F1",
        "validation_macro_f1_pie.png"
    )

    print("\nBoth pie charts generated successfully!")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
