
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "detection"
    / "model_comparison_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "research_visualizations"
    / "detection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load predictions
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

LABELS = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

MODEL_COLUMNS = {
    "Logistic Regression": "logistic_regression",
    "Linear SVM": "linear_svm",
    "Multinomial Naive Bayes": "multinomial_naive_bayes"
}

y_true = df["actual_label"].astype(str)


# --------------------------------------------------
# 3. Plot styling
# --------------------------------------------------

sns.set_theme(
    style="white",
    context="paper",
    font_scale=1.1
)


def save_figure(fig, filename):
    """Save figures as high-resolution PNG and PDF."""

    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


# --------------------------------------------------
# 4. Figure 3A: Linear SVM confusion matrix
# --------------------------------------------------

y_pred_svm = df["linear_svm"].astype(str)

cm = confusion_matrix(
    y_true,
    y_pred_svm,
    labels=LABELS
)

fig, ax = plt.subplots(figsize=(8, 6.5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABELS,
    yticklabels=LABELS,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={"label": "Number of samples"},
    ax=ax
)

ax.set_title(
    "Confusion Matrix - Linear SVM",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Predicted label", fontsize=11)
ax.set_ylabel("Actual label", fontsize=11)

plt.xticks(rotation=25, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

save_figure(
    fig,
    "figure_03a_linear_svm_confusion_matrix"
)

plt.show()
plt.close(fig)


# --------------------------------------------------
# 5. Figure 3B: Class-wise precision, recall and F1
# --------------------------------------------------

report = classification_report(
    y_true,
    y_pred_svm,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

metrics_df = pd.DataFrame({
    "Class": LABELS,
    "Precision": [
        report[label]["precision"] * 100
        for label in LABELS
    ],
    "Recall": [
        report[label]["recall"] * 100
        for label in LABELS
    ],
    "F1-score": [
        report[label]["f1-score"] * 100
        for label in LABELS
    ]
})

metrics_long = metrics_df.melt(
    id_vars="Class",
    var_name="Metric",
    value_name="Score"
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=metrics_long,
    x="Class",
    y="Score",
    hue="Metric",
    palette="Set2",
    ax=ax
)

ax.set_title(
    "Class-wise Performance of Linear SVM",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Veracity class")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 100)

ax.legend(
    title="Evaluation metric",
    loc="upper right"
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.grid(axis="x", visible=False)

sns.despine()

plt.tight_layout()

save_figure(
    fig,
    "figure_03b_linear_svm_classwise_metrics"
)

plt.show()
plt.close(fig)


# --------------------------------------------------
# 6. Figure 3C: Class-wise F1 comparison
# --------------------------------------------------

f1_comparison = []

for model_name, column in MODEL_COLUMNS.items():

    predictions = df[column].astype(str)

    model_report = classification_report(
        y_true,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    for label in LABELS:

        f1_comparison.append({
            "Model": model_name,
            "Class": label,
            "F1-score": (
                model_report[label]["f1-score"] * 100
            )
        })

f1_df = pd.DataFrame(f1_comparison)

fig, ax = plt.subplots(figsize=(11, 6))

sns.barplot(
    data=f1_df,
    x="Class",
    y="F1-score",
    hue="Model",
    ax=ax
)

ax.set_title(
    "Class-wise F1-score Comparison Across Models",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Veracity class")
ax.set_ylabel("F1-score (%)")
ax.set_ylim(0, 100)

ax.legend(
    title="Model",
    loc="upper right"
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.grid(axis="x", visible=False)

sns.despine()

plt.tight_layout()

save_figure(
    fig,
    "figure_03c_model_classwise_f1_comparison"
)

plt.show()
plt.close(fig)


# --------------------------------------------------
# 7. Print detailed evaluation results
# --------------------------------------------------

print("\nLINEAR SVM CLASSIFICATION REPORT\n")

print(
    classification_report(
        y_true,
        y_pred_svm,
        labels=LABELS,
        zero_division=0
    )
)

print("\nLINEAR SVM CONFUSION MATRIX")
print(pd.DataFrame(
    cm,
    index=[f"Actual: {x}" for x in LABELS],
    columns=[f"Predicted: {x}" for x in LABELS]
))

print("\nCLASS-WISE F1 COMPARISON")
print(
    f1_df.pivot(
        index="Class",
        columns="Model",
        values="F1-score"
    ).round(2)
)

print("\nAll confusion matrix visualizations generated successfully.")
