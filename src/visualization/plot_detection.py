
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DETECTION_DIR = PROJECT_ROOT / "outputs" / "detection"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "research_visualizations"
    / "detection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load evaluation results
# --------------------------------------------------

comparison = pd.read_csv(
    DETECTION_DIR / "model_comparison.csv"
)

event_results = pd.read_csv(
    DETECTION_DIR / "event_generalization_results.csv"
)

tuning = pd.read_csv(
    DETECTION_DIR / "svm_tuning_results.csv"
)

# Sort models by Macro F1
comparison = comparison.sort_values(
    "Macro F1",
    ascending=True
)

# Shorten event names for visualization
event_results["event_name"] = (
    event_results["held_out_event"]
    .str.replace("-all-rnr-threads", "", regex=False)
    .str.replace("-", " ", regex=False)
    .str.title()
)


# --------------------------------------------------
# 3. Plot configuration
# --------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.1
)

MODEL_COLOR = "#4C78A8"
EVENT_ACCURACY_COLOR = "#4C78A8"
EVENT_F1_COLOR = "#F28E2B"


def save_figure(fig, filename):
    """Save a figure in PNG and PDF formats."""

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
# 4. Figure 2A: Model accuracy comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    comparison["Model"],
    comparison["Accuracy"] * 100,
    color=MODEL_COLOR,
    height=0.58
)

for bar in bars:
    width = bar.get_width()

    ax.text(
        width + 0.6,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}%",
        va="center",
        fontsize=10
    )

ax.set_title(
    "Detection Model Comparison: Accuracy",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Accuracy (%)")
ax.set_ylabel("Model")
ax.set_xlim(0, 100)
ax.grid(axis="y", visible=False)

sns.despine(left=True, bottom=True)

plt.tight_layout()

save_figure(fig, "figure_02a_model_accuracy")

plt.show()
plt.close(fig)


# --------------------------------------------------
# 5. Figure 2B: Macro F1 comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    comparison["Model"],
    comparison["Macro F1"] * 100,
    color=MODEL_COLOR,
    height=0.58
)

for bar in bars:
    width = bar.get_width()

    ax.text(
        width + 0.6,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}%",
        va="center",
        fontsize=10
    )

ax.set_title(
    "Detection Model Comparison: Macro F1-score",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Macro F1-score (%)")
ax.set_ylabel("Model")
ax.set_xlim(0, 100)
ax.grid(axis="y", visible=False)

sns.despine(left=True, bottom=True)

plt.tight_layout()

save_figure(fig, "figure_02b_model_macro_f1")

plt.show()
plt.close(fig)


# --------------------------------------------------
# 6. Figure 2C: Leave-One-Event-Out generalization
# --------------------------------------------------

event_results = event_results.sort_values(
    "macro_f1",
    ascending=True
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(11, 7))

y_positions = range(len(event_results))
bar_height = 0.36

ax.barh(
    [y - bar_height / 2 for y in y_positions],
    event_results["accuracy"] * 100,
    height=bar_height,
    color=EVENT_ACCURACY_COLOR,
    label="Accuracy"
)

ax.barh(
    [y + bar_height / 2 for y in y_positions],
    event_results["macro_f1"] * 100,
    height=bar_height,
    color=EVENT_F1_COLOR,
    label="Macro F1"
)

# Add test sample counts beside event names
event_labels = [
    f"{row.event_name} (n={row.test_samples})"
    for row in event_results.itertuples()
]

ax.set_yticks(list(y_positions))
ax.set_yticklabels(event_labels)

ax.set_xlim(0, 100)

ax.set_title(
    "Leave-One-Event-Out Generalization Performance",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Performance (%)")
ax.set_ylabel("Held-out event")

ax.legend(
    loc="lower right",
    frameon=True
)

ax.grid(axis="y", visible=False)

sns.despine(left=True, bottom=True)

plt.tight_layout()

save_figure(fig, "figure_02c_event_generalization")

plt.show()
plt.close(fig)


# --------------------------------------------------
# 7. Print summary and tuning information
# --------------------------------------------------

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nEVENT GENERALIZATION SUMMARY")

print(
    "Mean event accuracy:",
    round(event_results["accuracy"].mean(), 4)
)

print(
    "Mean event Macro F1:",
    round(event_results["macro_f1"].mean(), 4)
)

print("\nSVM TUNING")

best_result = tuning.sort_values(
    "rank_test_score"
).iloc[0]

print("Best CV Macro F1:", round(best_result["mean_test_score"], 6))
print("Best parameters:", best_result["params"])

print("\nAll detection research figures generated successfully.")
