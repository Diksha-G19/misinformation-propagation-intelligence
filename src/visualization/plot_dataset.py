
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "thread_metadata.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "research_visualizations"
    / "dataset"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

if "veracity_label" not in df.columns:
    raise ValueError("veracity_label column not found.")

# Exclude unknown labels from the four-class analysis
df = df[df["veracity_label"].isin(
    ["non-rumour", "true", "false", "unverified"]
)].copy()

expected_order = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

counts = (
    df["veracity_label"]
    .value_counts()
    .reindex(expected_order, fill_value=0)
    .rename_axis("veracity_label")
    .reset_index(name="count")
)

total = counts["count"].sum()

if total == 0:
    raise ValueError("No labelled samples found.")

counts["percentage"] = counts["count"] / total * 100


# --------------------------------------------------
# 3. Plot styling
# --------------------------------------------------

sns.set_theme(style="whitegrid", context="paper")

palette = {
    "non-rumour": "#4C78A8",
    "true": "#59A14F",
    "false": "#E15759",
    "unverified": "#F2CF5B"
}

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.barh(
    counts["veracity_label"],
    counts["count"],
    color=[palette[label] for label in counts["veracity_label"]],
    height=0.62
)


# --------------------------------------------------
# 4. Add count and percentage labels
# --------------------------------------------------

for bar, (_, row) in zip(bars, counts.iterrows()):

    width = bar.get_width()

    label = (
        f'{int(row["count"]):,} '
        f'({row["percentage"]:.2f}%)'
    )

    ax.text(
        width + total * 0.008,
        bar.get_y() + bar.get_height() / 2,
        label,
        va="center",
        fontsize=10
    )


# --------------------------------------------------
# 5. Final formatting
# --------------------------------------------------

ax.set_title(
    "Veracity Class Distribution in the PHEME Dataset",
    fontsize=15,
    fontweight="bold",
    pad=18
)

ax.set_xlabel("Number of source tweets", fontsize=11)
ax.set_ylabel("Veracity category", fontsize=11)

ax.set_xlim(0, counts["count"].max() * 1.25)

ax.invert_yaxis()

ax.grid(axis="x", linestyle="--", alpha=0.35)
ax.grid(axis="y", visible=False)

sns.despine(left=True, bottom=True)

fig.text(
    0.5,
    0.015,
    f"Total labelled source tweets: {total:,} | "
    "PHEME All-RNR Annotated Threads",
    ha="center",
    fontsize=9,
    color="dimgray"
)

plt.tight_layout(rect=[0, 0.05, 1, 1])


# --------------------------------------------------
# 6. Save research figures
# --------------------------------------------------

png_path = OUTPUT_DIR / "figure_01_veracity_distribution.png"
pdf_path = OUTPUT_DIR / "figure_01_veracity_distribution.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")

plt.show()

print("\nDataset distribution:")
print(counts.to_string(index=False))

print(f"\nTotal labelled samples: {total:,}")
print(f"PNG saved: {png_path}")
print(f"PDF saved: {pdf_path}")
