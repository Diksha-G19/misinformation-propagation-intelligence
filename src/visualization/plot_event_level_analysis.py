
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm


# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "outputs" / "propagation" / "veracity_analysis"

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "research_visualizations"
    / "statistical_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOAD DATA
# ==================================================

composition = pd.read_csv(DATA_DIR / "event_veracity_percentages.csv")
eligibility = pd.read_csv(DATA_DIR / "event_class_overlap_summary.csv")
directions = pd.read_csv(DATA_DIR / "pairwise_event_level_medians.csv")


# Short event labels for plotting
event_labels = {
    "charliehebdo-all-rnr-threads": "Charlie Hebdo",
    "ebola-essien-all-rnr-threads": "Ebola",
    "ferguson-all-rnr-threads": "Ferguson",
    "germanwings-crash-all-rnr-threads": "Germanwings",
    "gurlitt-all-rnr-threads": "Gurlitt",
    "ottawashooting-all-rnr-threads": "Ottawa",
    "prince-toronto-all-rnr-threads": "Prince Toronto",
    "putinmissing-all-rnr-threads": "Putin Missing",
    "sydneysiege-all-rnr-threads": "Sydney Siege",
}

event_order = list(event_labels.keys())

class_order = ["non-rumour", "true", "false", "unverified"]

class_colors = {
    "non-rumour": "#4C78A8",
    "true": "#59A14F",
    "false": "#E15759",
    "unverified": "#F2CF5B",
}


# ==================================================
# FIGURE 7A: VERACITY DISTRIBUTION BY EVENT
# ==================================================

composition = composition.set_index("event").reindex(event_order)

fig, ax = plt.subplots(figsize=(12, 7))

left = np.zeros(len(composition))

for label in class_order:
    values = composition[label].fillna(0).values

    ax.barh(
        [event_labels[e] for e in composition.index],
        values,
        left=left,
        label=label,
        color=class_colors[label],
        edgecolor="white",
        linewidth=0.5,
    )

    left += values

ax.set_xlim(0, 100)
ax.set_xlabel("Percentage of threads (%)")
ax.set_ylabel("PHEME event")
ax.set_title(
    "Figure 7A. Veracity-Class Distribution Across PHEME Events",
    pad=14
)

ax.legend(
    title="Veracity class",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=False
)

ax.grid(axis="x", linestyle=":", alpha=0.35)
ax.invert_yaxis()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure_07a_event_veracity_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_07a_event_veracity_distribution.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# FIGURE 7B: EVENT CLASS ELIGIBILITY
# ==================================================

eligibility = eligibility.set_index("event").reindex(event_order)

fig, ax = plt.subplots(figsize=(12, 6))

y = np.arange(len(eligibility))

ax.barh(
    y,
    eligibility["classes_with_10_or_more"],
    label="Classes with at least 10 threads",
    color="#4C78A8",
    height=0.62,
)

ax.set_yticks(y)
ax.set_yticklabels(
    [event_labels[e] for e in eligibility.index]
)

ax.set_xlim(0, 4.6)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xlabel("Number of veracity classes")
ax.set_ylabel("PHEME event")
ax.set_title(
    "Figure 7B. Event-Level Class Availability for Comparisons",
    pad=14
)

for i, row in enumerate(eligibility.itertuples()):
    ax.text(
        row.classes_with_10_or_more + 0.08,
        i,
        f"{row.classes_with_10_or_more}/4 "
        f"| {row.total_threads} threads",
        va="center",
        fontsize=9,
    )

ax.axvline(4, linestyle="--", linewidth=1, alpha=0.5)
ax.grid(axis="x", linestyle=":", alpha=0.35)
ax.invert_yaxis()

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure_07b_event_class_eligibility.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_07b_event_class_eligibility.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# FIGURE 7C: EVENT-LEVEL DIRECTION CONSISTENCY
# ==================================================

# Keep only comparisons with valid direction labels
valid_directions = {
    "class_a higher": 1,
    "equal": 0,
    "class_b higher": -1,
}

directions = directions[
    directions["direction"].isin(valid_directions)
].copy()

directions["direction_code"] = directions["direction"].map(
    valid_directions
)

directions["comparison"] = (
    directions["metric"]
    + "\n"
    + directions["class_a"]
    + " vs "
    + directions["class_b"]
)

# Keep comparisons in the order they appear in the source file
comparison_order = directions["comparison"].drop_duplicates().tolist()

# Pivot: comparisons as rows, events as columns
heatmap_data = directions.pivot_table(
    index="comparison",
    columns="event",
    values="direction_code",
    aggfunc="first"
)

heatmap_data = heatmap_data.reindex(
    index=comparison_order,
    columns=event_order
)

# Shorten metric names in row labels
metric_short_names = {
    "average_branching_factor": "Branching factor",
    "cascade_size": "Cascade size",
    "maximum_breadth": "Maximum breadth",
    "observed_response_time_minutes": "Response time",
    "observed_thread_duration_hours": "Thread duration",
    "propagation_depth": "Propagation depth",
}

short_comparisons = []

for comparison in heatmap_data.index:
    metric, pair = comparison.split("\n", 1)
    short_comparisons.append(
        metric_short_names.get(metric, metric) + "\n" + pair
    )

# Missing values remain masked/blank
matrix = np.ma.masked_invalid(
    heatmap_data.to_numpy(dtype=float)
)

cmap = ListedColormap([
    "#4C78A8",  # class B higher
    "#E5E5E5",  # equal
    "#E15759",  # class A higher
])

cmap.set_bad("#FFFFFF")

norm = BoundaryNorm(
    [-1.5, -0.5, 0.5, 1.5],
    cmap.N
)

fig_height = max(7, len(heatmap_data) * 0.42)

fig, ax = plt.subplots(
    figsize=(13, fig_height)
)

image = ax.imshow(
    matrix,
    aspect="auto",
    cmap=cmap,
    norm=norm
)

ax.set_xticks(np.arange(len(event_order)))
ax.set_xticklabels(
    [event_labels[e] for e in event_order],
    rotation=35,
    ha="right"
)

ax.set_yticks(np.arange(len(short_comparisons)))
ax.set_yticklabels(short_comparisons, fontsize=8)

# Mark observed comparisons
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix[i, j]

        if not np.ma.is_masked(value):
            symbol = {
                1: "A",
                0: "=",
                -1: "B",
            }[int(value)]

            ax.text(
                j,
                i,
                symbol,
                ha="center",
                va="center",
                fontsize=8,
                color="black",
                fontweight="bold"
            )

ax.set_title(
    "Figure 7C. Event-Level Direction of Pairwise Median Differences",
    pad=16
)

ax.set_xlabel("PHEME event")
ax.set_ylabel("Metric and veracity-class comparison")

legend_labels = [
    ("A", "Class A median higher", "#E15759"),
    ("=", "Equal medians", "#E5E5E5"),
    ("B", "Class B median higher", "#4C78A8"),
]

handles = [
    plt.Rectangle((0, 0), 1, 1, color=color, label=label)
    for _, label, color in legend_labels
]

ax.legend(
    handles=handles,
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    frameon=False,
    title="Direction"
)

plt.tight_layout(rect=[0, 0.06, 1, 1])

fig.text(
    0.5,
    0.015,
    "Blank cells indicate that an eligible event-level comparison was unavailable.",
    ha="center",
    fontsize=9
)

fig.savefig(
    OUTPUT_DIR / "figure_07c_event_direction_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_07c_event_direction_heatmap.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# SUMMARY
# ==================================================

print("\nFIGURE 7 GENERATED SUCCESSFULLY")
print("--------------------------------")

print("\nEvent count:", len(composition))
print("Pairwise event-level comparisons:", len(directions))
print(
    "Events eligible for multi-class analysis:",
    int(eligibility["eligible_for_multi_class_analysis"].sum())
)

print("\nEvent eligibility:")
print(
    eligibility[
        [
            "available_classes",
            "classes_with_10_or_more",
            "total_threads",
            "eligible_for_multi_class_analysis",
        ]
    ].to_string()
)

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.glob("figure_07*")):
    print(file)
