
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "propagation"
    / "veracity_analysis"
    / "event_adjusted_statistical_tests.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "research_visualizations"
    / "statistical_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load and validate data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "metric",
    "sample_size",
    "events_included",
    "partial_r2",
    "fdr_adjusted_p_value",
    "significant_after_fdr",
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["fdr_adjusted_p_value"] = pd.to_numeric(
    df["fdr_adjusted_p_value"], errors="raise"
)

df["partial_r2"] = pd.to_numeric(
    df["partial_r2"], errors="raise"
)

if (df["fdr_adjusted_p_value"] <= 0).any():
    raise ValueError("Adjusted p-values must be greater than zero.")

# Readability labels
metric_labels = {
    "average_branching_factor": "Average branching factor",
    "max_pagerank": "Maximum PageRank",
    "observed_thread_duration_hours": "Observed thread duration",
    "observed_response_time_minutes": "Observed response time",
    "cascade_size": "Cascade size",
    "maximum_breadth": "Maximum breadth",
    "max_betweenness_centrality": "Maximum betweenness centrality",
    "propagation_depth": "Propagation depth",
}

df["display_metric"] = df["metric"].map(metric_labels).fillna(df["metric"])


# --------------------------------------------------
# Figure 6A: FDR-adjusted statistical significance
# --------------------------------------------------

plot_df = df.sort_values(
    "fdr_adjusted_p_value",
    ascending=True
).reset_index(drop=True)

# Transform p-values for easier visual comparison.
plot_df["minus_log10_p"] = -np.log10(
    plot_df["fdr_adjusted_p_value"]
)

fig, ax = plt.subplots(figsize=(11, 6.5))

y_positions = np.arange(len(plot_df))

ax.barh(
    y_positions,
    plot_df["minus_log10_p"],
    height=0.65
)

ax.set_yticks(y_positions)
ax.set_yticklabels(plot_df["display_metric"])
ax.invert_yaxis()

# p = 0.05 significance threshold
threshold = -np.log10(0.05)

ax.axvline(
    threshold,
    linestyle="--",
    linewidth=1.5,
    label="FDR significance threshold (p = 0.05)"
)

for i, row in plot_df.iterrows():
    ax.text(
        row["minus_log10_p"] + 0.025,
        i,
        f'{row["fdr_adjusted_p_value"]:.4g}',
        va="center",
        fontsize=9
    )

ax.set_xlabel(r"$-\log_{10}$(FDR-adjusted p-value)")
ax.set_ylabel("Propagation metric")
ax.set_title(
    "Figure 6A. Event-Adjusted Statistical Significance",
    pad=14
)

ax.legend(loc="lower right", frameon=False)
ax.grid(axis="x", linestyle=":", alpha=0.4)

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure_06a_fdr_adjusted_significance.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_06a_fdr_adjusted_significance.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Figure 6B: Partial R-squared effect sizes
# --------------------------------------------------

effect_df = df.sort_values(
    "partial_r2",
    ascending=True
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(11, 6.5))

y_positions = np.arange(len(effect_df))

ax.barh(
    y_positions,
    effect_df["partial_r2"],
    height=0.65
)

ax.set_yticks(y_positions)
ax.set_yticklabels(effect_df["display_metric"])

for i, row in effect_df.iterrows():
    ax.text(
        row["partial_r2"] + 0.00025,
        i,
        f'{row["partial_r2"]:.4f}',
        va="center",
        fontsize=9
    )

ax.set_xlabel("Partial R-squared")
ax.set_ylabel("Propagation metric")
ax.set_title(
    "Figure 6B. Effect Sizes of Veracity After Event Adjustment",
    pad=14
)

ax.grid(axis="x", linestyle=":", alpha=0.4)

plt.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure_06b_partial_r2_effect_sizes.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT_DIR / "figure_06b_partial_r2_effect_sizes.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\nFIGURE 6 GENERATED SUCCESSFULLY")
print("--------------------------------")

print("Input rows:", len(df))
print(
    "Significant metrics after FDR:",
    int(df["significant_after_fdr"].astype(bool).sum())
)

print("\nEffect size ranking:")
print(
    effect_df[
        ["display_metric", "partial_r2", "fdr_adjusted_p_value"]
    ].sort_values("partial_r2", ascending=False).to_string(index=False)
)

print("\nSaved files:")
for file in sorted(OUTPUT_DIR.glob("figure_06*")):
    print(file)
