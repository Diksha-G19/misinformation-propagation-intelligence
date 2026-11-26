
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "propagation"
    / "veracity_analysis"
    / "thread_metrics_with_veracity_ratios.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "research_visualizations"
    / "propagation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

PALETTE = {
    "non-rumour": "#4C78A8",
    "true": "#59A14F",
    "false": "#E15759",
    "unverified": "#F2CF5B"
}


# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

df = pd.read_csv(
    INPUT_FILE,
    dtype={"thread_id": str}
)

required_columns = [
    "veracity_label",
    "cascade_size",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "observed_thread_duration_hours"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df[
    df["veracity_label"].isin(CLASS_ORDER)
].copy()

for col in required_columns[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["veracity_label"] = pd.Categorical(
    df["veracity_label"],
    categories=CLASS_ORDER,
    ordered=True
)


# --------------------------------------------------
# 3. Plot styling
# --------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.15
)


def save_figure(fig, filename):
    """Save figure in high-resolution PNG and PDF."""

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


def create_boxplot(
    data,
    metric,
    title,
    ylabel,
    filename,
    log_scale=False
):
    """Create and save one veracity-wise boxplot."""

    plot_data = data[
        ["veracity_label", metric]
    ].dropna().copy()

    if log_scale:
        # Log scale requires strictly positive values
        plot_data = plot_data[
            plot_data[metric] > 0
        ]

    sample_counts = (
        plot_data.groupby(
            "veracity_label",
            observed=False
        )[metric]
        .count()
        .reindex(CLASS_ORDER, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.boxplot(
        data=plot_data,
        x="veracity_label",
        y=metric,
        hue="veracity_label",
        order=CLASS_ORDER,
        hue_order=CLASS_ORDER,
        palette=PALETTE,
        legend=False,
        width=0.58,
        showfliers=False,
        linewidth=1.3,
        ax=ax
    )

    if log_scale:
        ax.set_yscale("log")

    # Display sample sizes beneath each category
    tick_labels = [
        f"{label}\n(n={sample_counts[label]})"
        for label in CLASS_ORDER
    ]

    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(tick_labels)

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel("Veracity category", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35
    )

    ax.grid(axis="x", visible=False)

    sns.despine()

    plt.tight_layout()

    save_figure(fig, filename)

    plt.show()
    plt.close(fig)

    print(f"\nSample counts for {metric}:")
    print(sample_counts.to_string())


# --------------------------------------------------
# 4. Figure 5A: Cascade size
# --------------------------------------------------

create_boxplot(
    data=df,
    metric="cascade_size",
    title="Cascade Size Distribution by Veracity",
    ylabel="Number of posts per thread",
    filename="figure_05a_cascade_size"
)


# --------------------------------------------------
# 5. Figure 5B: Propagation depth
# --------------------------------------------------

create_boxplot(
    data=df,
    metric="propagation_depth",
    title="Propagation Depth Distribution by Veracity",
    ylabel="Maximum source-rooted propagation depth",
    filename="figure_05b_propagation_depth"
)


# --------------------------------------------------
# 6. Figure 5C: Maximum breadth
# --------------------------------------------------

create_boxplot(
    data=df,
    metric="maximum_breadth",
    title="Maximum Propagation Breadth by Veracity",
    ylabel="Maximum number of reachable posts at one depth",
    filename="figure_05c_maximum_breadth"
)


# --------------------------------------------------
# 7. Figure 5D: Average branching factor
# --------------------------------------------------

create_boxplot(
    data=df,
    metric="average_branching_factor",
    title="Average Branching Factor by Veracity",
    ylabel="Average source-reachable out-degree",
    filename="figure_05d_average_branching_factor"
)


# --------------------------------------------------
# 8. Figure 5E: Observed thread duration
# --------------------------------------------------

create_boxplot(
    data=df,
    metric="observed_thread_duration_hours",
    title="Observed Thread Duration by Veracity",
    ylabel="Observed duration (hours, logarithmic scale)",
    filename="figure_05e_observed_thread_duration",
    log_scale=True
)


# --------------------------------------------------
# 9. Print median summary
# --------------------------------------------------

metrics = [
    "cascade_size",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "observed_thread_duration_hours"
]

summary = (
    df.groupby("veracity_label", observed=False)[metrics]
    .median()
    .reindex(CLASS_ORDER)
)

print("\nVERACITY-WISE MEDIAN COMPARISON")
print(summary.round(3).to_string())

print("\nMissing observations:")
print(
    df.groupby("veracity_label", observed=False)[metrics]
    .apply(lambda group: group.isna().sum())
    .to_string()
)

print("\nAll five veracity comparison figures generated.")
