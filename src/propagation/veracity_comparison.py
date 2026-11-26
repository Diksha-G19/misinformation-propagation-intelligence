
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import kruskal


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR
    / "outputs"
    / "propagation"
    / "thread_propagation_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "propagation"
    / "veracity_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("VERACITY-WISE PROPAGATION ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nLoaded threads:", len(df))

# Only the four intended veracity classes
VERACITY_CLASSES = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

df = df[
    df["veracity_label"].isin(VERACITY_CLASSES)
].copy()

df["veracity_label"] = pd.Categorical(
    df["veracity_label"],
    categories=VERACITY_CLASSES,
    ordered=True
)

print("Threads included:", len(df))

print("\nVeracity distribution:")
print(
    df["veracity_label"]
    .value_counts()
    .reindex(VERACITY_CLASSES)
    .to_string()
)


# ============================================================
# 3. DERIVED METRICS
# ============================================================

# Proportion of posts disconnected from the source
df["disconnected_post_ratio"] = np.where(
    df["cascade_size"] > 0,
    df["disconnected_post_count"] / df["cascade_size"],
    np.nan
)

# Proportion of reactions reachable from the source
df["reachable_reaction_ratio"] = np.where(
    df["reaction_count"] > 0,
    df["reachable_reaction_count"] / df["reaction_count"],
    np.nan
)


# ============================================================
# 4. METRICS FOR COMPARISON
# ============================================================

METRICS = [
    "cascade_size",
    "reaction_count",
    "edge_count",
    "reachable_post_count",
    "disconnected_post_count",
    "disconnected_post_ratio",
    "reachable_reaction_count",
    "reachable_reaction_ratio",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "observed_response_time_minutes",
    "reachable_response_time_minutes",
    "observed_thread_duration_hours",
    "reachable_cascade_duration_hours",
    "max_betweenness_centrality",
    "max_pagerank",
    "max_out_degree_centrality"
]


# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS BY VERACITY")
print("=" * 70)

summary_rows = []

for label in VERACITY_CLASSES:

    group = df[
        df["veracity_label"] == label
    ]

    for metric in METRICS:

        values = group[metric].dropna()

        summary_rows.append({

            "veracity_label": label,

            "metric": metric,

            "sample_size": len(values),

            "mean": values.mean(),

            "median": values.median(),

            "std": values.std(),

            "q1": values.quantile(0.25),

            "q3": values.quantile(0.75),

            "missing_values": group[metric].isna().sum()

        })

summary_df = pd.DataFrame(summary_rows)

summary_file = (
    OUTPUT_DIR / "veracity_descriptive_statistics.csv"
)

summary_df.to_csv(summary_file, index=False)

# Print selected metrics
selected_metrics = [
    "cascade_size",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "observed_response_time_minutes",
    "observed_thread_duration_hours"
]

for metric in selected_metrics:

    print(f"\n{metric}")

    table = summary_df[
        summary_df["metric"] == metric
    ][
        [
            "veracity_label",
            "sample_size",
            "mean",
            "median",
            "std"
        ]
    ]

    print(
        table.round(3).to_string(index=False)
    )


# ============================================================
# 6. KRUSKAL-WALLIS SIGNIFICANCE TEST
# ============================================================

print("\n" + "=" * 70)
print("KRUSKAL-WALLIS STATISTICAL TESTS")
print("=" * 70)

test_results = []

for metric in METRICS:

    groups = []

    for label in VERACITY_CLASSES:

        values = df.loc[
            df["veracity_label"] == label,
            metric
        ].dropna()

        if len(values) > 0:
            groups.append(values.values)

    # Need at least two groups with observations
    if len(groups) < 2:
        continue

    try:

        statistic, p_value = kruskal(*groups)

        total_n = sum(len(group) for group in groups)
        number_groups = len(groups)

        # Epsilon-squared effect size estimate
        epsilon_squared = (
            statistic - number_groups + 1
        ) / (total_n - number_groups)

        epsilon_squared = max(0, epsilon_squared)

        test_results.append({

            "metric": metric,

            "groups_compared": number_groups,

            "total_sample_size": total_n,

            "kruskal_h": statistic,

            "p_value": p_value,

            "epsilon_squared": epsilon_squared

        })

    except ValueError as error:

        print(f"Skipped {metric}: {error}")


tests_df = pd.DataFrame(test_results)


# ============================================================
# 7. MULTIPLE TESTING CORRECTION
# Benjamini-Hochberg FDR
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = sorted_p * n / np.arange(1, n + 1)

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)

    result[order] = adjusted

    return result


if not tests_df.empty:

    tests_df["adjusted_p_value"] = (
        benjamini_hochberg(tests_df["p_value"])
    )

    tests_df["significant_after_fdr"] = (
        tests_df["adjusted_p_value"] < 0.05
    )

    tests_df = tests_df.sort_values(
        "adjusted_p_value"
    )


# ============================================================
# 8. SAVE STATISTICAL TEST RESULTS
# ============================================================

test_file = (
    OUTPUT_DIR / "veracity_statistical_tests.csv"
)

tests_df.to_csv(test_file, index=False)

print("\nStatistical test results:")

if not tests_df.empty:

    print(
        tests_df[
            [
                "metric",
                "kruskal_h",
                "p_value",
                "adjusted_p_value",
                "epsilon_squared",
                "significant_after_fdr"
            ]
        ].round(5).to_string(index=False)
    )


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("VERACITY ANALYSIS SUMMARY")
print("=" * 70)

print("\nThreads per class:")

print(
    df["veracity_label"]
    .value_counts()
    .reindex(VERACITY_CLASSES)
    .to_string()
)

if not tests_df.empty:

    significant = tests_df[
        tests_df["significant_after_fdr"]
    ]

    print(
        "\nMetrics with significant differences "
        "after FDR correction:",
        len(significant)
    )

    if not significant.empty:

        print(
            significant["metric"].to_string(index=False)
        )

print("\nSaved files:")
print(summary_file)
print(test_file)

print("\n" + "=" * 70)
print("VERACITY-WISE ANALYSIS COMPLETED")
print("=" * 70)
