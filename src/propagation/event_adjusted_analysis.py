
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import rankdata
from scipy.linalg import lstsq
from statsmodels.stats.multitest import multipletests

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR / "outputs" / "propagation"
    / "thread_propagation_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_PERMUTATIONS = 10000
MIN_CLASS_SIZE = 10

METRICS = [
    "cascade_size",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "disconnected_post_ratio",
    "reachable_reaction_ratio",
    "observed_response_time_minutes",
    "observed_thread_duration_hours",
    "max_betweenness_centrality",
    "max_pagerank",
]

VALID_LABELS = [
    "non-rumour",
    "true",
    "false",
    "unverified",
]

rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv(INPUT_FILE)

df = df[
    df["veracity_label"].isin(VALID_LABELS)
].copy()

# Retain only classes with at least 10 threads
# within each event.
counts = pd.crosstab(
    df["event"],
    df["veracity_label"]
)

eligible_events = []

for event in counts.index:
    eligible_classes = counts.loc[event][
        counts.loc[event] >= MIN_CLASS_SIZE
    ].index.tolist()

    if len(eligible_classes) >= 2:
        eligible_events.append(event)

    else:
        continue

# Keep only eligible event-class combinations.
filtered_parts = []

for event in eligible_events:
    eligible_classes = counts.loc[event][
        counts.loc[event] >= MIN_CLASS_SIZE
    ].index.tolist()

    part = df[
        (df["event"] == event)
        & (df["veracity_label"].isin(eligible_classes))
    ].copy()

    filtered_parts.append(part)

analysis_df = pd.concat(
    filtered_parts,
    ignore_index=True
)

print("=" * 75)
print("EVENT-ADJUSTED VERACITY ANALYSIS")
print("=" * 75)

print("\nEligible events:")
for event in eligible_events:
    print(event)

print("\nFiltered dataset size:", len(analysis_df))

print("\nClass distribution after filtering:")
print(
    pd.crosstab(
        analysis_df["event"],
        analysis_df["veracity_label"]
    ).to_string()
)


def calculate_f_statistic(y, event_values, labels):
    """
    Compare:
      Reduced model: event fixed effects
      Full model: event fixed effects + veracity

    Outcome is rank-transformed.
    """

    n = len(y)

    event_dummies = pd.get_dummies(
        event_values,
        drop_first=True,
        dtype=float
    ).to_numpy()

    label_dummies = pd.get_dummies(
        labels,
        drop_first=True,
        dtype=float
    ).to_numpy()

    intercept = np.ones((n, 1))

    X_reduced = np.column_stack([
        intercept,
        event_dummies
    ])

    X_full = np.column_stack([
        intercept,
        event_dummies,
        label_dummies
    ])

    beta_reduced = lstsq(
        X_reduced, y
    )[0]

    beta_full = lstsq(
        X_full, y
    )[0]

    residual_reduced = y - X_reduced @ beta_reduced
    residual_full = y - X_full @ beta_full

    ss_reduced = np.sum(residual_reduced ** 2)
    ss_full = np.sum(residual_full ** 2)

    df_num = (
        np.linalg.matrix_rank(X_full)
        - np.linalg.matrix_rank(X_reduced)
    )

    df_den = (
        n - np.linalg.matrix_rank(X_full)
    )

    if df_num <= 0 or df_den <= 0:
        return np.nan, np.nan

    improvement = max(
        0,
        ss_reduced - ss_full
    )

    if ss_full <= 0:
        return np.nan, np.nan

    f_stat = (
        (improvement / df_num)
        / (ss_full / df_den)
    )

    partial_r2 = (
        improvement / ss_reduced
        if ss_reduced > 0
        else np.nan
    )

    return f_stat, partial_r2


results = []

for metric in METRICS:

    if metric not in analysis_df.columns:
        print(f"\nSkipping missing metric: {metric}")
        continue

    temp = analysis_df[
        ["event", "veracity_label", metric]
    ].dropna().copy()

    # Recheck class overlap after removing missing values.
    metric_counts = pd.crosstab(
        temp["event"],
        temp["veracity_label"]
    )

    valid_events = []

    for event in metric_counts.index:
        valid_classes = metric_counts.loc[event][
            metric_counts.loc[event] >= MIN_CLASS_SIZE
        ].index.tolist()

        if len(valid_classes) >= 2:
            valid_events.append(event)

    temp = temp[
        temp["event"].isin(valid_events)
    ].copy()

    # Retain only classes with sufficient observations
    # in each event for this particular metric.
    keep = []

    for event in valid_events:
        valid_classes = metric_counts.loc[event][
            metric_counts.loc[event] >= MIN_CLASS_SIZE
        ].index.tolist()

        keep.append(
            temp[
                (temp["event"] == event)
                & (temp["veracity_label"].isin(valid_classes))
            ]
        )

    if not keep:
        continue

    temp = pd.concat(keep, ignore_index=True)

    if temp["veracity_label"].nunique() < 2:
        continue

    # Rank transform the outcome.
    y = rankdata(
        temp[metric].to_numpy()
    ).astype(float)

    event_values = temp["event"].to_numpy()
    original_labels = temp["veracity_label"].to_numpy()

    observed_f, partial_r2 = calculate_f_statistic(
        y,
        event_values,
        original_labels
    )

    if np.isnan(observed_f):
        continue

    # Permute labels within each event.
    event_indices = {
        event: np.where(event_values == event)[0]
        for event in np.unique(event_values)
    }

    permutation_statistics = []

    for _ in range(N_PERMUTATIONS):

        permuted_labels = original_labels.copy()

        for indices in event_indices.values():
            permuted_labels[indices] = rng.permutation(
                permuted_labels[indices]
            )

        permuted_f, _ = calculate_f_statistic(
            y,
            event_values,
            permuted_labels
        )

        if not np.isnan(permuted_f):
            permutation_statistics.append(permuted_f)

    permutation_statistics = np.asarray(
        permutation_statistics
    )

    p_value = (
        1 + np.sum(
            permutation_statistics >= observed_f
        )
    ) / (
        1 + len(permutation_statistics)
    )

    results.append({
        "metric": metric,
        "sample_size": len(temp),
        "events_included": len(valid_events),
        "veracity_classes": temp["veracity_label"].nunique(),
        "f_statistic": observed_f,
        "partial_r2": partial_r2,
        "permutation_p_value": p_value,
        "permutations_completed": len(permutation_statistics),
    })

    print(
        f"\nCompleted: {metric} | "
        f"F={observed_f:.4f} | "
        f"p={p_value:.6f} | "
        f"Partial R2={partial_r2:.4f}"
    )


results_df = pd.DataFrame(results)

if not results_df.empty:

    results_df["fdr_adjusted_p_value"] = multipletests(
        results_df["permutation_p_value"],
        method="fdr_bh"
    )[1]

    results_df["significant_after_fdr"] = (
        results_df["fdr_adjusted_p_value"] < 0.05
    )

    results_df = results_df.sort_values(
        "fdr_adjusted_p_value"
    )

    output_file = (
        OUTPUT_DIR / "event_adjusted_statistical_tests.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 75)
    print("FINAL EVENT-ADJUSTED RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSaved:", output_file)

else:
    print("\nNo valid statistical tests could be completed.")

print("\nAnalysis completed.")
print("=" * 75)

