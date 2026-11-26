
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import combinations
from scipy.stats import rankdata
from scipy.linalg import lstsq
from statsmodels.stats.multitest import multipletests

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
    / "thread_metrics_with_veracity_ratios.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
)

RANDOM_STATE = 42
N_PERMUTATIONS = 10000
MIN_CLASS_SIZE = 10

LABELS = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

METRICS = [
    "cascade_size",
    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",
    "disconnected_post_ratio",
    "reachable_reaction_ratio",
    "observed_response_time_minutes",
    "observed_thread_duration_hours"
]

rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv(INPUT_FILE)

df = df[
    df["veracity_label"].isin(LABELS)
].copy()


def calculate_f(y, events, labels):
    """Compare event-only and event-plus-veracity models."""

    n = len(y)

    event_dummies = pd.get_dummies(
        events,
        drop_first=True,
        dtype=float
    ).to_numpy()

    label_dummies = pd.get_dummies(
        labels,
        drop_first=True,
        dtype=float
    ).to_numpy()

    X0 = np.column_stack([
        np.ones(n),
        event_dummies
    ])

    X1 = np.column_stack([
        np.ones(n),
        event_dummies,
        label_dummies
    ])

    rank0 = np.linalg.matrix_rank(X0)
    rank1 = np.linalg.matrix_rank(X1)

    df_num = rank1 - rank0
    df_den = n - rank1

    if df_num <= 0 or df_den <= 0:
        return np.nan

    beta0 = lstsq(X0, y)[0]
    beta1 = lstsq(X1, y)[0]

    residual0 = y - X0 @ beta0
    residual1 = y - X1 @ beta1

    ss0 = np.sum(residual0 ** 2)
    ss1 = np.sum(residual1 ** 2)

    if ss1 <= 0:
        return np.nan

    return (
        max(0, ss0 - ss1) / df_num
    ) / (
        ss1 / df_den
    )


def run_pairwise_test(temp, class_a, class_b):

    subset = temp[
        temp["veracity_label"].isin([class_a, class_b])
    ].copy()

    # Retain events with at least 10 observations
    # from BOTH classes.
    counts = pd.crosstab(
        subset["event"],
        subset["veracity_label"]
    )

    valid_events = counts.index[
        (counts.get(class_a, 0) >= MIN_CLASS_SIZE)
        & (counts.get(class_b, 0) >= MIN_CLASS_SIZE)
    ].tolist()

    subset = subset[
        subset["event"].isin(valid_events)
    ].copy()

    if len(valid_events) < 2:
        return None

    if subset["veracity_label"].nunique() != 2:
        return None

    y = rankdata(
        subset["metric_value"].to_numpy()
    ).astype(float)

    events = subset["event"].to_numpy()
    labels = subset["veracity_label"].to_numpy()

    observed_f = calculate_f(
        y, events, labels
    )

    if np.isnan(observed_f):
        return None

    event_indices = {
        event: np.where(events == event)[0]
        for event in np.unique(events)
    }

    permutation_stats = []

    for _ in range(N_PERMUTATIONS):

        permuted = labels.copy()

        for indices in event_indices.values():
            permuted[indices] = rng.permutation(
                permuted[indices]
            )

        perm_f = calculate_f(
            y, events, permuted
        )

        if not np.isnan(perm_f):
            permutation_stats.append(perm_f)

    permutation_stats = np.asarray(permutation_stats)

    p_value = (
        1 + np.sum(permutation_stats >= observed_f)
    ) / (
        1 + len(permutation_stats)
    )

    return {
        "class_a": class_a,
        "class_b": class_b,
        "sample_size": len(subset),
        "events_included": len(valid_events),
        "observed_f": observed_f,
        "permutation_p_value": p_value,
        "permutations_completed": len(permutation_stats),
        "median_a": subset.loc[
            subset["veracity_label"] == class_a,
            "metric_value"
        ].median(),
        "median_b": subset.loc[
            subset["veracity_label"] == class_b,
            "metric_value"
        ].median()
    }


all_results = []

print("=" * 80)
print("PAIRWISE EVENT-ADJUSTED VERACITY ANALYSIS")
print("=" * 80)

for metric in METRICS:

    if metric not in df.columns:
        print(f"\nSkipping missing metric: {metric}")
        continue

    temp = df[
        ["event", "veracity_label", metric]
    ].dropna().copy()

    temp = temp.rename(
        columns={metric: "metric_value"}
    )

    print(f"\nAnalyzing metric: {metric}")

    metric_results = []

    for class_a, class_b in combinations(LABELS, 2):

        result = run_pairwise_test(
            temp,
            class_a,
            class_b
        )

        if result is None:
            print(
                f"  Skipped: {class_a} vs {class_b} "
                "(insufficient event overlap)"
            )
            continue

        result["metric"] = metric

        metric_results.append(result)

        print(
            f"  {class_a} vs {class_b}: "
            f"p={result['permutation_p_value']:.6f}, "
            f"events={result['events_included']}, "
            f"n={result['sample_size']}"
        )

    if metric_results:
        all_results.extend(metric_results)


results_df = pd.DataFrame(all_results)

if not results_df.empty:

    # Correct across all performed metric-pair comparisons.
    results_df["fdr_adjusted_p_value"] = multipletests(
        results_df["permutation_p_value"],
        method="fdr_bh"
    )[1]

    results_df["significant_after_fdr"] = (
        results_df["fdr_adjusted_p_value"] < 0.05
    )

    results_df["median_direction"] = np.where(
        results_df["median_a"] > results_df["median_b"],
        "class_a higher",
        np.where(
            results_df["median_a"] < results_df["median_b"],
            "class_b higher",
            "equal"
        )
    )

    results_df = results_df.sort_values(
        ["metric", "fdr_adjusted_p_value"]
    )

    output_file = (
        OUTPUT_DIR / "pairwise_event_adjusted_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL PAIRWISE RESULTS")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSignificant comparisons after FDR:")
    significant = results_df[
        results_df["significant_after_fdr"]
    ]

    print(
        significant[
            [
                "metric",
                "class_a",
                "class_b",
                "median_a",
                "median_b",
                "fdr_adjusted_p_value",
                "events_included"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", output_file)

else:
    print("\nNo valid pairwise comparisons were completed.")

print("\nAnalysis completed.")
print("=" * 80)
