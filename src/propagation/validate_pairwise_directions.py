
import pandas as pd
from pathlib import Path
from itertools import combinations

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
    / "thread_metrics_with_veracity_ratios.csv"
)

RESULTS_FILE = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
    / "pairwise_event_adjusted_results.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
)

df = pd.read_csv(INPUT_FILE)
results = pd.read_csv(RESULTS_FILE)

# Only pairwise comparisons significant after FDR
significant = results[
    results["significant_after_fdr"] == True
].copy()

all_event_results = []

for _, comparison in significant.iterrows():

    metric = comparison["metric"]
    class_a = comparison["class_a"]
    class_b = comparison["class_b"]

    temp = df[
        df["veracity_label"].isin([class_a, class_b])
    ][["event", "veracity_label", metric]].dropna()

    counts = pd.crosstab(
        temp["event"],
        temp["veracity_label"]
    )

    for event in counts.index:

        if (
            class_a not in counts.columns
            or class_b not in counts.columns
        ):
            continue

        if (
            counts.loc[event, class_a] < 10
            or counts.loc[event, class_b] < 10
        ):
            continue

        event_data = temp[
            temp["event"] == event
        ]

        median_a = event_data.loc[
            event_data["veracity_label"] == class_a,
            metric
        ].median()

        median_b = event_data.loc[
            event_data["veracity_label"] == class_b,
            metric
        ].median()

        if median_a > median_b:
            direction = "class_a higher"
        elif median_a < median_b:
            direction = "class_b higher"
        else:
            direction = "equal"

        all_event_results.append({
            "metric": metric,
            "class_a": class_a,
            "class_b": class_b,
            "event": event,
            "n_class_a": counts.loc[event, class_a],
            "n_class_b": counts.loc[event, class_b],
            "median_a": median_a,
            "median_b": median_b,
            "direction": direction
        })

event_results = pd.DataFrame(all_event_results)

if not event_results.empty:

    summary = (
        event_results
        .groupby(["metric", "class_a", "class_b"])
        .agg(
            events_checked=("event", "count"),
            class_a_higher=("direction", lambda x: (x == "class_a higher").sum()),
            class_b_higher=("direction", lambda x: (x == "class_b higher").sum()),
            equal_medians=("direction", lambda x: (x == "equal").sum())
        )
        .reset_index()
    )

    print("=" * 80)
    print("EVENT-WISE DIRECTION CONSISTENCY")
    print("=" * 80)

    print("\n1. EVENT-LEVEL MEDIANS")
    print(event_results.to_string(index=False))

    print("\n2. DIRECTION SUMMARY")
    print(summary.to_string(index=False))

    event_results.to_csv(
        OUTPUT_DIR / "pairwise_event_level_medians.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "pairwise_direction_consistency.csv",
        index=False
    )

    print("\nSaved event-level results and direction summary.")

else:
    print("No eligible event-level comparisons found.")

print("=" * 80)
