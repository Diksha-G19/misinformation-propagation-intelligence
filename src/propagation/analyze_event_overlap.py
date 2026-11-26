
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_DIR / "outputs" / "propagation"
    / "thread_propagation_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "propagation"
    / "veracity_analysis"
)

df = pd.read_csv(INPUT_FILE)

valid_labels = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

df = df[df["veracity_label"].isin(valid_labels)].copy()

counts = pd.crosstab(
    df["event"],
    df["veracity_label"]
)

# Count how many veracity classes have at least 10 threads
# within each event.
overlap = pd.DataFrame(index=counts.index)

overlap["available_classes"] = (
    counts.gt(0).sum(axis=1)
)

overlap["classes_with_10_or_more"] = (
    counts.ge(10).sum(axis=1)
)

overlap["total_threads"] = counts.sum(axis=1)

overlap["eligible_for_multi_class_analysis"] = (
    overlap["classes_with_10_or_more"] >= 2
)

print("=" * 75)
print("EVENT OVERLAP AND SAMPLE-SIZE ANALYSIS")
print("=" * 75)

print("\n1. CLASS COUNTS")
print(counts.to_string())

print("\n2. EVENT ELIGIBILITY")
print(overlap.to_string())

eligible_events = overlap[
    overlap["eligible_for_multi_class_analysis"]
].index.tolist()

print("\n3. EVENTS WITH AT LEAST TWO CLASSES HAVING 10+ THREADS")

for event in eligible_events:
    print(f"\n{event}")
    print(counts.loc[event][counts.loc[event] >= 10].to_string())

print("\nEligible event count:", len(eligible_events))

counts.to_csv(
    OUTPUT_DIR / "event_class_overlap_counts.csv"
)

overlap.to_csv(
    OUTPUT_DIR / "event_class_overlap_summary.csv"
)

print("\nAnalysis files saved.")
print("=" * 75)
