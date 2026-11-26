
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

df = df[
    df["veracity_label"].isin(
        ["non-rumour", "true", "false", "unverified"]
    )
].copy()

# Event-wise counts
counts = pd.crosstab(
    df["event"],
    df["veracity_label"]
)

# Event-wise percentages
percentages = pd.crosstab(
    df["event"],
    df["veracity_label"],
    normalize="index"
) * 100

print("=" * 70)
print("EVENT-WISE VERACITY DISTRIBUTION")
print("=" * 70)

print("\n1. THREAD COUNTS")
print(counts.to_string())

print("\n2. PERCENTAGE DISTRIBUTION WITHIN EACH EVENT")
print(percentages.round(2).to_string())

counts.to_csv(
    OUTPUT_DIR / "event_veracity_counts.csv"
)

percentages.to_csv(
    OUTPUT_DIR / "event_veracity_percentages.csv"
)

print("\nSaved event-wise distribution files.")
print("=" * 70)

