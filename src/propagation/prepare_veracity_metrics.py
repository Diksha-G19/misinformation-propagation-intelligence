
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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# Proportion of all posts that are disconnected
df["disconnected_post_ratio"] = (
    df["disconnected_post_count"]
    / df["cascade_size"].replace(0, pd.NA)
)

# Proportion of reactions reachable from the source post
df["reachable_reaction_ratio"] = (
    df["reachable_reaction_count"]
    / df["reaction_count"].replace(0, pd.NA)
)

output_file = (
    OUTPUT_DIR / "thread_metrics_with_veracity_ratios.csv"
)

df.to_csv(output_file, index=False)

print("=" * 70)
print("DERIVED VERACITY METRICS")
print("=" * 70)

print("\nNew columns:")
print(
    df[
        [
            "disconnected_post_ratio",
            "reachable_reaction_ratio"
        ]
    ].describe().round(4).to_string()
)

print("\nMissing values:")
print(
    df[
        [
            "disconnected_post_ratio",
            "reachable_reaction_ratio"
        ]
    ].isna().sum().to_string()
)

print("\nSaved:", output_file)
print("=" * 70)
