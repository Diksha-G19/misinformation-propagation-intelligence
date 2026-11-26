
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "propagation"

metrics = pd.read_csv(
    OUTPUT_DIR / "thread_propagation_metrics.csv"
)

centrality = pd.read_csv(
    OUTPUT_DIR / "post_centrality_metrics.csv"
)

posts = pd.read_csv(DATA_DIR / "posts.csv")
edges = pd.read_csv(DATA_DIR / "propagation_edges.csv")

print("=" * 65)
print("FINAL PROPAGATION METRICS VALIDATION")
print("=" * 65)

# 1. Record counts
print("\n1. RECORD COUNTS")

print("Threads:", len(metrics))
print("Unique threads:", metrics["thread_id"].nunique())
print("Centrality records:", len(centrality))
print("Original posts:", len(posts))
print("Original edges:", len(edges))

# 2. Count reconciliation
print("\n2. COUNT RECONCILIATION")

checks = {
    "Cascade size": (
        metrics["cascade_size"].sum(),
        len(posts)
    ),
    "Reaction count": (
        metrics["reaction_count"].sum(),
        (posts["post_type"] == "reaction").sum()
    ),
    "Edge count": (
        metrics["edge_count"].sum(),
        len(edges)
    ),
    "Centrality records": (
        len(centrality),
        len(posts)
    )
}

for name, (actual, expected) in checks.items():
    print(
        f"{name}: {actual} | Expected: {expected} | "
        f"{'PASS' if actual == expected else 'FAIL'}"
    )

# 3. Reachability reconciliation
print("\n3. REACHABILITY VALIDATION")

reachability_check = (
    metrics["reachable_post_count"]
    + metrics["disconnected_post_count"]
)

print(
    "Reachable + disconnected = cascade size:",
    (reachability_check == metrics["cascade_size"]).all()
)

print(
    "Reachable reactions <= total reactions:",
    (
        metrics["reachable_reaction_count"]
        <= metrics["reaction_count"]
    ).all()
)

print(
    "Reachable posts >= reachable reactions:",
    (
        metrics["reachable_post_count"]
        >= metrics["reachable_reaction_count"]
    ).all()
)

print(
    "Disconnected posts non-negative:",
    (metrics["disconnected_post_count"] >= 0).all()
)

# 4. Timing metrics
print("\n4. TIMING METRICS")

timing_columns = [
    "observed_response_time_minutes",
    "observed_thread_duration_hours",
    "reachable_response_time_minutes",
    "reachable_cascade_duration_hours"
]

print(metrics[timing_columns].isna().sum())

for column in timing_columns:
    valid = metrics[column].dropna()
    print(
        f"{column}: negative values = "
        f"{(valid < 0).sum()}"
    )

# 5. Structural checks
print("\n5. STRUCTURAL CHECKS")

print(
    "Negative propagation depths:",
    (metrics["propagation_depth"] < 0).sum()
)

print(
    "Negative maximum breadth:",
    (metrics["maximum_breadth"] < 0).sum()
)

print(
    "Duplicate thread rows:",
    metrics["thread_id"].duplicated().sum()
)

print(
    "Duplicate centrality records:",
    centrality.duplicated(
        subset=["thread_id", "post_id"]
    ).sum()
)

# 6. Disconnected-post summary
print("\n6. DISCONNECTED POST SUMMARY")

print(
    "Threads with disconnected posts:",
    (metrics["disconnected_post_count"] > 0).sum()
)

print(
    "Total disconnected posts:",
    metrics["disconnected_post_count"].sum()
)

print(
    "Threads with zero propagation depth:",
    (metrics["propagation_depth"] == 0).sum()
)

# 7. Final result
print("\n7. FINAL STATUS")

all_counts_match = all(
    actual == expected
    for actual, expected in checks.values()
)

all_reachability_valid = (
    (reachability_check == metrics["cascade_size"]).all()
    and (
        metrics["reachable_reaction_count"]
        <= metrics["reaction_count"]
    ).all()
    and (
        metrics["reachable_post_count"]
        >= metrics["reachable_reaction_count"]
    ).all()
    and (metrics["disconnected_post_count"] >= 0).all()
)

all_timing_valid = all(
    (metrics[column].dropna() >= 0).all()
    for column in timing_columns
)

if (
    all_counts_match
    and all_reachability_valid
    and all_timing_valid
    and metrics["thread_id"].is_unique
    and not centrality.duplicated(
        subset=["thread_id", "post_id"]
    ).any()
):
    print("ALL VALIDATION CHECKS PASSED")
else:
    print("SOME CHECKS FAILED - INVESTIGATION REQUIRED")

print("=" * 65)
