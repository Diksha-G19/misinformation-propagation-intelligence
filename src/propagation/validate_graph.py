
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

POSTS_PATH = BASE_DIR / "data/processed/posts.csv"
EDGES_PATH = BASE_DIR / "data/processed/propagation_edges.csv"

# Read IDs as strings to ensure consistent matching
posts = pd.read_csv(POSTS_PATH, dtype={"post_id": str, "thread_id": str})
edges = pd.read_csv(
    EDGES_PATH,
    dtype={
        "thread_id": str,
        "source_id": str,
        "target_id": str
    }
)

print("=" * 65)
print("PROPAGATION GRAPH INTEGRITY VALIDATION")
print("=" * 65)

# --------------------------------------------------
# 1. BASIC COUNTS
# --------------------------------------------------

print("\n1. BASIC COUNTS")

print("Total posts:", len(posts))
print("Total edges:", len(edges))
print("Unique post IDs:", posts["post_id"].nunique())
print("Unique edge threads:", edges["thread_id"].nunique())

# --------------------------------------------------
# 2. CHECK EDGE ENDPOINTS
# --------------------------------------------------

print("\n2. EDGE ENDPOINT VALIDATION")

post_ids = set(posts["post_id"])

source_exists = edges["source_id"].isin(post_ids)
target_exists = edges["target_id"].isin(post_ids)

print("Source endpoints found:", source_exists.sum())
print("Source endpoints missing:", (~source_exists).sum())

print("Target endpoints found:", target_exists.sum())
print("Target endpoints missing:", (~target_exists).sum())

# --------------------------------------------------
# 3. CHECK SAME-THREAD RELATIONSHIPS
# --------------------------------------------------

print("\n3. THREAD CONSISTENCY")

post_thread_map = posts.set_index("post_id")["thread_id"]

source_threads = edges["source_id"].map(post_thread_map)
target_threads = edges["target_id"].map(post_thread_map)

source_thread_match = source_threads == edges["thread_id"]
target_thread_match = target_threads == edges["thread_id"]

print("Source thread matches:", source_thread_match.sum())
print("Source thread mismatches:", (~source_thread_match).sum())

print("Target thread matches:", target_thread_match.sum())
print("Target thread mismatches:", (~target_thread_match).sum())

# --------------------------------------------------
# 4. CHECK SELF-LOOPS
# --------------------------------------------------

print("\n4. SELF-LOOP CHECK")

self_loops = edges["source_id"] == edges["target_id"]

print("Self-loop edges:", self_loops.sum())

# --------------------------------------------------
# 5. CHECK EDGE DIRECTION USING TIMESTAMPS
# --------------------------------------------------

print("\n5. TIMESTAMP ORDER VALIDATION")

posts["parsed_timestamp"] = pd.to_datetime(
    posts["timestamp"],
    errors="coerce",
    utc=True
)

post_time_map = posts.set_index("post_id")["parsed_timestamp"]

source_times = edges["source_id"].map(post_time_map)
target_times = edges["target_id"].map(post_time_map)

valid_times = source_times.notna() & target_times.notna()

# If source_id is the parent and target_id is the reply,
# source timestamp should not be later than target timestamp.
time_order_valid = (
    source_times[valid_times] <= target_times[valid_times]
)

print("Edges with valid timestamps:", valid_times.sum())
print("Chronologically valid edges:", time_order_valid.sum())
print("Chronological violations:", (~time_order_valid).sum())

# Show a few violations for inspection
violations = edges.loc[
    time_order_valid.index[~time_order_valid]
].copy()

if not violations.empty:
    violations["source_time"] = source_times.loc[violations.index]
    violations["target_time"] = target_times.loc[violations.index]

    print("\nSample chronological violations:")
    print(violations.head(5).to_string(index=False))

# --------------------------------------------------
# 6. THREAD-LEVEL EDGE SUMMARY
# --------------------------------------------------

print("\n6. THREAD-LEVEL EDGE SUMMARY")

edge_summary = edges.groupby("thread_id").size()

print("Threads represented in edges:", len(edge_summary))
print("Average edges per represented thread:", round(edge_summary.mean(), 2))
print("Maximum edges in a thread:", edge_summary.max())
print("Minimum edges in a thread:", edge_summary.min())

# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION COMPLETED")
print("=" * 65)

print("Total edge records:", len(edges))
print("Missing source endpoints:", (~source_exists).sum())
print("Missing target endpoints:", (~target_exists).sum())
print("Cross-thread source mismatches:", (~source_thread_match).sum())
print("Cross-thread target mismatches:", (~target_thread_match).sum())
print("Self-loops:", self_loops.sum())
print("Chronological violations:", (~time_order_valid).sum())

