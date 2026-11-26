
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

EDGES_FILE = PROJECT_DIR / "data" / "processed" / "propagation_edges.csv"
POSTS_FILE = PROJECT_DIR / "data" / "processed" / "posts.csv"
AUDIT_FILE = PROJECT_DIR / "outputs" / "eda" / "missing_edge_audit.csv"

# Load files
edges = pd.read_csv(EDGES_FILE, dtype=str)
posts = pd.read_csv(POSTS_FILE, dtype=str)
audit = pd.read_csv(AUDIT_FILE, dtype=str)

original_count = len(edges)

# Select only recoverable relationships
recoverable = audit[
    audit["status"] == "parent_found_in_same_thread"
].copy()

# Create recovered edges
new_edges = pd.DataFrame({
    "thread_id": recoverable["thread_id"],
    "source_id": recoverable["parent_id"],
    "target_id": recoverable["reaction_id"]
})

# Retrieve event name for each thread
thread_events = (
    posts[["thread_id", "event"]]
    .drop_duplicates(subset=["thread_id"])
)

new_edges = new_edges.merge(
    thread_events,
    on="thread_id",
    how="left"
)

# Match the original CSV column order
new_edges = new_edges[edges.columns]

# Combine original and recovered edges
combined = pd.concat(
    [edges, new_edges],
    ignore_index=True
)

# Remove duplicate relationships
combined = combined.drop_duplicates(
    subset=["thread_id", "source_id", "target_id"]
)

# Save updated graph
combined.to_csv(EDGES_FILE, index=False)

print("\nEDGE RECOVERY SUMMARY")
print("---------------------")
print("Original edges:", original_count)
print("Candidate recovered edges:", len(new_edges))
print("Final edges:", len(combined))
print("New unique edges:", len(combined) - original_count)
print("Duplicate edges:", 
      original_count + len(new_edges) - len(combined))
print("Missing event values:", combined["event"].isna().sum())

print("\nUpdated file:", EDGES_FILE)
