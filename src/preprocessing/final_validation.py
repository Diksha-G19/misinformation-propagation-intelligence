
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"

posts = pd.read_csv(
    DATA_DIR / "posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

edges = pd.read_csv(
    DATA_DIR / "propagation_edges.csv",
    dtype=str
)

metadata = pd.read_csv(
    DATA_DIR / "thread_metadata.csv",
    dtype={"thread_id": str}
)

# 1. Duplicate checks
duplicate_posts = posts.duplicated(
    subset=["thread_id", "post_id"]
).sum()

duplicate_edges = edges.duplicated(
    subset=["thread_id", "source_id", "target_id"]
).sum()

# 2. Reaction label checks
label_columns = [
    "is_rumour",
    "misinformation",
    "true",
    "veracity_label"
]

reactions = posts[posts["post_type"] == "reaction"]

reaction_label_count = (
    reactions[label_columns].notna().any(axis=1).sum()
)

# 3. Graph endpoint validation
post_lookup = set(
    zip(posts["thread_id"], posts["post_id"])
)

source_lookup = set(
    zip(
        posts.loc[
            posts["post_type"] == "source",
            "thread_id"
        ],
        posts.loc[
            posts["post_type"] == "source",
            "post_id"
        ]
    )
)

graph_nodes = (
    set(zip(edges["thread_id"], edges["source_id"])) |
    set(zip(edges["thread_id"], edges["target_id"]))
)

graph_nodes.update(source_lookup)

missing_graph_posts = post_lookup - graph_nodes
unmatched_graph_nodes = graph_nodes - post_lookup

# 4. Detection dataset eligibility
detection = posts[
    (posts["post_type"] == "source") &
    (posts["veracity_label"] != "unknown")
].copy()

# 5. Thread ID consistency
post_threads = set(posts["thread_id"])
metadata_threads = set(metadata["thread_id"])

print("\nFINAL DATASET VALIDATION")
print("=" * 50)

print("\nDataset sizes")
print("Posts:", len(posts))
print("Edges:", len(edges))
print("Threads:", len(metadata))

print("\nDuplicate checks")
print("Duplicate posts:", duplicate_posts)
print("Duplicate edges:", duplicate_edges)

print("\nLabel checks")
print("Reaction rows with labels:", reaction_label_count)
print("Detection-eligible source tweets:", len(detection))

print("\nGraph checks")
print("Posts missing from graph:", len(missing_graph_posts))
print("Graph nodes without post records:", len(unmatched_graph_nodes))

print("\nThread consistency")
print("Posts without metadata:", len(post_threads - metadata_threads))
print("Metadata without posts:", len(metadata_threads - post_threads))

print("\nDetection label distribution")
print(detection["veracity_label"].value_counts())

print("\nValidation completed.")
