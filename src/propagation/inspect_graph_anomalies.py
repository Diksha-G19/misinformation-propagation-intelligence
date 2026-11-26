
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

posts = pd.read_csv(
    BASE_DIR / "data/processed/posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

edges = pd.read_csv(
    BASE_DIR / "data/processed/propagation_edges.csv",
    dtype={
        "thread_id": str,
        "source_id": str,
        "target_id": str
    }
)

metadata = pd.read_csv(
    BASE_DIR / "data/processed/thread_metadata.csv",
    dtype={"thread_id": str}
)

post_ids = set(posts["post_id"])

# -----------------------------------------
# 1. IDENTIFY DANGLING EDGE
# -----------------------------------------

print("\n1. DANGLING EDGE")

missing_target_edges = edges[
    ~edges["target_id"].isin(post_ids)
]

print("Missing target edge count:", len(missing_target_edges))

print(missing_target_edges.to_string(index=False))

# -----------------------------------------
# 2. INSPECT SOURCE AND THREAD
# -----------------------------------------

if not missing_target_edges.empty:

    for _, edge in missing_target_edges.iterrows():

        print("\nMissing target ID:", edge["target_id"])
        print("Thread ID:", edge["thread_id"])

        print("\nSource post:")
        print(
            posts[
                posts["post_id"] == edge["source_id"]
            ][["post_id", "thread_id", "text", "timestamp"]]
            .to_string(index=False)
        )

# -----------------------------------------
# 3. IDENTIFY THREADS WITHOUT EDGES
# -----------------------------------------

print("\n2. THREADS WITHOUT EDGES")

edge_thread_ids = set(edges["thread_id"])
metadata_thread_ids = set(metadata["thread_id"])

no_edge_threads = metadata[
    ~metadata["thread_id"].isin(edge_thread_ids)
]

print("Total metadata threads:", len(metadata))
print("Threads without edges:", len(no_edge_threads))

print("\nThread category distribution:")
print(no_edge_threads["category"].value_counts(dropna=False))

print("\nThread veracity distribution:")
print(no_edge_threads["veracity_label"].value_counts(dropna=False))

# -----------------------------------------
# 4. CHECK WHETHER THEY HAVE REACTIONS
# -----------------------------------------

no_edge_thread_ids = set(no_edge_threads["thread_id"])

no_edge_posts = posts[
    posts["thread_id"].isin(no_edge_thread_ids)
]

print("\nPost types in threads without edges:")
print(no_edge_posts["post_type"].value_counts())

print("\nSample edge-free threads:")
print(
    no_edge_threads[
        ["thread_id", "event", "category",
         "total_posts", "reaction_count", "edge_count"]
    ].head(10).to_string(index=False)
)

# -----------------------------------------
# 5. CHECK METADATA COUNTS
# -----------------------------------------

print("\n3. METADATA CONSISTENCY")

print(
    "Metadata threads missing from posts:",
    len(metadata_thread_ids - set(posts["thread_id"]))
)

print(
    "Post threads missing from metadata:",
    len(set(posts["thread_id"]) - metadata_thread_ids)
)

print("\nInspection completed.")

