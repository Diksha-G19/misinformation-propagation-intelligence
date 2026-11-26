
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

# All nodes represented in the graph
graph_nodes = (
    set(zip(edges["thread_id"], edges["source_id"])) |
    set(zip(edges["thread_id"], edges["target_id"]))
)

# Include source tweets as thread roots
source_nodes = set(
    zip(
        posts.loc[posts["post_type"] == "source", "thread_id"],
        posts.loc[posts["post_type"] == "source", "post_id"]
    )
)

graph_nodes.update(source_nodes)

# Identify posts not represented in the graph
posts["graph_key"] = list(
    zip(posts["thread_id"], posts["post_id"])
)

isolated = posts[
    ~posts["graph_key"].isin(graph_nodes)
].copy()

print("\nISOLATED POST ANALYSIS")
print("=" * 50)

print("Total isolated posts:", len(isolated))

print("\nPost type distribution:")
print(isolated["post_type"].value_counts())

print("\nEvent distribution:")
print(isolated["event"].value_counts())

print("\nSample isolated posts:")
print(
    isolated[
        ["post_id", "thread_id", "event", "post_type", "text"]
    ].head(10).to_string(index=False)
)

# Save for further inspection
output_file = DATA_DIR / "isolated_posts.csv"

isolated.drop(columns=["graph_key"]).to_csv(
    output_file,
    index=False
)

print("\nSaved to:", output_file)
