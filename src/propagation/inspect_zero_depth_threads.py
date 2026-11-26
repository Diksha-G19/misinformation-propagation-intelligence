
import pandas as pd
import networkx as nx
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "propagation"

metrics = pd.read_csv(
    OUTPUT_DIR / "thread_propagation_metrics.csv",
    dtype={"thread_id": str, "source_post_id": str}
)

posts = pd.read_csv(
    DATA_DIR / "posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

edges = pd.read_csv(
    DATA_DIR / "propagation_edges.csv",
    dtype={
        "thread_id": str,
        "source_id": str,
        "target_id": str
    }
)

# Identify threads with reactions but zero propagation depth
problem_threads = metrics[
    (metrics["reaction_count"] > 0) &
    (metrics["propagation_depth"] == 0)
]

print("=" * 70)
print("ZERO-DEPTH THREAD INVESTIGATION")
print("=" * 70)

results = []

for _, row in problem_threads.iterrows():

    thread_id = row["thread_id"]
    source_id = row["source_post_id"]

    tp = posts[posts["thread_id"] == thread_id]
    te = edges[edges["thread_id"] == thread_id]

    G = nx.DiGraph()

    G.add_nodes_from(tp["post_id"].unique())

    G.add_edges_from(
        zip(te["source_id"], te["target_id"])
    )

    reachable = (
        nx.descendants(G, source_id) |
        {source_id}
        if source_id in G else set()
    )

    reaction_ids = set(
        tp.loc[
            tp["post_type"] == "reaction",
            "post_id"
        ]
    )

    reachable_reactions = reaction_ids.intersection(reachable)
    unreachable_reactions = reaction_ids - reachable

    result = {
        "thread_id": thread_id,
        "event": row["event"],
        "veracity_label": row["veracity_label"],
        "reaction_count": len(reaction_ids),
        "edge_count": len(te),
        "reachable_reactions": len(reachable_reactions),
        "unreachable_reactions": len(unreachable_reactions),
        "graph_components": nx.number_weakly_connected_components(G)
    }

    results.append(result)

    print("\nThread:", thread_id)
    print("Event:", row["event"])
    print("Veracity:", row["veracity_label"])
    print("Reactions:", len(reaction_ids))
    print("Edges:", len(te))
    print("Reachable reactions:", len(reachable_reactions))
    print("Unreachable reactions:", len(unreachable_reactions))
    print("Weakly connected components:", result["graph_components"])

    if len(te) > 0:
        print("\nSample edges:")
        print(te.head(5).to_string(index=False))

    if unreachable_reactions:
        print("\nSample unreachable reaction IDs:")
        print(list(unreachable_reactions)[:5])

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_DIR / "zero_depth_thread_investigation.csv",
    index=False
)

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Threads investigated:", len(result_df))
print("Saved:", OUTPUT_DIR / "zero_depth_thread_investigation.csv")
print("=" * 70)
