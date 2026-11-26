
import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "raw" / "all-rnr-annotated-threads"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "eda"

posts = pd.read_csv(
    PROCESSED_DIR / "posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

edges = pd.read_csv(
    PROCESSED_DIR / "propagation_edges.csv",
    dtype=str
)

# Remove duplicate source/reaction records within the same thread
posts = posts.drop_duplicates(
    subset=["thread_id", "post_id"],
    keep="first"
)

# Build a lookup of all available posts in each thread
thread_post_ids = {
    thread_id: set(group["post_id"])
    for thread_id, group in posts.groupby("thread_id")
}

# Existing graph nodes
graph_nodes = {}

for thread_id, group in edges.groupby("thread_id"):
    graph_nodes[thread_id] = (
        set(group["source_id"]) |
        set(group["target_id"])
    )

# Include source tweets even if they have no edges
for thread_id, group in posts.groupby("thread_id"):
    graph_nodes.setdefault(thread_id, set())
    graph_nodes[thread_id].update(
        group.loc[group["post_type"] == "source", "post_id"]
    )

results = []

for thread_id, group in posts.groupby("thread_id"):

    existing_nodes = graph_nodes.get(thread_id, set())

    missing = group[
        (group["post_type"] == "reaction") &
        (~group["post_id"].isin(existing_nodes))
    ]

    if missing.empty:
        continue

    # Find the original thread directory
    thread_dir = None

    for event_dir in DATA_DIR.iterdir():

        if not event_dir.is_dir() or event_dir.name.startswith("._"):
            continue

        for category in ["rumours", "non-rumours"]:
            candidate = event_dir / category / thread_id

            if candidate.is_dir():
                thread_dir = candidate
                break

        if thread_dir:
            break

    if thread_dir is None:
        continue

    for _, row in missing.iterrows():

        reaction_id = row["post_id"]
        reaction_file = (
            thread_dir / "reactions" / f"{reaction_id}.json"
        )

        if not reaction_file.exists():
            continue

        with open(reaction_file, encoding="utf-8") as f:
            reaction = json.load(f)

        parent = reaction.get("in_reply_to_status_id")

        if parent is not None:
            parent = str(parent)

        known_ids = thread_post_ids[thread_id]

        if parent is None:
            status = "no_parent_id"

        elif parent in known_ids:
            status = "parent_found_in_same_thread"

        else:
            status = "parent_not_found_in_same_thread"

        results.append({
            "thread_id": thread_id,
            "reaction_id": reaction_id,
            "parent_id": parent,
            "status": status
        })

result_df = pd.DataFrame(results)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

result_df.to_csv(
    OUTPUT_DIR / "missing_edge_audit.csv",
    index=False
)

print("\nMISSING EDGE AUDIT")
print("------------------")
print("Total missing reactions inspected:", len(result_df))

print("\nParent relationship distribution:")
print(result_df["status"].value_counts())

print("\nRecoverable edges:",
      (result_df["status"] == "parent_found_in_same_thread").sum())

print("\nAudit saved to:")
print(OUTPUT_DIR / "missing_edge_audit.csv")
