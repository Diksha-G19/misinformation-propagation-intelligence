
import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "all-rnr-annotated-threads"
)

OUTPUT_DIR = PROJECT_DIR / "outputs" / "eda"

posts = pd.read_csv(
    PROJECT_DIR / "data" / "processed" / "posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

edges = pd.read_csv(
    PROJECT_DIR / "data" / "processed" / "propagation_edges.csv",
    dtype=str
)

# Remove duplicated source/reaction representations
posts = posts.drop_duplicates(
    subset=["thread_id", "post_id"],
    keep="first"
)

# Find reaction IDs not represented in graph
results = []

for thread_id, group in posts.groupby("thread_id"):

    thread_edges = edges[
        edges["thread_id"] == thread_id
    ]

    graph_nodes = (
        set(thread_edges["source_id"])
        | set(thread_edges["target_id"])
    )

    graph_nodes.update(
        group.loc[
            group["post_type"] == "source",
            "post_id"
        ]
    )

    missing = group[
        (group["post_type"] == "reaction")
        & (~group["post_id"].isin(graph_nodes))
    ]

    for _, row in missing.iterrows():

        results.append({
            "thread_id": thread_id,
            "reaction_id": row["post_id"]
        })

missing_df = pd.DataFrame(results)

print("Missing reactions:", len(missing_df))

# Inspect up to 10 missing reaction records
print("\nSAMPLE MISSING REACTIONS")

for _, row in missing_df.head(10).iterrows():

    thread_id = row["thread_id"]
    reaction_id = row["reaction_id"]

    thread_dir = None

    for event in DATA_DIR.iterdir():

        if not event.is_dir() or event.name.startswith("._"):
            continue

        for category in ["rumours", "non-rumours"]:

            candidate = event / category / thread_id

            if candidate.is_dir():
                thread_dir = candidate
                break

        if thread_dir:
            break

    if not thread_dir:
        continue

    reaction_file = (
        thread_dir
        / "reactions"
        / f"{reaction_id}.json"
    )

    if not reaction_file.exists():
        continue

    with open(reaction_file, encoding="utf-8") as f:
        reaction = json.load(f)

    print("\nReaction ID:", reaction_id)
    print("Parent ID:", reaction.get("in_reply_to_status_id"))
    print("Text:", reaction.get("text", "")[:150])

print("\nInspection completed.")
