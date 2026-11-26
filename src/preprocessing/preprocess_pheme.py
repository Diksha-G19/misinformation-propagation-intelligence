
import json
import pandas as pd

from pathlib import Path
from collections import defaultdict, deque


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR / "data" / "raw" / "all-rnr-annotated-threads"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def load_json(path):

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError
    ):

        print("Could not read:", path)
        return {}


def normalize_binary(value):

    if value is None:
        return None

    value = str(value).strip().lower()

    if value in ("1", "true"):
        return 1

    if value in ("0", "false"):
        return 0

    return None


def get_veracity_label(annotation):

    is_rumour = str(
        annotation.get("is_rumour", "")
    ).strip().lower()

    misinformation = normalize_binary(
        annotation.get("misinformation")
    )

    true_label = normalize_binary(
        annotation.get("true")
    )

    if is_rumour in ("non-rumour", "nonrumour"):
        return "non-rumour"

    if is_rumour != "rumour":
        return "unknown"

    # Contradictory annotations
    if misinformation == 1 and true_label == 1:
        return "conflict"

    # Rumour classified as misinformation
    if misinformation == 1:
        return "false"

    # Rumour classified as true
    if true_label == 1:
        return "true"

    # Neither true nor misinformation
    if misinformation == 0 and true_label == 0:
        return "unverified"

    # Audited PHEME annotation assumption
    if misinformation == 0 and true_label is None:
        return "unverified"

    return "unknown"


def get_tweet_id(data, file_path):

    return str(
        data.get("id_str")
        or data.get("id")
        or file_path.stem
    )


def is_valid_json_file(file_path):

    return (
        file_path.is_file()
        and file_path.suffix.lower() == ".json"
        and not file_path.name.startswith("._")
    )


# ==================================================
# 3. PROPAGATION TREE EXTRACTION
# ==================================================

def extract_edges(parent_id, children, edges):

    if not isinstance(children, dict):
        return

    for child_id, descendants in children.items():

        child_id = str(child_id)

        edges.add((str(parent_id), child_id))

        extract_edges(
            child_id,
            descendants,
            edges
        )


def calculate_depth(source_ids, edges):

    adjacency = defaultdict(list)

    for parent, child in edges:
        adjacency[parent].append(child)

    depth_map = {}
    queue = deque()

    for source_id in source_ids:

        if source_id not in depth_map:
            depth_map[source_id] = 0
            queue.append(source_id)

    while queue:

        current = queue.popleft()

        for child in adjacency[current]:

            if child not in depth_map:

                depth_map[child] = depth_map[current] + 1
                queue.append(child)

    return depth_map


# ==================================================
# 4. DATA STORAGE
# ==================================================

posts = []
all_edges = []
thread_metadata = []

total_threads = 0

total_structure_edges = 0
total_discarded_structure_edges = 0
total_recovered_edges = 0

events = sorted(
    p for p in DATA_DIR.iterdir()
    if p.is_dir() and not p.name.startswith("._")
)

print("=" * 65)
print("PHEME DATASET PREPROCESSING")
print("=" * 65)


# ==================================================
# 5. PROCESS EACH EVENT
# ==================================================

for event in events:

    print(f"\nProcessing event: {event.name}")

    for category in ["rumours", "non-rumours"]:

        category_dir = event / category

        if not category_dir.exists():
            continue

        for thread_dir in sorted(category_dir.iterdir()):

            if not thread_dir.is_dir():
                continue

            if thread_dir.name.startswith("._"):
                continue

            total_threads += 1

            thread_id = thread_dir.name

            annotation = load_json(
                thread_dir / "annotation.json"
            )

            structure = load_json(
                thread_dir / "structure.json"
            )

            # --------------------------------------
            # THREAD-LEVEL ANNOTATIONS
            # --------------------------------------

            is_rumour = annotation.get("is_rumour")

            misinformation = normalize_binary(
                annotation.get("misinformation")
            )

            true_label = normalize_binary(
                annotation.get("true")
            )

            veracity_label = get_veracity_label(annotation)

            source_ids = []
            reaction_ids = []
            reaction_parent_records = []

            # --------------------------------------
            # SOURCE TWEETS
            # --------------------------------------

            source_dir = thread_dir / "source-tweets"

            source_files = (
                sorted(
                    file for file in source_dir.iterdir()
                    if is_valid_json_file(file)
                )
                if source_dir.exists()
                else []
            )

            for file in source_files:

                tweet = load_json(file)

                if not tweet:
                    continue

                tweet_id = get_tweet_id(tweet, file)

                source_ids.append(tweet_id)

                user = tweet.get("user") or {}

                posts.append({

                    "post_id": tweet_id,
                    "thread_id": thread_id,
                    "event": event.name,
                    "text": tweet.get("text", ""),
                    "timestamp": tweet.get("created_at"),

                    "user_id": str(
                        user.get("id_str")
                        or user.get("id")
                        or ""
                    ),

                    "post_type": "source",

                    # Labels belong only to source posts
                    "is_rumour": is_rumour,
                    "misinformation": misinformation,
                    "true": true_label,
                    "veracity_label": veracity_label

                })

            # --------------------------------------
            # REACTION TWEETS
            # --------------------------------------

            reaction_dir = thread_dir / "reactions"

            reaction_files = (
                sorted(
                    file for file in reaction_dir.iterdir()
                    if is_valid_json_file(file)
                )
                if reaction_dir.exists()
                else []
            )

            for file in reaction_files:

                reaction = load_json(file)

                if not reaction:
                    continue

                tweet_id = get_tweet_id(reaction, file)

                reaction_ids.append(tweet_id)

                user = reaction.get("user") or {}

                # Prefer the string ID where available
                parent_id = (
                    reaction.get("in_reply_to_status_id_str")
                    or reaction.get("in_reply_to_status_id")
                )

                if parent_id is not None:
                    parent_id = str(parent_id)

                reaction_parent_records.append({

                    "reaction_id": tweet_id,
                    "parent_id": parent_id

                })

                posts.append({

                    "post_id": tweet_id,
                    "thread_id": thread_id,
                    "event": event.name,
                    "text": reaction.get("text", ""),
                    "timestamp": reaction.get("created_at"),

                    "user_id": str(
                        user.get("id_str")
                        or user.get("id")
                        or ""
                    ),

                    "post_type": "reaction",

                    # Reaction labels are unavailable
                    "is_rumour": None,
                    "misinformation": None,
                    "true": None,
                    "veracity_label": None

                })

            # --------------------------------------
            # PROPAGATION EDGES
            # --------------------------------------

            thread_edges = set()

            # All available post IDs in this thread
            available_ids = set(source_ids + reaction_ids)

            # A. Extract original structure.json edges
            raw_structure_edges = set()

            for root_id, children in structure.items():

                root_id = str(root_id)

                extract_edges(
                    root_id,
                    children,
                    raw_structure_edges
                )

            structure_edge_count = len(raw_structure_edges)

            total_structure_edges += structure_edge_count

            # B. Validate original structure edges
            # Retain only edges whose endpoints exist
            # in this same thread.

            thread_edges = {

                (parent_id, child_id)

                for parent_id, child_id in raw_structure_edges

                if (

                    parent_id in available_ids
                    and child_id in available_ids
                    and parent_id != child_id

                )

            }

            discarded_structure_count = (
                structure_edge_count - len(thread_edges)
            )

            total_discarded_structure_edges += (
                discarded_structure_count
            )

            # C. Recover relationships from reaction JSON

            recovered_count = 0

            for record in reaction_parent_records:

                parent_id = record["parent_id"]
                reaction_id = record["reaction_id"]

                if (

                    parent_id is not None
                    and parent_id in available_ids
                    and reaction_id in available_ids
                    and parent_id != reaction_id

                ):

                    edge = (parent_id, reaction_id)

                    if edge not in thread_edges:

                        thread_edges.add(edge)

                        recovered_count += 1

            total_recovered_edges += recovered_count

            # --------------------------------------
            # SAVE FINAL THREAD EDGES
            # --------------------------------------

            for parent_id, child_id in sorted(thread_edges):

                all_edges.append({

                    "thread_id": thread_id,
                    "event": event.name,
                    "source_id": parent_id,
                    "target_id": child_id

                })

            # --------------------------------------
            # THREAD STATISTICS
            # --------------------------------------

            # Deduplicate IDs within the thread
            unique_source_ids = set(source_ids)

            # Source records take priority over reaction
            # records when the same ID occurs twice.
            unique_reaction_ids = (
                set(reaction_ids) - unique_source_ids
            )

            total_posts = (
                len(unique_source_ids)
                + len(unique_reaction_ids)
            )

            # Calculate depth using validated edges
            depth_map = calculate_depth(
                unique_source_ids,
                thread_edges
            )

            # Final graph nodes
            graph_nodes = set(unique_source_ids)

            for parent_id, child_id in thread_edges:

                graph_nodes.add(parent_id)
                graph_nodes.add(child_id)

            # Audit raw structure nodes separately.
            raw_graph_nodes = set()

            for parent_id, child_id in raw_structure_edges:

                raw_graph_nodes.add(parent_id)
                raw_graph_nodes.add(child_id)

            unmatched_graph_nodes = (
                raw_graph_nodes - available_ids
            )

            graph_depth = max(
                depth_map.values(),
                default=0
            )

            thread_metadata.append({

                "thread_id": thread_id,
                "event": event.name,
                "category": category,

                "is_rumour": is_rumour,
                "misinformation": misinformation,
                "true": true_label,
                "veracity_label": veracity_label,

                "source_count": len(unique_source_ids),
                "reaction_count": len(unique_reaction_ids),
                "total_posts": total_posts,

                "edge_count": len(thread_edges),
                "graph_node_count": len(graph_nodes),
                "propagation_depth": graph_depth,

                "structure_edge_count": structure_edge_count,
                "discarded_structure_edges": discarded_structure_count,
                "recovered_edges": recovered_count,

                "unmatched_graph_nodes": len(
                    unmatched_graph_nodes
                )

            })


# ==================================================
# 6. CREATE DATAFRAMES
# ==================================================

posts_df = pd.DataFrame(posts)

edges_df = pd.DataFrame(all_edges)

metadata_df = pd.DataFrame(thread_metadata)


# ==================================================
# 7. DEDUPLICATE POSTS
# ==================================================

original_post_count = len(posts_df)

# Source records were appended before reaction records,
# so keep="first" retains source when IDs are duplicated.

posts_df = posts_df.drop_duplicates(
    subset=["thread_id", "post_id"],
    keep="first"
).copy()

duplicates_removed = (
    original_post_count - len(posts_df)
)


# ==================================================
# 8. FINAL GRAPH DEDUPLICATION
# ==================================================

original_edge_count = len(edges_df)

edges_df = edges_df.drop_duplicates(
    subset=["thread_id", "source_id", "target_id"]
).copy()

duplicate_edges_removed = (
    original_edge_count - len(edges_df)
)


# ==================================================
# 9. SAVE CSV FILES
# ==================================================

posts_df.to_csv(
    OUTPUT_DIR / "posts.csv",
    index=False,
    encoding="utf-8-sig"
)

edges_df.to_csv(
    OUTPUT_DIR / "propagation_edges.csv",
    index=False,
    encoding="utf-8-sig"
)

metadata_df.to_csv(
    OUTPUT_DIR / "thread_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==================================================
# 10. PREPROCESSING SUMMARY
# ==================================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print("Total events:", len(events))
print("Total threads:", total_threads)

print("\nPOST STATISTICS")
print("----------------")

print("Original post records:", original_post_count)
print("Duplicate records removed:", duplicates_removed)
print("Final unique posts:", len(posts_df))

print("\nPOST TYPE DISTRIBUTION")
print("----------------")

print(posts_df["post_type"].value_counts())

print("\nLABEL DISTRIBUTION")
print("----------------")

print(
    metadata_df["veracity_label"].value_counts(
        dropna=False
    )
)

print("\nREACTION LABEL VALIDATION")
print("----------------")

print(
    "Reaction rows with labels:",

    posts_df.loc[
        posts_df["post_type"] == "reaction",
        [
            "is_rumour",
            "misinformation",
            "true",
            "veracity_label"
        ]
    ].notna().any(axis=1).sum()
)

print("\nGRAPH STATISTICS")
print("----------------")

print("Raw structure edges:", total_structure_edges)

print(
    "Discarded invalid structure edges:",
    total_discarded_structure_edges
)

print("Recovered edges:", total_recovered_edges)

print("Duplicate edges removed:", duplicate_edges_removed)

print("Final validated edges:", len(edges_df))

print(
    "Unmatched raw graph nodes:",
    metadata_df["unmatched_graph_nodes"].sum()
)

print("\nEVENT-WISE THREAD DISTRIBUTION")
print("----------------")

print(metadata_df.groupby("event").size())

print("\nMISSING POST TEXT")
print("----------------")

print("Missing post text:", posts_df["text"].isna().sum())

print(
    "Empty post text:",
    posts_df["text"].fillna("").str.strip().eq("").sum()
)

print("\nGENERATED FILES")
print("----------------")

for file in OUTPUT_DIR.glob("*.csv"):

    print(
        file.name,
        "->",
        round(file.stat().st_size / (1024 * 1024), 2),
        "MB"
    )

print("\nOutput directory:", OUTPUT_DIR)

print("\nPreprocessing pipeline finished successfully.")
