
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "eda"

posts = pd.read_csv(DATA_DIR / "posts.csv", dtype={"post_id": str})
edges = pd.read_csv(DATA_DIR / "propagation_edges.csv", dtype=str)
threads = pd.read_csv(DATA_DIR / "thread_metadata.csv")

posts["post_id"] = posts["post_id"].astype(str)
posts["thread_id"] = posts["thread_id"].astype(str)
edges["thread_id"] = edges["thread_id"].astype(str)

print("=" * 65)
print("PHEME DATA QUALITY AUDIT")
print("=" * 65)


# --------------------------------------------------
# 1. DUPLICATE POST ID ANALYSIS
# --------------------------------------------------

print("\n1. DUPLICATE POST ID ANALYSIS")

duplicates = posts[
    posts.duplicated("post_id", keep=False)
].sort_values("post_id")

print("Duplicate rows:", len(duplicates))
print("Unique duplicated IDs:", duplicates["post_id"].nunique())

if not duplicates.empty:

    duplicate_summary = (
        duplicates.groupby("post_id")
        .agg(
            occurrences=("post_id", "size"),
            different_threads=("thread_id", "nunique"),
            post_types=("post_type", "nunique")
        )
        .reset_index()
    )

    print("\nDuplicate ID patterns:")
    print(duplicate_summary["different_threads"].value_counts())

    print("\nSample duplicate records:")
    print(
        duplicates[
            ["post_id", "thread_id", "post_type", "text"]
        ].head(15).to_string(index=False)
    )

    duplicate_summary.to_csv(
        OUTPUT_DIR / "duplicate_id_audit.csv",
        index=False
    )


# --------------------------------------------------
# 2. GRAPH COVERAGE ANALYSIS
# --------------------------------------------------

print("\n2. GRAPH COVERAGE ANALYSIS")

missing_posts = []
missing_graph_nodes = []

for thread_id, group in posts.groupby("thread_id"):

    thread_edges = edges[
        edges["thread_id"] == thread_id
    ]

    post_ids = set(group["post_id"])

    # Include source tweets as graph roots,
    # even when they have no reactions.
    source_ids = set(
        group.loc[
            group["post_type"] == "source",
            "post_id"
        ]
    )

    graph_nodes = (
        set(thread_edges["source_id"])
        | set(thread_edges["target_id"])
        | source_ids
    )

    missing = post_ids - graph_nodes

    extra = graph_nodes - post_ids

    for post_id in missing:

        record = group[group["post_id"] == post_id].iloc[0]

        missing_posts.append({
            "thread_id": thread_id,
            "post_id": post_id,
            "post_type": record["post_type"]
        })

    for node_id in extra:

        missing_graph_nodes.append({
            "thread_id": thread_id,
            "post_id": node_id
        })


missing_df = pd.DataFrame(missing_posts)
extra_df = pd.DataFrame(missing_graph_nodes)

print("Posts missing from graph:", len(missing_df))

if not missing_df.empty:
    print("\nMissing posts by type:")
    print(missing_df["post_type"].value_counts())

print("\nGraph nodes without tweet records:", len(extra_df))

missing_df.to_csv(
    OUTPUT_DIR / "missing_graph_posts.csv",
    index=False
)

extra_df.to_csv(
    OUTPUT_DIR / "unmatched_graph_nodes.csv",
    index=False
)


# --------------------------------------------------
# 3. LABEL NULL ANALYSIS
# --------------------------------------------------

print("\n3. LABEL NULL ANALYSIS")

for column in ["is_rumour", "misinformation",
               "true", "veracity_label"]:

    print(f"\n{column}:")

    print(
        posts.groupby("post_type")[column]
        .apply(lambda x: x.isna().sum())
    )


# --------------------------------------------------
# 4. UNKNOWN LABEL ANALYSIS
# --------------------------------------------------

print("\n4. UNKNOWN LABEL ANALYSIS")

unknown = threads[
    threads["veracity_label"] == "unknown"
]

print("Unknown threads:", len(unknown))

print("\nUnknown annotation combinations:")

print(
    unknown[
        ["is_rumour", "misinformation", "true"]
    ].value_counts(dropna=False)
)

print("\nSample unknown records:")

print(
    unknown[
        ["thread_id", "event", "is_rumour",
         "misinformation", "true"]
    ].head(15).to_string(index=False)
)


# --------------------------------------------------
# 5. FINAL AUDIT SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print("Duplicate post rows:", len(duplicates))
print("Posts missing from graph:", len(missing_df))
print("Unmatched graph nodes:", len(extra_df))
print("Unknown labels:", len(unknown))

print("\nAudit files saved in:", OUTPUT_DIR)
