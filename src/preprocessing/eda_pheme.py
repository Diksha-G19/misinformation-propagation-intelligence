
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

posts = pd.read_csv(DATA_DIR / "posts.csv")
edges = pd.read_csv(DATA_DIR / "propagation_edges.csv")
threads = pd.read_csv(DATA_DIR / "thread_metadata.csv")

print("=" * 65)
print("PHEME EXPLORATORY DATA ANALYSIS")
print("=" * 65)


# ==================================================
# 2. BASIC DATASET INFORMATION
# ==================================================

print("\n1. DATASET OVERVIEW")

print("Total posts:", len(posts))
print("Total edges:", len(edges))
print("Total threads:", len(threads))
print("Total events:", threads["event"].nunique())

print("\nPost types:")
print(posts["post_type"].value_counts())

print("\nVeracity labels:")
print(threads["veracity_label"].value_counts(dropna=False))


# ==================================================
# 3. DATA QUALITY CHECKS
# ==================================================

print("\n2. DATA QUALITY")

print("\nMissing values in posts:")
print(posts.isnull().sum())

print("\nDuplicate post IDs:", posts["post_id"].duplicated().sum())

print("Duplicate edges:",
      edges.duplicated(
          subset=["thread_id", "source_id", "target_id"]
      ).sum())

print("Missing text:",
      posts["text"].isna().sum())

print("Empty text:",
      posts["text"].fillna("").str.strip().eq("").sum())


# ==================================================
# 4. GRAPH RELATIONSHIP VALIDATION
# ==================================================

print("\n3. GRAPH VALIDATION")

posts["post_id"] = posts["post_id"].astype(str)
edges["source_id"] = edges["source_id"].astype(str)
edges["target_id"] = edges["target_id"].astype(str)

# Check each thread independently
graph_results = []

for thread_id, thread_posts in posts.groupby("thread_id"):

    thread_edges = edges[
        edges["thread_id"] == thread_id
    ]

    post_ids = set(thread_posts["post_id"])

    graph_nodes = (
        set(thread_edges["source_id"])
        | set(thread_edges["target_id"])
    )

    missing_from_graph = post_ids - graph_nodes
    missing_from_posts = graph_nodes - post_ids

    graph_results.append({
        "thread_id": thread_id,
        "post_count": len(post_ids),
        "edge_count": len(thread_edges),
        "posts_missing_from_graph": len(missing_from_graph),
        "graph_nodes_missing_from_posts": len(missing_from_posts)
    })

graph_validation = pd.DataFrame(graph_results)

print(
    "Posts missing from propagation graph:",
    graph_validation["posts_missing_from_graph"].sum()
)

print(
    "Graph nodes missing from posts:",
    graph_validation["graph_nodes_missing_from_posts"].sum()
)

graph_validation.to_csv(
    OUTPUT_DIR / "graph_validation.csv",
    index=False
)


# ==================================================
# 5. TEXT ANALYSIS
# ==================================================

print("\n4. TEXT ANALYSIS")

source_posts = posts[
    posts["post_type"] == "source"
].copy()

source_posts["text_length"] = (
    source_posts["text"].fillna("").str.split().str.len()
)

print("\nSource tweet length statistics:")
print(source_posts["text_length"].describe())

source_posts["text_length"].describe().to_csv(
    OUTPUT_DIR / "text_statistics.csv"
)


# ==================================================
# 6. EVENT-WISE ANALYSIS
# ==================================================

print("\n5. EVENT-WISE THREAD DISTRIBUTION")

event_counts = threads.groupby("event").size().sort_values(
    ascending=False
)

print(event_counts)

event_counts.to_csv(
    OUTPUT_DIR / "event_distribution.csv"
)


# ==================================================
# 7. PROPAGATION ANALYSIS
# ==================================================

print("\n6. PROPAGATION STATISTICS")

print("\nThread metadata statistics:")

print(
    threads[
        [
            "source_count",
            "reaction_count",
            "total_posts",
            "edge_count",
            "propagation_depth"
        ]
    ].describe()
)

print("\nLargest propagation threads:")

print(
    threads.sort_values(
        "total_posts",
        ascending=False
    )[
        [
            "thread_id",
            "event",
            "veracity_label",
            "total_posts",
            "edge_count",
            "propagation_depth"
        ]
    ].head(10).to_string(index=False)
)


# ==================================================
# 8. VISUALIZATION 1: VERACITY DISTRIBUTION
# ==================================================

plt.figure(figsize=(9, 5))

threads["veracity_label"].value_counts().plot(
    kind="bar"
)

plt.title("PHEME Veracity Distribution")
plt.xlabel("Veracity Label")
plt.ylabel("Number of Threads")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "veracity_distribution.png")
plt.close()


# ==================================================
# 9. VISUALIZATION 2: EVENT DISTRIBUTION
# ==================================================

plt.figure(figsize=(11, 6))

event_counts.plot(kind="bar")

plt.title("Threads Across Events")
plt.xlabel("Event")
plt.ylabel("Number of Threads")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "event_distribution.png")
plt.close()


# ==================================================
# 10. VISUALIZATION 3: TEXT LENGTH
# ==================================================

plt.figure(figsize=(9, 5))

plt.hist(
    source_posts["text_length"],
    bins=40
)

plt.title("Source Tweet Text Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "text_length_distribution.png")
plt.close()


# ==================================================
# 11. VISUALIZATION 4: PROPAGATION DEPTH
# ==================================================

plt.figure(figsize=(9, 5))

plt.hist(
    threads["propagation_depth"],
    bins=30
)

plt.title("Propagation Depth Distribution")
plt.xlabel("Propagation Depth")
plt.ylabel("Number of Threads")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "propagation_depth.png")
plt.close()


# ==================================================
# 12. VISUALIZATION 5: CASCADE SIZE
# ==================================================

plt.figure(figsize=(9, 5))

plt.hist(
    threads["total_posts"],
    bins=40
)

plt.title("Conversation Cascade Size Distribution")
plt.xlabel("Total Posts")
plt.ylabel("Number of Threads")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "cascade_size.png")
plt.close()


# ==================================================
# 13. SAVE FINAL REPORT
# ==================================================

report = f"""
PHEME DATASET EDA REPORT

Total events: {threads['event'].nunique()}
Total threads: {len(threads)}
Total posts: {len(posts)}
Total propagation edges: {len(edges)}

Missing text: {posts['text'].isna().sum()}
Empty text: {posts['text'].fillna('').str.strip().eq('').sum()}

Duplicate post IDs: {posts['post_id'].duplicated().sum()}

Posts missing from graph:
{graph_validation['posts_missing_from_graph'].sum()}

Graph nodes missing from posts:
{graph_validation['graph_nodes_missing_from_posts'].sum()}

Veracity distribution:
{threads['veracity_label'].value_counts().to_string()}

Post type distribution:
{posts['post_type'].value_counts().to_string()}

Average propagation depth:
{threads['propagation_depth'].mean():.2f}

Average cascade size:
{threads['total_posts'].mean():.2f}
"""

with open(
    OUTPUT_DIR / "eda_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("\n" + "=" * 65)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Reports saved in:", OUTPUT_DIR)

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

