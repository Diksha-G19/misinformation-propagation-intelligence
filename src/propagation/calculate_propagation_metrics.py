
import pandas as pd
import networkx as nx

from pathlib import Path
from collections import Counter


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "propagation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

POSTS_FILE = DATA_DIR / "posts.csv"
EDGES_FILE = DATA_DIR / "propagation_edges.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("PHEME PROPAGATION METRICS")
print("=" * 65)

print("\nLoading processed datasets...")

posts = pd.read_csv(
    POSTS_FILE,
    dtype={
        "post_id": str,
        "thread_id": str,
        "user_id": str
    }
)

edges = pd.read_csv(
    EDGES_FILE,
    dtype={
        "thread_id": str,
        "source_id": str,
        "target_id": str
    }
)

# Normalize IDs
for column in ["post_id", "thread_id"]:
    posts[column] = posts[column].astype(str).str.strip()

for column in ["thread_id", "source_id", "target_id"]:
    edges[column] = edges[column].astype(str).str.strip()

# Parse PHEME timestamps
posts["parsed_timestamp"] = pd.to_datetime(
    posts["timestamp"],
    format="%a %b %d %H:%M:%S %z %Y",
    errors="coerce",
    utc=True
)

print(f"Total posts: {len(posts)}")
print(f"Total edges: {len(edges)}")
print(f"Total threads: {posts['thread_id'].nunique()}")


# ============================================================
# 3. HELPER FUNCTION: CALCULATE THREAD METRICS
# ============================================================

def calculate_thread_metrics(thread_id, thread_posts, thread_edges):

    # --------------------------------------------------------
    # BUILD DIRECTED GRAPH
    # --------------------------------------------------------

    G = nx.DiGraph()

    # Add every post, including isolated posts
    G.add_nodes_from(thread_posts["post_id"].unique())

    # Add observed reply relationships
    G.add_edges_from(
        zip(
            thread_edges["source_id"],
            thread_edges["target_id"]
        )
    )

    # --------------------------------------------------------
    # IDENTIFY SOURCE TWEET
    # --------------------------------------------------------

    source_rows = thread_posts[
        thread_posts["post_type"] == "source"
    ]

    if source_rows.empty:
        return None, []

    source_id = source_rows.iloc[0]["post_id"]

    # --------------------------------------------------------
    # BASIC CASCADE METRICS
    # --------------------------------------------------------

    cascade_size = G.number_of_nodes()

    reaction_rows = thread_posts[
        thread_posts["post_type"] == "reaction"
    ]

    reaction_count = len(reaction_rows)

    edge_count = G.number_of_edges()

    # --------------------------------------------------------
    # REACHABILITY AND PROPAGATION DEPTH
    # --------------------------------------------------------

    if source_id in G:

        distances = nx.single_source_shortest_path_length(
            G,
            source_id
        )

    else:
        distances = {}

    reachable_post_ids = set(distances.keys())

    reachable_post_count = len(reachable_post_ids)

    # Posts not reachable from the source tweet
    disconnected_post_count = (
        cascade_size - reachable_post_count
    )

    propagation_depth = (
        max(distances.values()) if distances else 0
    )

    # --------------------------------------------------------
    # REACHABLE REACTION COUNT
    # --------------------------------------------------------

    reachable_reaction_rows = reaction_rows[
        reaction_rows["post_id"].isin(reachable_post_ids)
    ]

    reachable_reaction_count = len(
        reachable_reaction_rows
    )

    # --------------------------------------------------------
    # MAXIMUM BREADTH
    # Number of reachable posts at the widest level
    # --------------------------------------------------------

    level_counts = Counter(distances.values())

    # Exclude source tweet at level 0
    level_counts.pop(0, None)

    maximum_breadth = (
        max(level_counts.values())
        if level_counts else 0
    )

    # --------------------------------------------------------
    # AVERAGE BRANCHING FACTOR
    # Source-reachable nodes only
    # --------------------------------------------------------

    branching_nodes = [
        G.out_degree(node)
        for node in reachable_post_ids
        if G.out_degree(node) > 0
    ]

    average_branching_factor = (
        sum(branching_nodes) / len(branching_nodes)
        if branching_nodes else 0
    )

    # --------------------------------------------------------
    # RESPONSE TIME AND DURATION METRICS
    # --------------------------------------------------------

    source_timestamp = source_rows.iloc[0][
        "parsed_timestamp"
    ]

    valid_reaction_rows = reaction_rows.dropna(
        subset=["parsed_timestamp"]
    )

    valid_reachable_reactions = reachable_reaction_rows.dropna(
        subset=["parsed_timestamp"]
    )

    # Initialize timing metrics
    observed_response_time_minutes = None
    observed_thread_duration_hours = None

    reachable_response_time_minutes = None
    reachable_cascade_duration_hours = None

    if pd.notna(source_timestamp):

        # ----------------------------------------------------
        # ALL OBSERVED REACTIONS
        # Includes disconnected reactions
        # ----------------------------------------------------

        if not valid_reaction_rows.empty:

            first_observed = valid_reaction_rows[
                "parsed_timestamp"
            ].min()

            last_observed = valid_reaction_rows[
                "parsed_timestamp"
            ].max()

            response_delta = (
                first_observed - source_timestamp
            ).total_seconds() / 60

            duration_delta = (
                last_observed - source_timestamp
            ).total_seconds() / 3600

            if response_delta >= 0:
                observed_response_time_minutes = response_delta

            if duration_delta >= 0:
                observed_thread_duration_hours = duration_delta

        # ----------------------------------------------------
        # SOURCE-REACHABLE REACTIONS ONLY
        # ----------------------------------------------------

        if not valid_reachable_reactions.empty:

            first_reachable = valid_reachable_reactions[
                "parsed_timestamp"
            ].min()

            last_reachable = valid_reachable_reactions[
                "parsed_timestamp"
            ].max()

            reachable_response_delta = (
                first_reachable - source_timestamp
            ).total_seconds() / 60

            reachable_duration_delta = (
                last_reachable - source_timestamp
            ).total_seconds() / 3600

            if reachable_response_delta >= 0:

                reachable_response_time_minutes = (
                    reachable_response_delta
                )

            if reachable_duration_delta >= 0:

                reachable_cascade_duration_hours = (
                    reachable_duration_delta
                )

    # --------------------------------------------------------
    # NETWORK CENTRALITY
    # Calculated on the complete observed thread graph
    # --------------------------------------------------------

    if cascade_size > 0:

        betweenness = nx.betweenness_centrality(
            G,
            normalized=True
        )

        pagerank = nx.pagerank(
            G,
            alpha=0.85
        )

        out_degree_centrality = nx.out_degree_centrality(G)

        in_degree_centrality = nx.in_degree_centrality(G)

    else:

        betweenness = {}
        pagerank = {}
        out_degree_centrality = {}
        in_degree_centrality = {}

    # --------------------------------------------------------
    # THREAD-LEVEL OUTPUT
    # --------------------------------------------------------

    thread_result = {

        "thread_id": thread_id,

        "event": thread_posts.iloc[0]["event"],

        "veracity_label": thread_posts.iloc[0][
            "veracity_label"
        ],

        "source_post_id": source_id,

        # Basic metrics
        "cascade_size": cascade_size,
        "reaction_count": reaction_count,
        "edge_count": edge_count,

        # Reachability metrics
        "reachable_post_count": reachable_post_count,
        "disconnected_post_count": disconnected_post_count,
        "reachable_reaction_count": reachable_reaction_count,

        # Structural metrics
        "propagation_depth": propagation_depth,
        "maximum_breadth": maximum_breadth,
        "average_branching_factor": average_branching_factor,

        # Observed thread timing
        "observed_response_time_minutes": (
            observed_response_time_minutes
        ),

        "observed_thread_duration_hours": (
            observed_thread_duration_hours
        ),

        # Source-reachable timing
        "reachable_response_time_minutes": (
            reachable_response_time_minutes
        ),

        "reachable_cascade_duration_hours": (
            reachable_cascade_duration_hours
        ),

        # Centrality summaries
        "max_betweenness_centrality": (
            max(betweenness.values())
            if betweenness else 0
        ),

        "max_pagerank": (
            max(pagerank.values())
            if pagerank else 0
        ),

        "max_out_degree_centrality": (
            max(out_degree_centrality.values())
            if out_degree_centrality else 0
        )
    }

    # --------------------------------------------------------
    # POST-LEVEL CENTRALITY OUTPUT
    # --------------------------------------------------------

    node_results = []

    for node in G.nodes():

        node_results.append({

            "thread_id": thread_id,

            "post_id": node,

            "in_degree": G.in_degree(node),

            "out_degree": G.out_degree(node),

            "in_degree_centrality": (
                in_degree_centrality.get(node, 0)
            ),

            "out_degree_centrality": (
                out_degree_centrality.get(node, 0)
            ),

            "betweenness_centrality": (
                betweenness.get(node, 0)
            ),

            "pagerank": pagerank.get(node, 0),

            "propagation_level": distances.get(node, None)

        })

    return thread_result, node_results


# ============================================================
# 4. PROCESS ALL THREADS
# ============================================================

print("\nCalculating propagation metrics...")

thread_results = []
node_results = []

thread_ids = posts["thread_id"].unique()

for index, thread_id in enumerate(thread_ids, start=1):

    thread_posts = posts[
        posts["thread_id"] == thread_id
    ]

    thread_edges = edges[
        edges["thread_id"] == thread_id
    ]

    result, nodes = calculate_thread_metrics(
        thread_id,
        thread_posts,
        thread_edges
    )

    if result is not None:

        thread_results.append(result)

        node_results.extend(nodes)

    if index % 500 == 0:

        print(
            f"Processed {index}/{len(thread_ids)} threads"
        )


# ============================================================
# 5. SAVE OUTPUTS
# ============================================================

thread_metrics = pd.DataFrame(thread_results)

node_metrics = pd.DataFrame(node_results)

thread_output = (
    OUTPUT_DIR / "thread_propagation_metrics.csv"
)

node_output = (
    OUTPUT_DIR / "post_centrality_metrics.csv"
)

thread_metrics.to_csv(
    thread_output,
    index=False
)

node_metrics.to_csv(
    node_output,
    index=False
)


# ============================================================
# 6. SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("PROPAGATION METRICS SUMMARY")
print("=" * 65)

print(f"Threads processed: {len(thread_metrics)}")

print(
    f"Posts with centrality metrics: {len(node_metrics)}"
)

print("\nThread-level metric averages:")

summary_columns = [

    "cascade_size",
    "reaction_count",
    "edge_count",

    "reachable_post_count",
    "disconnected_post_count",
    "reachable_reaction_count",

    "propagation_depth",
    "maximum_breadth",
    "average_branching_factor",

    "observed_response_time_minutes",
    "observed_thread_duration_hours",

    "reachable_response_time_minutes",
    "reachable_cascade_duration_hours"

]

print(
    thread_metrics[summary_columns]
    .mean(numeric_only=True)
    .round(3)
    .to_string()
)

# ------------------------------------------------------------
# Additional counts
# ------------------------------------------------------------

print("\nTHREAD-LEVEL CHECKS")

print(
    "Threads with no reactions:",
    (thread_metrics["reaction_count"] == 0).sum()
)

print(
    "Threads with zero propagation depth:",
    (thread_metrics["propagation_depth"] == 0).sum()
)

print(
    "Threads with disconnected posts:",
    (thread_metrics["disconnected_post_count"] > 0).sum()
)

print(
    "Threads with no reachable reactions:",
    (thread_metrics["reachable_reaction_count"] == 0).sum()
)

print(
    "Total disconnected posts:",
    thread_metrics["disconnected_post_count"].sum()
)


# ============================================================
# 7. FINAL OUTPUT INFORMATION
# ============================================================

print("\nSaved files:")

print(thread_output)

print(node_output)

print("\n" + "=" * 65)

print("PROPAGATION METRICS CALCULATION COMPLETED")

print("=" * 65)
