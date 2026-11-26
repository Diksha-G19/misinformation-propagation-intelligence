
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

POSTS_FILE = PROJECT_ROOT / "data" / "processed" / "posts.csv"
EDGES_FILE = PROJECT_ROOT / "data" / "processed" / "propagation_edges.csv"
METRICS_FILE = (
    PROJECT_ROOT / "outputs" / "propagation"
    / "thread_propagation_metrics.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs"
    / "research_visualizations" / "propagation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Actual PHEME thread selected for visualization
THREAD_ID = "552783238415265792"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

posts = pd.read_csv(POSTS_FILE, dtype={"post_id": str, "thread_id": str})
edges = pd.read_csv(
    EDGES_FILE,
    dtype={
        "thread_id": str,
        "source_id": str,
        "target_id": str
    }
)

metrics = pd.read_csv(
    METRICS_FILE,
    dtype={"thread_id": str, "source_post_id": str}
)

thread_posts = posts[posts["thread_id"] == THREAD_ID].copy()
thread_edges = edges[edges["thread_id"] == THREAD_ID].copy()

thread_metric = metrics[metrics["thread_id"] == THREAD_ID]

if thread_posts.empty or thread_metric.empty:
    raise ValueError(f"Thread {THREAD_ID} not found.")

thread_metric = thread_metric.iloc[0]
source_id = str(thread_metric["source_post_id"])

# Keep IDs as strings to avoid integer precision problems
thread_posts["post_id"] = thread_posts["post_id"].astype(str)


# --------------------------------------------------
# 3. Construct directed reply graph
# --------------------------------------------------

G = nx.DiGraph()

for _, row in thread_posts.iterrows():
    G.add_node(
        str(row["post_id"]),
        post_type=row["post_type"],
        text=str(row["text"]),
        timestamp=row["timestamp"]
    )

for _, row in thread_edges.iterrows():
    parent = str(row["source_id"])
    child = str(row["target_id"])

    if parent in G and child in G:
        G.add_edge(parent, child)

if source_id not in G:
    raise ValueError("Source tweet is missing from the graph.")

# Calculate shortest-path distance from source
depths = nx.single_source_shortest_path_length(G, source_id)

for node in G.nodes:
    G.nodes[node]["depth"] = depths.get(node, None)


# --------------------------------------------------
# 4. Plot styling
# --------------------------------------------------

sns.set_theme(style="white", context="paper")

depth_colors = [
    "#264653",
    "#287271",
    "#2A9D8F",
    "#8AB17D",
    "#E9C46A",
    "#F4A261",
    "#E76F51"
]

def save_figure(fig, filename):
    png_path = OUTPUT_DIR / f"{filename}.png"
    pdf_path = OUTPUT_DIR / f"{filename}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


# --------------------------------------------------
# 5. Figure 4A: Actual directed reply network
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 8))

# Reproducible force-directed layout
positions = nx.spring_layout(
    G,
    seed=42,
    k=1.2,
    iterations=200
)

node_colors = []

for node in G.nodes:
    depth = G.nodes[node]["depth"]

    if node == source_id:
        node_colors.append("#D62828")
    elif depth is None:
        node_colors.append("#A0A0A0")
    else:
        node_colors.append(
            depth_colors[min(depth, len(depth_colors) - 1)]
        )

node_sizes = [
    1100 if node == source_id else 650
    for node in G.nodes
]

nx.draw_networkx_edges(
    G,
    positions,
    ax=ax,
    edge_color="#777777",
    arrows=True,
    arrowsize=18,
    width=1.6,
    connectionstyle="arc3,rad=0.08",
    min_source_margin=12,
    min_target_margin=12
)

nx.draw_networkx_nodes(
    G,
    positions,
    ax=ax,
    node_color=node_colors,
    node_size=node_sizes,
    edgecolors="white",
    linewidths=1.5
)

# Use shortened post IDs for readability
labels = {
    node: node[-6:]
    for node in G.nodes
}

nx.draw_networkx_labels(
    G,
    positions,
    labels=labels,
    font_size=8,
    font_color="white",
    font_weight="bold",
    ax=ax
)

ax.set_title(
    "Observed Reply Network: Charlie Hebdo Thread",
    fontsize=15,
    fontweight="bold",
    pad=18
)

ax.text(
    0.5,
    -0.04,
    "Red: source tweet | Other colors: reachable reply depth | "
    "Grey: disconnected posts",
    transform=ax.transAxes,
    ha="center",
    fontsize=9
)

ax.axis("off")

plt.tight_layout()

save_figure(fig, "figure_04a_observed_reply_network")

plt.show()
plt.close(fig)


# --------------------------------------------------
# 6. Figure 4B: Propagation depth distribution
# --------------------------------------------------

reachable_depths = [
    depth for depth in depths.values()
    if depth > 0
]

depth_counts = pd.Series(reachable_depths).value_counts().sort_index()

fig, ax = plt.subplots(figsize=(9, 5.5))

if not depth_counts.empty:
    bars = ax.bar(
        depth_counts.index.astype(str),
        depth_counts.values,
        color="#287271",
        width=0.65
    )

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{int(bar.get_height())}",
            ha="center",
            fontsize=10
        )

disconnected_count = len(G.nodes) - len(depths)

ax.set_title(
    "Reply Distribution Across Propagation Depths",
    fontsize=15,
    fontweight="bold",
    pad=16
)

ax.set_xlabel("Propagation depth (shortest-path distance)")
ax.set_ylabel("Number of replies")

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.grid(axis="x", visible=False)

sns.despine()

plt.tight_layout()

save_figure(fig, "figure_04b_propagation_depth_distribution")

plt.show()
plt.close(fig)


# --------------------------------------------------
# 7. Print validation and summary
# --------------------------------------------------

print("\nTHREAD NETWORK SUMMARY")

print("Thread ID:", THREAD_ID)
print("Event:", thread_metric["event"])
print("Veracity:", thread_metric["veracity_label"])
print("Source post ID:", source_id)

print("\nGraph statistics")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Reachable posts:", len(depths))
print("Disconnected posts:", disconnected_count)
print("Maximum propagation depth:", max(depths.values()))

print("\nDepth distribution")
print(
    pd.Series(reachable_depths)
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nAll propagation visualizations generated successfully.")
