
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

POSTS_FILE = PROJECT_DIR / "data/processed/posts.csv"
EDGES_FILE = PROJECT_DIR / "data/processed/propagation_edges.csv"
METRICS_FILE = (
    PROJECT_DIR / "outputs/propagation/thread_propagation_metrics.csv"
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MISINT | Propagation Explorer",
    page_icon="🌐",
    layout="wide"
)

st.title("Propagation Explorer")

st.write(
    "Explore conversation networks and propagation "
    "characteristics from the PHEME dataset."
)

st.divider()


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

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

    return posts, edges, metrics


try:
    posts, edges, metrics = load_data()

except Exception as e:
    st.error(f"Could not load PHEME data: {e}")
    st.stop()


# --------------------------------------------------
# EVENT SELECTION
# --------------------------------------------------

st.subheader("Select a PHEME Conversation")

events = sorted(metrics["event"].dropna().unique())

selected_event = st.selectbox(
    "Select Event",
    events
)

event_metrics = metrics[
    metrics["event"] == selected_event
].copy()

event_metrics["display"] = (
    event_metrics["thread_id"].astype(str)
    + " | "
    + event_metrics["veracity_label"].astype(str)
)

selected_display = st.selectbox(
    "Select Conversation Thread",
    event_metrics["display"].tolist()
)

selected_thread = selected_display.split(" | ")[0]

thread_data = event_metrics[
    event_metrics["thread_id"] == selected_thread
].iloc[0]


# --------------------------------------------------
# THREAD METRICS
# --------------------------------------------------

st.divider()

st.subheader("Thread Analysis")

label = str(thread_data["veracity_label"])

st.markdown(f"**Veracity Category:** `{label}`")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Cascade Size",
    int(thread_data["cascade_size"])
)

c2.metric(
    "Propagation Depth",
    int(thread_data["propagation_depth"])
)

c3.metric(
    "Maximum Breadth",
    int(thread_data["maximum_breadth"])
)

c4.metric(
    "Reply Edges",
    int(thread_data["edge_count"])
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Branching Factor",
    round(thread_data["average_branching_factor"], 2)
)

c6.metric(
    "Disconnected Posts",
    int(thread_data["disconnected_post_count"])
)

c7.metric(
    "Response Time",
    f"{thread_data['observed_response_time_minutes']:.2f} min"
)

c8.metric(
    "Thread Duration",
    f"{thread_data['observed_thread_duration_hours']:.2f} hrs"
)


# --------------------------------------------------
# BUILD DIRECTED GRAPH
# --------------------------------------------------

st.divider()

st.subheader("Conversation Network")

thread_posts = posts[
    posts["thread_id"] == selected_thread
].copy()

thread_edges = edges[
    edges["thread_id"] == selected_thread
].copy()

G = nx.DiGraph()

# Include all posts, including disconnected posts
for _, row in thread_posts.iterrows():

    G.add_node(
        str(row["post_id"]),
        text=str(row["text"]) if pd.notna(row["text"]) else "",
        post_type=str(row["post_type"])
    )

# Add verified directed reply edges
for _, row in thread_edges.iterrows():

    source = str(row["source_id"])
    target = str(row["target_id"])

    if source in G and target in G:
        G.add_edge(source, target)


# --------------------------------------------------
# GRAPH VISUALIZATION
# --------------------------------------------------

if G.number_of_nodes() > 0:

    # Layout
    pos = nx.spring_layout(
        G,
        seed=42,
        k=0.8,
        iterations=50
    )

    edge_x = []
    edge_y = []

    for source, target in G.edges():

        x0, y0 = pos[source]
        x1, y1 = pos[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1, color="#888888"),
        hoverinfo="none"
    )

    node_x = []
    node_y = []
    node_text = []
    node_colors = []

    for node in G.nodes():

        x, y = pos[node]

        node_x.append(x)
        node_y.append(y)

        details = G.nodes[node]

        node_text.append(
            f"Post ID: {node}<br>"
            f"Type: {details['post_type']}<br>"
            f"Text: {details['text'][:200]}"
        )

        if details["post_type"] == "source":
            node_colors.append("#F59E0B")
        else:
            node_colors.append("#2563EB")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            size=12,
            color=node_colors,
            line=dict(width=1, color="white")
        )
    )

    edge_annotations = []

    for source, target in G.edges():

        x0, y0 = pos[source]
        x1, y1 = pos[target]

        edge_annotations.append(
        dict(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.2,
            arrowwidth=1,
            arrowcolor="#888888"
        )
    )

    fig = go.Figure(
    data=[edge_trace, node_trace]
     )

    fig.update_layout(
     annotations=edge_annotations
    )

    fig.update_layout(
        height=650,
        showlegend=False,
        hovermode="closest",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Orange: Source tweet | Blue: Reaction posts. "
        "Arrows represent observed reply relationships."
    )

    # Graph information
    st.write("**Network Information**")

    g1, g2, g3 = st.columns(3)

    g1.metric("Nodes", G.number_of_nodes())
    g2.metric("Edges", G.number_of_edges())
    g3.metric(
        "Connected Components",
        nx.number_weakly_connected_components(G)
    )

else:

    st.warning("No posts found for this thread.")


# --------------------------------------------------
# POST DETAILS
# --------------------------------------------------

with st.expander("View posts in this conversation"):

    st.dataframe(
        thread_posts[
            ["post_id", "post_type", "text", "timestamp"]
        ],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "MISINT | PHEME-based Conversation Propagation Analysis"
)
