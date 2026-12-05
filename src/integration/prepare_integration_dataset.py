
import pandas as pd
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Load datasets
posts = pd.read_csv(ROOT / "data/processed/posts.csv")
metrics = pd.read_csv(
    ROOT / "outputs/propagation/thread_propagation_metrics.csv"
)

# Keep only source tweets
source = posts[posts["post_type"] == "source"].copy()

# Select identifiers, text and target
source = source[
    ["thread_id", "post_id", "event", "text", "veracity_label"]
].copy()

# Exclude unknown label
source = source[source["veracity_label"] != "unknown"].copy()

# Select propagation features.
# Exclude identifiers, event and target label.
excluded_columns = {
    "thread_id",
    "event",
    "veracity_label",
    "source_post_id"
}

graph_features = [
    col for col in metrics.columns
    if col not in excluded_columns
]

metrics_selected = metrics[
    ["thread_id"] + graph_features
].copy()

# Merge using thread_id
integration = source.merge(
    metrics_selected,
    on="thread_id",
    how="inner",
    validate="one_to_one"
)

# Verify source tweet ID matches the graph record's source ID
source_ids = source[["thread_id", "post_id"]].merge(
    metrics[["thread_id", "source_post_id"]],
    on="thread_id",
    validate="one_to_one"
)

assert (
    source_ids["post_id"] == source_ids["source_post_id"]
).all(), "Source post ID mismatch detected!"

# Final validation
assert integration["thread_id"].is_unique
assert len(integration) == 6424
assert integration["veracity_label"].notna().all()

# Save
output_path = ROOT / "data/processed/integration_dataset.csv"
integration.to_csv(output_path, index=False)

print("INTEGRATION DATASET CREATED")
print("Shape:", integration.shape)
print("Unique threads:", integration["thread_id"].nunique())

print("\nClass distribution:")
print(integration["veracity_label"].value_counts())

print("\nMissing values:")
print(integration.isna().sum()[integration.isna().sum() > 0])

print("\nSaved to:", output_path)
