
import pandas as pd

# Load misclassified predictions
errors = pd.read_csv(
    "outputs/detection/misclassified_samples.csv"
)

# Load processed posts
posts = pd.read_csv(
    "data/processed/posts.csv"
)

# Keep only source tweets
source_posts = posts[
    posts["post_type"] == "source"
].copy()

# Check available columns
print("Source post columns:")
print(source_posts.columns.tolist())

# Join using thread_id
error_details = errors.merge(
    source_posts,
    on="thread_id",
    how="left"
)

print("\nJoined dataset shape:", error_details.shape)

# Inspect unverified errors
unverified_errors = error_details[
    error_details["actual_label"] == "unverified"
]

print("\nUNVERIFIED MISCLASSIFICATIONS")
print("=" * 60)

for _, row in unverified_errors.head(20).iterrows():
    print("\nThread ID:", row["thread_id"])
    print("Actual:", row["actual_label"])
    print("Predicted:", row["predicted_label"])
    print("Tweet:", row.get("text", "Text column not found"))
    print("-" * 60)

# Save detailed error records
error_details.to_csv(
    "outputs/detection/misclassified_with_text.csv",
    index=False
)

print("\nSaved detailed misclassification report.")
