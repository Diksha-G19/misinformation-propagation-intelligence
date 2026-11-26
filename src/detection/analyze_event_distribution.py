
import pandas as pd

posts = pd.read_csv("data/processed/posts.csv")

train_threads = pd.read_csv(
    "outputs/detection/train_threads.csv"
)

test_threads = pd.read_csv(
    "outputs/detection/test_threads.csv"
)

# Keep source tweets with valid labels
df = posts[
    (posts["post_type"] == "source") &
    (posts["veracity_label"] != "unknown")
].copy()

train_ids = set(train_threads["thread_id"].astype(str))
test_ids = set(test_threads["thread_id"].astype(str))

df["thread_id"] = df["thread_id"].astype(str)

train_df = df[df["thread_id"].isin(train_ids)]
test_df = df[df["thread_id"].isin(test_ids)]

print("\nTRAINING EVENT DISTRIBUTION")
print("=" * 50)
print(pd.crosstab(
    train_df["event"],
    train_df["veracity_label"]
))

print("\nTEST EVENT DISTRIBUTION")
print("=" * 50)
print(pd.crosstab(
    test_df["event"],
    test_df["veracity_label"]
))

print("\nEvents present in training:", train_df["event"].nunique())
print("Events present in testing:", test_df["event"].nunique())

print("\nEvents missing from training:")
print(set(test_df["event"]) - set(train_df["event"]))

print("\nEvents missing from testing:")
print(set(train_df["event"]) - set(test_df["event"]))
