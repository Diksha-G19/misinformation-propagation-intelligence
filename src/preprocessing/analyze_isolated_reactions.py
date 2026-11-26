
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"
EDA_DIR = PROJECT_DIR / "outputs" / "eda"

isolated = pd.read_csv(
    DATA_DIR / "isolated_posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

audit = pd.read_csv(
    EDA_DIR / "missing_edge_audit.csv",
    dtype={
        "reaction_id": str,
        "thread_id": str,
        "parent_id": str
    }
)

# Match each currently isolated reaction with its earlier audit
result = isolated.merge(
    audit,
    left_on=["thread_id", "post_id"],
    right_on=["thread_id", "reaction_id"],
    how="left"
)

print("\nISOLATED REACTION CLASSIFICATION")
print("=" * 55)

print("Current isolated reactions:", len(isolated))
print("Matched with earlier audit:", result["status"].notna().sum())
print("Not found in earlier audit:", result["status"].isna().sum())

print("\nParent relationship status:")
print(result["status"].value_counts(dropna=False))

print("\nSample unmatched relationships:")
print(
    result[
        ["post_id", "parent_id", "status", "event"]
    ].head(15).to_string(index=False)
)

print("\nSaved classification:")

result.to_csv(
    DATA_DIR / "isolated_reaction_analysis.csv",
    index=False
)

print(DATA_DIR / "isolated_reaction_analysis.csv")
