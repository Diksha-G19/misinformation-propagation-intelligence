
import pandas as pd
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parents[2]

# Dataset paths
FILES = {
    "Posts": BASE_DIR / "data/processed/posts.csv",
    "Propagation Edges": BASE_DIR / "data/processed/propagation_edges.csv",
    "Thread Metadata": BASE_DIR / "data/processed/thread_metadata.csv"
}

for name, file_path in FILES.items():

    print("\n" + "=" * 70)
    print(f"{name.upper()} DATASET")
    print("=" * 70)

    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nFirst 5 Records:")
    print(df.head().to_string(index=False))

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

print("\nDataset inspection completed.")
