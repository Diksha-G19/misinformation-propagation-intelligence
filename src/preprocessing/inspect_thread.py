
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "all-rnr-annotated-threads"
)

# Select one event
event = DATA_DIR / "charliehebdo-all-rnr-threads"

# Select first available thread
thread = next(
    p for p in (event / "rumours").iterdir()
    if p.is_dir() and not p.name.startswith("._")
)

print("=" * 60)
print("THREAD INSPECTION")
print("=" * 60)

print("\nThread ID:", thread.name)

# 1. Inspect source tweet
source_dir = thread / "source-tweets"

source_files = [
    p for p in source_dir.glob("*.json")
    if not p.name.startswith("._")
]

print("\nSource tweet files:", len(source_files))

if source_files:
    with open(source_files[0], encoding="utf-8") as f:
        source = json.load(f)

    print("\nSOURCE TWEET JSON:")
    print(json.dumps(source, indent=4, ensure_ascii=False)[:2500])

# 2. Inspect reactions
reaction_dir = thread / "reactions"

reaction_files = [
    p for p in reaction_dir.glob("*.json")
    if not p.name.startswith("._")
]

print("\nNumber of reactions:", len(reaction_files))

if reaction_files:
    with open(reaction_files[0], encoding="utf-8") as f:
        reaction = json.load(f)

    print("\nSAMPLE REACTION JSON:")
    print(json.dumps(reaction, indent=4, ensure_ascii=False)[:2000])

# 3. Inspect propagation structure
structure_file = thread / "structure.json"

with open(structure_file, encoding="utf-8") as f:
    structure = json.load(f)

print("\nSTRUCTURE JSON TYPE:", type(structure).__name__)

print("\nSTRUCTURE JSON:")
print(json.dumps(structure, indent=4, ensure_ascii=False)[:2500])

# 4. Inspect annotation
annotation_file = thread / "annotation.json"

with open(annotation_file, encoding="utf-8") as f:
    annotation = json.load(f)

print("\nANNOTATION:")
print(json.dumps(annotation, indent=4, ensure_ascii=False))

