
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "raw" / "all-rnr-annotated-threads"

print("=" * 60)
print("PHEME DIRECTORY STRUCTURE INSPECTION")
print("=" * 60)

# Inspect the first event
event = next(
    p for p in DATA_DIR.iterdir()
    if p.is_dir() and not p.name.startswith("._")
)

print("\nEVENT:", event.name)

# Display first 20 JSON paths
json_files = [
    p for p in event.rglob("*.json")
    if not p.name.startswith("._")
]

print("\nFIRST 20 JSON FILE PATHS:")

for file in json_files[:20]:
    print(file.relative_to(event))

# Find filenames containing source
print("\nFILES CONTAINING 'source':")

for file in json_files:
    if "source" in file.name.lower():
        print(file.relative_to(event))

# Inspect annotation directory
annotations = [
    p for p in event.rglob("*annotation*.json")
    if not p.name.startswith("._")
]

print("\nANNOTATION FILES:", len(annotations))

if annotations:
    sample = annotations[0]
    print("\nSAMPLE ANNOTATION PATH:")
    print(sample.relative_to(event))

    print("\nTHREAD DIRECTORY:")
    print(sample.parent)

    print("\nFILES IN THAT DIRECTORY:")

    for file in sample.parent.iterdir():
        print(file.name)
