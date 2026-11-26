
import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "all-rnr-annotated-threads"
)

print("=" * 60)
print("PHEME DATASET EXPLORATION")
print("=" * 60)

event_folders = sorted(
    p for p in DATA_DIR.iterdir()
    if p.is_dir() and not p.name.startswith("._")
)

print("\nTotal events:", len(event_folders))

total_threads = 0
total_json = 0

for event in event_folders:

    print(f"\nEVENT: {event.name}")

    thread_count = 0
    json_count = 0

    for json_file in event.rglob("*.json"):

        if json_file.name.startswith("._"):
            continue

        json_count += 1

    # Count directories containing source tweets
    source_files = [
        p for p in event.rglob("source-tweet.json")
        if not p.name.startswith("._")
    ]

    thread_count = len(source_files)

    total_threads += thread_count
    total_json += json_count

    print("Threads:", thread_count)
    print("JSON files:", json_count)

print("\n" + "=" * 60)
print("OVERALL SUMMARY")
print("=" * 60)

print("Total events:", len(event_folders))
print("Total threads:", total_threads)
print("Total JSON files:", total_json)


# Inspect one sample source tweet
sample_files = list(DATA_DIR.rglob("source-tweet.json"))

if sample_files:

    sample_file = sample_files[0]

    print("\nSAMPLE SOURCE TWEET")
    print("File:", sample_file)

    with open(sample_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(json.dumps(data, indent=4, ensure_ascii=False)[:3000])


# Inspect annotation files
annotation_files = list(DATA_DIR.rglob("annotation.json"))

print("\nANNOTATION FILES FOUND:", len(annotation_files))

if annotation_files:

    with open(annotation_files[0], "r", encoding="utf-8") as f:
        annotation = json.load(f)

    print("\nSAMPLE ANNOTATION:")
    print(json.dumps(annotation, indent=4, ensure_ascii=False))
