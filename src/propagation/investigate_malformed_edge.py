
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

THREAD_ID = "521310417696858112"

THREAD_DIR = (
    BASE_DIR
    / "data/raw/all-rnr-annotated-threads"
    / "ebola-essien-all-rnr-threads"
    / "rumours"
    / THREAD_ID
)

CANDIDATE_IDS = [
    "521311862118711296",
    "521313155004497920",
    "521313840416714752"
]

print("Thread directory:", THREAD_DIR)

# --------------------------------------------------
# 1. INSPECT STRUCTURE.JSON
# --------------------------------------------------

print("\n1. STRUCTURE.JSON")

structure_path = THREAD_DIR / "structure.json"

with open(structure_path, "r", encoding="utf-8") as f:
    structure = json.load(f)

print("JSON loaded successfully.")
print(json.dumps(structure, indent=4))

# --------------------------------------------------
# 2. VERIFY CANDIDATE REACTION FILES
# --------------------------------------------------

print("\n2. VERIFY CANDIDATE REACTION IDS")

reaction_dir = THREAD_DIR / "reactions"

valid_files = [
    file for file in reaction_dir.glob("*.json")
    if not file.name.startswith("._")
]

print("Valid reaction JSON files:", len(valid_files))

for candidate_id in CANDIDATE_IDS:

    print("\n" + "-" * 55)
    print("Candidate ID:", candidate_id)

    reaction_path = reaction_dir / f"{candidate_id}.json"

    if not reaction_path.exists():
        print("Reaction file NOT FOUND")
        continue

    try:
        with open(reaction_path, "r", encoding="utf-8") as f:
            reaction = json.load(f)

        print("Actual ID:", reaction.get("id_str"))
        print(
            "Parent ID:",
            reaction.get("in_reply_to_status_id_str")
        )
        print("Text:", reaction.get("text", "")[:250])

    except Exception as e:
        print("Error:", repr(e))

# --------------------------------------------------
# 3. INSPECT SOURCE TWEET
# --------------------------------------------------

print("\n3. SOURCE TWEET")

source_dir = THREAD_DIR / "source-tweet"

if source_dir.exists():

    for file in source_dir.glob("*.json"):

        if file.name.startswith("._"):
            continue

        with open(file, "r", encoding="utf-8") as f:
            source = json.load(f)

        print("Source ID:", source.get("id_str"))
        print("Source text:", source.get("text"))

print("\nVerification completed.")
