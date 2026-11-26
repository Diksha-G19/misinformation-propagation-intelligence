
import json
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_DIR / "data" / "raw" /
    "all-rnr-annotated-threads"
)

DATA_DIR = PROJECT_DIR / "data" / "processed"

problem_ids = [
    "580327418084364288",
    "580343941825953792",
    "529676682622664704",
    "576819925005680640",
    "576777317474652160",
    "577269239779893248",
    "544354175900196864"
]

posts = pd.read_csv(
    DATA_DIR / "posts.csv",
    dtype={"post_id": str, "thread_id": str}
)

for thread_id in problem_ids:

    thread_posts = posts[
        (posts["thread_id"] == thread_id) &
        (posts["post_type"] == "reaction")
    ]

    event = thread_posts.iloc[0]["event"]
    event_folder = RAW_DIR / event

    print("\n" + "=" * 70)
    print("THREAD:", thread_id)
    print("EVENT:", event)
    print("=" * 70)

    for _, post in thread_posts.iterrows():

        post_id = str(post["post_id"])

        # Locate the reaction JSON
        matches = list(
            event_folder.rglob(f"{post_id}.json")
        )

        matches = [
            path for path in matches
            if not path.name.startswith("._")
            and path.parent.name == "reactions"
        ]

        if not matches:
            print("\nReaction:", post_id)
            print("Raw JSON file not found")
            continue

        try:
            with open(
                matches[0], "r", encoding="utf-8"
            ) as file:
                data = json.load(file)

            parent_id = (
                data.get("in_reply_to_status_id_str")
                or data.get("in_reply_to_status_id")
            )

            print("\nReaction:", post_id)
            print("Parent ID:", parent_id)

            if parent_id is not None:
                parent_id = str(parent_id)
                exists_in_thread = parent_id in set(
                    posts.loc[
                        posts["thread_id"] == thread_id,
                        "post_id"
                    ]
                )

                print(
                    "Parent exists in same thread:",
                    exists_in_thread
                )

        except Exception as error:
            print("\nReaction:", post_id)
            print("Error:", error)

print("\nInspection completed.")
