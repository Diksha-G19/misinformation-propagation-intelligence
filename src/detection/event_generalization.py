
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import os

os.makedirs("outputs/detection/event_analysis", exist_ok=True)

LABELS = ["non-rumour", "true", "false", "unverified"]

df = pd.read_csv("data/processed/posts.csv")

df = df[
    (df["post_type"] == "source") &
    (df["veracity_label"].isin(LABELS))
].copy()

df["text"] = df["text"].fillna("")

events = sorted(df["event"].unique())

summary = []

for event in events:

    print("\n" + "=" * 65)
    print("HELD-OUT EVENT:", event)
    print("=" * 65)

    train_df = df[df["event"] != event]
    test_df = df[df["event"] == event]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("svm", LinearSVC(
            C=1,
            class_weight="balanced",
            random_state=42
        ))
    ])

    model.fit(
        train_df["text"],
        train_df["veracity_label"]
    )

    predictions = model.predict(test_df["text"])

    y_true = test_df["veracity_label"]

    print("\nActual class distribution:")
    print(y_true.value_counts())

    print("\nPredicted class distribution:")
    print(pd.Series(predictions).value_counts())

    print("\nClassification report:")
    report = classification_report(
        y_true,
        predictions,
        labels=LABELS,
        zero_division=0
    )

    print(report)

    # Save confusion matrix
    cm = confusion_matrix(
        y_true,
        predictions,
        labels=LABELS
    )

    cm_df = pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    )

    safe_name = event.replace("-all-rnr-threads", "")

    cm_df.to_csv(
        f"outputs/detection/event_analysis/{safe_name}_confusion_matrix.csv"
    )

    # Save individual predictions
    event_predictions = pd.DataFrame({
        "thread_id": test_df["thread_id"].values,
        "actual_label": y_true.values,
        "predicted_label": predictions
    })

    event_predictions.to_csv(
        f"outputs/detection/event_analysis/{safe_name}_predictions.csv",
        index=False
    )

    summary.append({
        "event": event,
        "test_samples": len(test_df),
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "outputs/detection/event_analysis/event_summary.csv",
    index=False
)

print("\nFINAL SUMMARY")
print(summary_df.to_string(index=False))

print("\nDetailed event reports saved successfully.")
