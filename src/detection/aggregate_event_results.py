
import pandas as pd
import glob
import os

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

LABELS = ["non-rumour", "true", "false", "unverified"]

folder = "outputs/detection/event_analysis"

files = glob.glob(
    os.path.join(folder, "*_predictions.csv")
)

all_predictions = []

for file in files:

    # Read labels explicitly as strings
    df = pd.read_csv(
        file,
        dtype={
            "actual_label": "string",
            "predicted_label": "string"
        }
    )

    # Normalize label values
    df["actual_label"] = (
        df["actual_label"].str.strip().str.lower()
    )

    df["predicted_label"] = (
        df["predicted_label"].str.strip().str.lower()
    )

    df["held_out_event"] = os.path.basename(file).replace(
        "_predictions.csv", ""
    )

    all_predictions.append(df)

combined = pd.concat(
    all_predictions,
    ignore_index=True
)

# Check for unexpected labels
print("Total out-of-event predictions:", len(combined))

print("\nActual label distribution:")
print(combined["actual_label"].value_counts())

print("\nPredicted label distribution:")
print(combined["predicted_label"].value_counts())

print("\nActual label data type:",
      combined["actual_label"].dtype)

print("Predicted label data type:",
      combined["predicted_label"].dtype)

# Validate labels
print("\nUnexpected actual labels:")
print(set(combined["actual_label"].dropna()) - set(LABELS))

print("\nUnexpected predicted labels:")
print(set(combined["predicted_label"].dropna()) - set(LABELS))

# Calculate pooled metrics
print("\nPOOLED ACCURACY:")
print(round(
    accuracy_score(
        combined["actual_label"],
        combined["predicted_label"]
    ),
    4
))

print("\nPOOLED MACRO-F1:")
print(round(
    f1_score(
        combined["actual_label"],
        combined["predicted_label"],
        labels=LABELS,
        average="macro",
        zero_division=0
    ),
    4
))

print("\nPOOLED CLASSIFICATION REPORT:")
print(classification_report(
    combined["actual_label"],
    combined["predicted_label"],
    labels=LABELS,
    zero_division=0
))

print("\nPOOLED CONFUSION MATRIX:")

cm = confusion_matrix(
    combined["actual_label"],
    combined["predicted_label"],
    labels=LABELS
)

print(pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
))

# Save combined predictions
combined.to_csv(
    "outputs/detection/all_event_predictions.csv",
    index=False
)

print("\nSaved pooled event predictions successfully.")
