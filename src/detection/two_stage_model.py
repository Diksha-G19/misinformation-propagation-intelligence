
import os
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

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/posts.csv"

OUTPUT_DIR = "outputs/detection/two_stage"

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABELS = ["non-rumour", "true", "false", "unverified"]

RUMOUR_LABELS = ["true", "false", "unverified"]


# --------------------------------------------------
# MODEL CREATION
# --------------------------------------------------

def create_model():

    return Pipeline([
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


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df = df[
    (df["post_type"] == "source") &
    (df["veracity_label"].isin(LABELS))
].copy()

df["text"] = df["text"].fillna("").astype(str)

df["event"] = df["event"].astype(str)

df["rumour_status"] = df["veracity_label"].apply(
    lambda label: "rumour"
    if label in RUMOUR_LABELS
    else "non-rumour"
)

print("\nDataset loaded successfully.")
print("Total samples:", len(df))

print("\nOriginal label distribution:")
print(df["veracity_label"].value_counts())

print("\nStage 1 distribution:")
print(df["rumour_status"].value_counts())


# --------------------------------------------------
# LEAVE-ONE-EVENT-OUT EVALUATION
# --------------------------------------------------

events = sorted(df["event"].unique())

all_predictions = []
event_summary = []
stage1_summary = []
stage2_summary = []

for held_out_event in events:

    print("\n" + "=" * 65)
    print("HELD-OUT EVENT:", held_out_event)
    print("=" * 65)

    train_df = df[
        df["event"] != held_out_event
    ].copy()

    test_df = df[
        df["event"] == held_out_event
    ].copy()

    # ----------------------------------------------
    # STAGE 1: RUMOUR DETECTION
    # ----------------------------------------------

    print("\nTraining Stage 1: Rumour Detection")

    stage1_model = create_model()

    stage1_model.fit(
        train_df["text"],
        train_df["rumour_status"]
    )

    stage1_predictions = stage1_model.predict(
        test_df["text"]
    )

    stage1_actual = test_df["rumour_status"]

    stage1_accuracy = accuracy_score(
        stage1_actual,
        stage1_predictions
    )

    stage1_f1 = f1_score(
        stage1_actual,
        stage1_predictions,
        pos_label="rumour",
        zero_division=0
    )

    print("Stage 1 Accuracy:", round(stage1_accuracy, 4))
    print("Stage 1 Rumour F1:", round(stage1_f1, 4))

    stage1_summary.append({
        "held_out_event": held_out_event,
        "test_samples": len(test_df),
        "accuracy": stage1_accuracy,
        "rumour_f1": stage1_f1
    })

    # ----------------------------------------------
    # STAGE 2: VERACITY CLASSIFICATION
    # ----------------------------------------------

    print("\nTraining Stage 2: Veracity Classification")

    stage2_model = None

    stage2_train = train_df[
        train_df["veracity_label"].isin(RUMOUR_LABELS)
    ].copy()

    stage2_test = test_df[
        test_df["veracity_label"].isin(RUMOUR_LABELS)
    ].copy()

    stage2_predictions = []

    if len(stage2_train) > 0 and stage2_train[
        "veracity_label"
    ].nunique() >= 2:

        stage2_model = create_model()

        stage2_model.fit(
            stage2_train["text"],
            stage2_train["veracity_label"]
        )

        if len(stage2_test) > 0:

            stage2_predictions = stage2_model.predict(
                stage2_test["text"]
            )

            stage2_accuracy = accuracy_score(
                stage2_test["veracity_label"],
                stage2_predictions
            )

            stage2_f1 = f1_score(
                stage2_test["veracity_label"],
                stage2_predictions,
                labels=RUMOUR_LABELS,
                average="macro",
                zero_division=0
            )

            print(
                "Stage 2 Rumour-only Accuracy:",
                round(stage2_accuracy, 4)
            )

            print(
                "Stage 2 Rumour-only Macro-F1:",
                round(stage2_f1, 4)
            )

            stage2_summary.append({
                "held_out_event": held_out_event,
                "test_rumour_samples": len(stage2_test),
                "accuracy": stage2_accuracy,
                "macro_f1": stage2_f1
            })

    else:

        print("Stage 2 skipped: insufficient training classes.")


    # ----------------------------------------------
    # COMBINE BOTH STAGES
    # ----------------------------------------------

    final_predictions = []

    rumour_indices = [
        i for i, prediction in enumerate(stage1_predictions)
        if prediction == "rumour"
    ]

    if rumour_indices and stage2_model is not None:

        rumour_texts = test_df.iloc[
            rumour_indices
        ]["text"]

        routed_predictions = stage2_model.predict(
            rumour_texts
        )

        routed_map = dict(
            zip(rumour_indices, routed_predictions)
        )

    else:
        routed_map = {}

    for i, stage1_prediction in enumerate(stage1_predictions):

        if stage1_prediction == "non-rumour":
            final_predictions.append("non-rumour")

        else:
            final_predictions.append(
                routed_map.get(i, "unverified")
            )

    

    # ----------------------------------------------
    # CHECK PREDICTION LENGTH
    # ----------------------------------------------

    actual = test_df["veracity_label"].tolist()

    print("Actual samples:", len(actual))
    print("Predicted samples:", len(final_predictions))

    assert len(actual) == len(final_predictions), (
        "Prediction length mismatch for " + held_out_event
    )

    # ----------------------------------------------
    # EVENT-LEVEL EVALUATION
    # ----------------------------------------------

    accuracy = accuracy_score(
        actual,
        final_predictions
    )

    macro_f1 = f1_score(
        actual,
        final_predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    print("\nFINAL TWO-STAGE RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(classification_report(
        actual,
        final_predictions,
        labels=LABELS,
        zero_division=0
    ))

    # Save event predictions
    event_result = pd.DataFrame({
        "thread_id": test_df["thread_id"].values,
        "event": held_out_event,
        "actual_label": actual,
        "predicted_label": final_predictions
    })

    all_predictions.append(event_result)

    event_summary.append({
        "held_out_event": held_out_event,
        "test_samples": len(test_df),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

combined = pd.concat(
    all_predictions,
    ignore_index=True
)

combined.to_csv(
    f"{OUTPUT_DIR}/two_stage_predictions.csv",
    index=False
)

pd.DataFrame(event_summary).to_csv(
    f"{OUTPUT_DIR}/event_summary.csv",
    index=False
)

pd.DataFrame(stage1_summary).to_csv(
    f"{OUTPUT_DIR}/stage1_summary.csv",
    index=False
)

pd.DataFrame(stage2_summary).to_csv(
    f"{OUTPUT_DIR}/stage2_summary.csv",
    index=False
)


# ----------------------------------------------
# POOLED EVALUATION
# ----------------------------------------------

combined = pd.concat(
    all_predictions,
    ignore_index=True
)

# Validate that every thread appears only once
assert combined["thread_id"].is_unique, (
    "Duplicate thread IDs found in pooled predictions!"
)

assert len(combined) == len(df), (
    f"Expected {len(df)} predictions, "
    f"but got {len(combined)}"
)

print("Prediction validation passed.")

print("\nFINAL POOLED TWO-STAGE EVALUATION")

y_true = combined["actual_label"]
y_pred = combined["predicted_label"]

print("Total samples:", len(combined))

print("Pooled Accuracy:",
      round(accuracy_score(y_true, y_pred), 4))

print("Pooled Macro-F1:",
      round(f1_score(
          y_true,
          y_pred,
          labels=LABELS,
          average="macro",
          zero_division=0
      ), 4))

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    labels=LABELS,
    zero_division=0
))

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=LABELS
)

print(pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
))

combined.to_csv(
    f"{OUTPUT_DIR}/two_stage_predictions.csv",
    index=False
)

print("\nEvaluation completed successfully.")
