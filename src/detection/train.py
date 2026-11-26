
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_DIR / "data" / "processed" / "posts.csv"
)

MODEL_DIR = PROJECT_DIR / "models" / "detection"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "detection"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\n" + "=" * 60)
print("MISINFORMATION DETECTION - MODEL TRAINING")
print("=" * 60)

print("\nLoading PHEME dataset...")

df = pd.read_csv(DATA_FILE)

print("Total records loaded:", len(df))


# ==================================================
# 3. DATA FILTERING
# ==================================================

# Select source tweets only
df = df[df["post_type"] == "source"].copy()

# Remove unknown and missing labels
valid_labels = [
    "non-rumour",
    "true",
    "false",
    "unverified"
]

df = df[df["veracity_label"].isin(valid_labels)].copy()

# Handle missing and empty text
df["text"] = df["text"].fillna("").astype(str)
df["text"] = df["text"].str.strip()

df = df[df["text"] != ""].copy()

# Remove records without thread IDs
df = df.dropna(subset=["thread_id"])

# Ensure thread IDs are strings
df["thread_id"] = df["thread_id"].astype(str)

print("\nDataset after filtering:")
print("Total samples:", len(df))

print("\nClass distribution:")
print(df["veracity_label"].value_counts())


# ==================================================
# 4. DEFINE FEATURES AND TARGET
# ==================================================

X = df["text"]
y = df["veracity_label"]
groups = df["thread_id"]


# ==================================================
# 5. THREAD-LEVEL TRAIN/TEST SPLIT
# ==================================================

print("\nPerforming thread-level data splitting...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training threads:", train_groups.nunique())
print("Testing threads:", test_groups.nunique())

# Verify there is no thread overlap
overlap = set(train_groups) & set(test_groups)

print("Overlapping threads:", len(overlap))

if overlap:
    raise ValueError("Data leakage detected: threads overlap!")

if set(y_train.unique()) != set(valid_labels):
    raise ValueError("A class is missing from the training set.")

if set(y_test.unique()) != set(valid_labels):
    raise ValueError("A class is missing from the testing set.")


# ==================================================
# 6. TF-IDF FEATURE EXTRACTION
# ==================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform test data using training vocabulary only
X_test_tfidf = vectorizer.transform(X_test)

print("Training feature matrix:", X_train_tfidf.shape)
print("Testing feature matrix:", X_test_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))


# ==================================================
# 7. TRAIN LOGISTIC REGRESSION
# ==================================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model.fit(X_train_tfidf, y_train)

print("Model training completed!")


# ==================================================
# 8. MODEL PREDICTION
# ==================================================

y_pred = model.predict(X_test_tfidf)


# ==================================================
# 9. MODEL EVALUATION
# ==================================================

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy:       {accuracy:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1:    {weighted_f1:.4f}")

print("\nClassification Report:\n")

report = classification_report(
    y_test,
    y_pred,
    labels=valid_labels,
    zero_division=0
)

print(report)


# ==================================================
# 10. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=valid_labels
)

cm_df = pd.DataFrame(
    cm,
    index=valid_labels,
    columns=valid_labels
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ==================================================
# 11. SAVE MODEL AND VECTORIZER
# ==================================================

joblib.dump(
    model,
    MODEL_DIR / "logistic_regression_model.pkl"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)


# ==================================================
# 12. SAVE TEST RESULTS
# ==================================================

test_results = pd.DataFrame({
    "thread_id": groups.iloc[test_idx].values,
    "text": X_test.values,
    "actual_label": y_test.values,
    "predicted_label": y_pred
})

test_results.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save split thread IDs for reproducibility
pd.DataFrame({
    "thread_id": sorted(set(train_groups)),
    "split": "train"
}).to_csv(
    OUTPUT_DIR / "train_threads.csv",
    index=False
)

pd.DataFrame({
    "thread_id": sorted(set(test_groups)),
    "split": "test"
}).to_csv(
    OUTPUT_DIR / "test_threads.csv",
    index=False
)


# ==================================================
# 13. SAVE METRICS
# ==================================================

metrics = pd.DataFrame([{
    "model": "Logistic Regression",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "vocabulary_size": len(vectorizer.vocabulary_)
}])

metrics.to_csv(
    OUTPUT_DIR / "model_metrics.csv",
    index=False
)


# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("TRAINING PIPELINE COMPLETED")
print("=" * 60)

print("\nSaved model:")
print(MODEL_DIR / "logistic_regression_model.pkl")

print("\nSaved vectorizer:")
print(MODEL_DIR / "tfidf_vectorizer.pkl")

print("\nEvaluation outputs:")
print(OUTPUT_DIR)

print("\nNext step: Model evaluation and comparison.")
