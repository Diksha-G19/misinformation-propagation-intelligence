
import pandas as pd
import joblib

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "data" / "processed" / "posts.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "detection"
MODEL_DIR = PROJECT_DIR / "models" / "detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["non-rumour", "true", "false", "unverified"]


# ==================================================
# 2. LOAD DATA
# ==================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

df = df[
    (df["post_type"] == "source") &
    (df["veracity_label"].isin(LABELS))
].copy()

df["text"] = df["text"].fillna("").astype(str).str.strip()
df["thread_id"] = df["thread_id"].astype(str)

df = df[df["text"] != ""].copy()

print("Total samples:", len(df))


# ==================================================
# 3. LOAD THE EXISTING TRAIN/TEST SPLIT
# ==================================================

train_threads = set(
    pd.read_csv(
        OUTPUT_DIR / "train_threads.csv",
        dtype=str
    )["thread_id"]
)

test_threads = set(
    pd.read_csv(
        OUTPUT_DIR / "test_threads.csv",
        dtype=str
    )["thread_id"]
)

train_df = df[df["thread_id"].isin(train_threads)].copy()
test_df = df[df["thread_id"].isin(test_threads)].copy()

assert set(train_df["thread_id"]).isdisjoint(
    set(test_df["thread_id"])
)

X_train = train_df["text"]
X_test = test_df["text"]

y_train = train_df["veracity_label"]
y_test = test_df["veracity_label"]

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))


# ==================================================
# 4. TF-IDF VECTORIZATION
# ==================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)


# ==================================================
# 5. DEFINE MODELS
# ==================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    ),

    "Multinomial Naive Bayes": MultinomialNB(
        alpha=0.5
    )

}


# ==================================================
# 6. TRAIN AND EVALUATE
# ==================================================

results = []
predictions = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    predictions[name] = y_pred

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    model_filename = (
        name.lower().replace(" ", "_") + "_model.pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / model_filename
    )


# ==================================================
# 7. SAVE COMPARISON RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Save predictions from every model
prediction_df = pd.DataFrame({
    "thread_id": test_df["thread_id"].values,
    "actual_label": y_test.values
})

for name, y_pred in predictions.items():

    column_name = name.lower().replace(" ", "_")

    prediction_df[column_name] = y_pred

prediction_df.to_csv(
    OUTPUT_DIR / "model_comparison_predictions.csv",
    index=False
)


# ==================================================
# 8. SAVE SHARED VECTORIZER
# ==================================================

joblib.dump(
    vectorizer,
    MODEL_DIR / "comparison_tfidf_vectorizer.pkl"
)


# ==================================================
# 9. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nModel files saved to:")
print(MODEL_DIR)
