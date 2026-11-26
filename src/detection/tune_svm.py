
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# ==================================================
# 1. PATHS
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

df = pd.read_csv(DATA_FILE)

df = df[
    (df["post_type"] == "source") &
    (df["veracity_label"].isin(LABELS))
].copy()

df["text"] = df["text"].fillna("").astype(str).str.strip()
df["thread_id"] = df["thread_id"].astype(str)

df = df[df["text"] != ""].copy()

# ==================================================
# 3. LOAD ORIGINAL TRAINING THREADS
# ==================================================

train_threads = set(
    pd.read_csv(
        OUTPUT_DIR / "train_threads.csv",
        dtype=str
    )["thread_id"]
)

train_df = df[
    df["thread_id"].isin(train_threads)
].copy()

X_train = train_df["text"]
y_train = train_df["veracity_label"]
groups = train_df["thread_id"]

print("Training samples:", len(train_df))
print("Training threads:", groups.nunique())

# ==================================================
# 4. PIPELINE
# ==================================================

pipeline = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),

    (
        "svm",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    )

])

# ==================================================
# 5. PARAMETER GRID
# ==================================================

param_grid = {

    "svm__C": [0.1, 0.5, 1, 2, 5],

    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],

    "tfidf__max_features": [
        20000,
        50000
    ]

}

# ==================================================
# 6. GROUP-AWARE CROSS VALIDATION
# ==================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

print("\nStarting SVM hyperparameter tuning...")

search.fit(
    X_train,
    y_train,
    groups=groups
)

# ==================================================
# 7. BEST PARAMETERS
# ==================================================

print("\nBEST PARAMETERS")
print(search.best_params_)

print("\nBest cross-validation Macro-F1:")
print(round(search.best_score_, 4))

# ==================================================
# 8. FINAL TEST EVALUATION
# ==================================================

test_threads = set(
    pd.read_csv(
        OUTPUT_DIR / "test_threads.csv",
        dtype=str
    )["thread_id"]
)

test_df = df[
    df["thread_id"].isin(test_threads)
].copy()

X_test = test_df["text"]
y_test = test_df["veracity_label"]

best_model = search.best_estimator_

y_pred = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")
print("==================")

print("Accuracy:", round(
    accuracy_score(y_test, y_pred), 4
))

print("Macro F1:", round(
    f1_score(y_test, y_pred, average="macro"), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=LABELS,
    zero_division=0
))

# ==================================================
# 9. SAVE RESULTS
# ==================================================

joblib.dump(
    best_model,
    MODEL_DIR / "tuned_svm_pipeline.pkl"
)

cv_results = pd.DataFrame(search.cv_results_)

cv_results.to_csv(
    OUTPUT_DIR / "svm_tuning_results.csv",
    index=False
)

pd.DataFrame({
    "thread_id": test_df["thread_id"].values,
    "actual_label": y_test.values,
    "predicted_label": y_pred
}).to_csv(
    OUTPUT_DIR / "tuned_svm_predictions.csv",
    index=False
)

print("\nTuned model saved successfully.")
