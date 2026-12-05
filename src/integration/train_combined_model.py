
import json
import joblib
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Load data
data = pd.read_csv(
    ROOT / "data/processed/integration_dataset.csv"
)

svm_predictions = pd.read_csv(
    ROOT / "outputs/detection/tuned_svm_predictions.csv"
)

# Recreate exact original test split
test_ids = set(svm_predictions["thread_id"])

train_data = data[~data["thread_id"].isin(test_ids)].copy()
test_data = data[data["thread_id"].isin(test_ids)].copy()

assert len(train_data) == 5139
assert len(test_data) == 1285

# Check original test labels
check = test_data[
    ["thread_id", "veracity_label"]
].merge(
    svm_predictions[["thread_id", "actual_label"]],
    on="thread_id",
    validate="one_to_one"
)

assert (
    check["veracity_label"] == check["actual_label"]
).all()

# Text features
X_text_train = train_data["text"].fillna("").astype(str)
X_text_test = test_data["text"].fillna("").astype(str)

# Graph features: exclude IDs and other non-predictive fields
excluded = {
    "thread_id",
    "post_id",
    "veracity_label",
    "text",
    "event"
}

graph_columns = [
    col for col in data.select_dtypes(include="number").columns
    if col not in excluded
]

X_graph_train = train_data[graph_columns]
X_graph_test = test_data[graph_columns]

y_train = train_data["veracity_label"]
y_test = test_data["veracity_label"]

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
print("Graph features:", len(graph_columns))

# TF-IDF configuration from tuned SVM
tfidf = TfidfVectorizer(
    max_features=20000,
    min_df=2,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_text_train_tfidf = tfidf.fit_transform(X_text_train)
X_text_test_tfidf = tfidf.transform(X_text_test)

print("Text feature shape:", X_text_train_tfidf.shape)

# Impute graph features using training data only
imputer = SimpleImputer(
    strategy="median",
    add_indicator=True
)

X_graph_train_imputed = imputer.fit_transform(X_graph_train)
X_graph_test_imputed = imputer.transform(X_graph_test)

# Scale numerical graph features
scaler = StandardScaler()

X_graph_train_scaled = scaler.fit_transform(
    X_graph_train_imputed
)

X_graph_test_scaled = scaler.transform(
    X_graph_test_imputed
)

print("Transformed graph shape:", X_graph_train_scaled.shape)

# Convert graph features to sparse matrices
from scipy.sparse import csr_matrix

X_graph_train_sparse = csr_matrix(X_graph_train_scaled)
X_graph_test_sparse = csr_matrix(X_graph_test_scaled)

# Combine text and graph features
X_train_combined = hstack([
    X_text_train_tfidf,
    X_graph_train_sparse
]).tocsr()

X_test_combined = hstack([
    X_text_test_tfidf,
    X_graph_test_sparse
]).tocsr()

print("Combined training shape:", X_train_combined.shape)
print("Combined testing shape:", X_test_combined.shape)

# Train Linear SVM
model = LinearSVC(
    C=1,
    class_weight="balanced",
    random_state=42,
    max_iter=20000
)

print("\nTraining combined Text + Graph SVM...")
model.fit(X_train_combined, y_train)

# Predict
predictions = model.predict(X_test_combined)

# Evaluate
accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

labels = ["false", "non-rumour", "true", "unverified"]

print("\nCOMBINED MODEL RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=labels,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=labels
))

# Save outputs
output_dir = ROOT / "outputs/integration"
output_dir.mkdir(parents=True, exist_ok=True)

prediction_output = pd.DataFrame({
    "thread_id": test_data["thread_id"].values,
    "actual_label": y_test.values,
    "predicted_label": predictions
})

prediction_output.to_csv(
    output_dir / "combined_predictions.csv",
    index=False
)

# Save model and preprocessing objects
model_dir = ROOT / "models/integration"
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "tfidf": tfidf,
    "imputer": imputer,
    "scaler": scaler,
    "classifier": model,
    "graph_columns": graph_columns
}, model_dir / "combined_text_graph_svm.pkl")

# Save evaluation results
results = {
    "model": "Combined TF-IDF + Graph Linear SVM",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "training_samples": len(train_data),
    "testing_samples": len(test_data),
    "text_features": X_text_train_tfidf.shape[1],
    "graph_features": len(graph_columns),
    "transformed_graph_features": X_graph_train_scaled.shape[1]
}

with open(output_dir / "combined_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSaved:")
print("- outputs/integration/combined_predictions.csv")
print("- outputs/integration/combined_results.json")
print("- models/integration/combined_text_graph_svm.pkl")
