
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

# Load predictions from tuned SVM
df = pd.read_csv(
    "outputs/detection/tuned_svm_predictions.csv"
)

print("Available columns:")
print(df.columns.tolist())

print("\nDataset shape:", df.shape)

# Display sample predictions
print("\nSample predictions:")
print(df.head())

# Identify prediction errors
# Update these column names if your CSV uses different names.
actual_col = "actual_label"
predicted_col = "predicted_label"

if actual_col not in df.columns or predicted_col not in df.columns:
    raise ValueError(
        "Expected columns not found. "
        "Check the displayed column names and update actual_col "
        "and predicted_col."
    )

errors = df[df[actual_col] != df[predicted_col]].copy()

print("\nTotal test samples:", len(df))
print("Incorrect predictions:", len(errors))
print("Correct predictions:", len(df) - len(errors))

print("\nError distribution by actual class:")
print(errors[actual_col].value_counts())

print("\nUnverified class errors:")
unverified_errors = errors[
    errors[actual_col] == "unverified"
]

print(unverified_errors.head(20).to_string(index=False))

# Save error analysis
errors.to_csv(
    "outputs/detection/misclassified_samples.csv",
    index=False
)

print("\nSaved misclassified samples successfully.")
