
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

CLASS_LABELS = [
    "false",
    "non-rumour",
    "true",
    "unverified"
]

N_SPLITS = 5
RANDOM_STATE = 42

# --------------------------------------------------
# 2. LOAD DATA AND ORIGINAL SVM PIPELINE
# --------------------------------------------------

data = pd.read_csv(
    ROOT / "data/processed/integration_dataset.csv"
)

original_test = pd.read_csv(
    ROOT / "outputs/detection/tuned_svm_predictions.csv"
)

text_template = joblib.load(
    ROOT / "models/detection/tuned_svm_pipeline.pkl"
)

# Preserve original test split
test_ids = set(original_test["thread_id"])

train_data = data[
    ~data["thread_id"].isin(test_ids)
].copy()

test_data = data[
    data["thread_id"].isin(test_ids)
].copy()

assert len(train_data) == 5139
assert len(test_data) == 1285

assert set(train_data["thread_id"]).isdisjoint(
    test_data["thread_id"]
)

# Verify test labels
check = test_data[
    ["thread_id", "veracity_label"]
].merge(
    original_test[["thread_id", "actual_label"]],
    on="thread_id",
    validate="one_to_one"
)

assert (
    check["veracity_label"] == check["actual_label"]
).all()

# Verify all classes are present
assert set(train_data["veracity_label"]) == set(CLASS_LABELS)

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))

# --------------------------------------------------
# 3. PREPARE TEXT AND GRAPH FEATURES
# --------------------------------------------------

X_text_train = (
    train_data["text"].fillna("").astype(str).reset_index(drop=True)
)

X_text_test = (
    test_data["text"].fillna("").astype(str).reset_index(drop=True)
)

y_train = train_data["veracity_label"].reset_index(drop=True)
y_test = test_data["veracity_label"].reset_index(drop=True)

# Exclude identifiers and targets
excluded = {
    "thread_id",
    "post_id",
    "veracity_label",
    "text",
    "event"
}

graph_columns = [
    col
    for col in data.select_dtypes(include="number").columns
    if col not in excluded
]

X_graph_train = train_data[
    graph_columns
].reset_index(drop=True)

X_graph_test = test_data[
    graph_columns
].reset_index(drop=True)

print("Graph features:", len(graph_columns))
print("Text model:", text_template)

# Encode labels using a fixed class order
label_to_id = {
    label: index
    for index, label in enumerate(CLASS_LABELS)
}

y_train_encoded = y_train.map(label_to_id).to_numpy()

# --------------------------------------------------
# 4. PREPARE OUT-OF-FOLD META FEATURES
# --------------------------------------------------

# Four SVM decision scores + four XGBoost probabilities
oof_features = np.zeros((len(train_data), 8))

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nGENERATING OUT-OF-FOLD PREDICTIONS")

for fold, (fit_idx, val_idx) in enumerate(
    skf.split(X_text_train, y_train),
    start=1
):

    print(f"\nFold {fold}/{N_SPLITS}")

    # --------------------------
    # TEXT MODEL: LINEAR SVM
    # --------------------------

    fold_text_model = clone(text_template)

    fold_text_model.fit(
        X_text_train.iloc[fit_idx],
        y_train.iloc[fit_idx]
    )

    svm_scores = fold_text_model.decision_function(
        X_text_train.iloc[val_idx]
    )

    # Ensure scores follow the fixed class order
    svm_class_order = list(fold_text_model.classes_)

    svm_scores = np.column_stack([
        svm_scores[:, svm_class_order.index(label)]
        for label in CLASS_LABELS
    ])

    # --------------------------
    # GRAPH MODEL: XGBOOST
    # --------------------------

    X_fold_train = X_graph_train.iloc[fit_idx]
    X_fold_val = X_graph_train.iloc[val_idx]

    y_fold_train = y_train_encoded[fit_idx]

    fold_imputer = SimpleImputer(strategy="median")

    X_fold_train_imputed = fold_imputer.fit_transform(
        X_fold_train
    )

    X_fold_val_imputed = fold_imputer.transform(
        X_fold_val
    )

    fold_classes = np.arange(len(CLASS_LABELS))

    fold_weights = compute_class_weight(
        class_weight="balanced",
        classes=fold_classes,
        y=y_fold_train
    )

    weight_mapping = dict(zip(fold_classes, fold_weights))

    sample_weights = np.array([
        weight_mapping[label]
        for label in y_fold_train
    ])

    fold_xgb = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASS_LABELS),
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    fold_xgb.fit(
        X_fold_train_imputed,
        y_fold_train,
        sample_weight=sample_weights,
        verbose=False
    )

    graph_probabilities = fold_xgb.predict_proba(
        X_fold_val_imputed
    )

    # --------------------------
    # COMBINE OOF SCORES
    # --------------------------

    oof_features[val_idx] = np.hstack([
        svm_scores,
        graph_probabilities
    ])

    print("Fold completed.")

# Verify OOF features
assert oof_features.shape == (5139, 8)
assert np.isfinite(oof_features).all()

print("\nOOF feature matrix:", oof_features.shape)

# --------------------------------------------------
# 5. TRAIN FUSION MODEL
# --------------------------------------------------

print("\nTRAINING FUSION CLASSIFIER")

meta_scaler = StandardScaler()

X_meta_train = meta_scaler.fit_transform(
    oof_features
)

fusion_model = LogisticRegression(
    C=1.0,
    max_iter=3000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

fusion_model.fit(
    X_meta_train,
    y_train
)

# --------------------------------------------------
# 6. TRAIN FINAL BASE MODELS ON ALL TRAINING DATA
# --------------------------------------------------

print("\nTRAINING FINAL TEXT MODEL")

final_text_model = clone(text_template)

final_text_model.fit(
    X_text_train,
    y_train
)

print("Final text model trained.")

print("\nTRAINING FINAL GRAPH MODEL")

final_imputer = SimpleImputer(strategy="median")

X_graph_train_imputed = final_imputer.fit_transform(
    X_graph_train
)

X_graph_test_imputed = final_imputer.transform(
    X_graph_test
)

final_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_LABELS)),
    y=y_train_encoded
)

final_weight_mapping = dict(
    enumerate(final_weights)
)

final_sample_weights = np.array([
    final_weight_mapping[label]
    for label in y_train_encoded
])

final_xgb = XGBClassifier(
    objective="multi:softprob",
    num_class=len(CLASS_LABELS),
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

final_xgb.fit(
    X_graph_train_imputed,
    y_train_encoded,
    sample_weight=final_sample_weights,
    verbose=False
)

print("Final graph model trained.")

# --------------------------------------------------
# 7. GENERATE TEST META FEATURES
# --------------------------------------------------

print("\nGENERATING TEST PREDICTIONS")

test_svm_scores = final_text_model.decision_function(
    X_text_test
)

test_svm_class_order = list(final_text_model.classes_)

test_svm_scores = np.column_stack([
    test_svm_scores[:, test_svm_class_order.index(label)]
    for label in CLASS_LABELS
])

test_graph_probabilities = final_xgb.predict_proba(
    X_graph_test_imputed
)

test_meta_features = np.hstack([
    test_svm_scores,
    test_graph_probabilities
])

X_meta_test = meta_scaler.transform(
    test_meta_features
)

# Final fusion prediction
predictions = fusion_model.predict(X_meta_test)

# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nLATE FUSION RESULTS")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=CLASS_LABELS,
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=CLASS_LABELS
))

# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

output_dir = ROOT / "outputs/integration"
output_dir.mkdir(parents=True, exist_ok=True)

model_dir = ROOT / "models/integration"
model_dir.mkdir(parents=True, exist_ok=True)

# Predictions
prediction_output = pd.DataFrame({
    "thread_id": test_data["thread_id"].values,
    "actual_label": y_test.values,
    "predicted_label": predictions
})

prediction_output.to_csv(
    output_dir / "late_fusion_predictions.csv",
    index=False
)

# Save OOF meta features for reproducibility
oof_output = pd.DataFrame(
    oof_features,
    columns=[
        f"svm_score_{label}" for label in CLASS_LABELS
    ] + [
        f"xgb_probability_{label}" for label in CLASS_LABELS
    ]
)

oof_output.insert(
    0,
    "thread_id",
    train_data["thread_id"].values
)

oof_output.insert(
    1,
    "actual_label",
    y_train.values
)

oof_output.to_csv(
    output_dir / "late_fusion_oof_features.csv",
    index=False
)

# Save complete inference bundle
joblib.dump({
    "text_model": final_text_model,
    "graph_imputer": final_imputer,
    "graph_model": final_xgb,
    "graph_columns": graph_columns,
    "meta_scaler": meta_scaler,
    "fusion_model": fusion_model,
    "class_labels": CLASS_LABELS
}, model_dir / "late_fusion_model.pkl")

# Save results
results = {
    "model": "Late Fusion: Linear SVM + XGBoost + Logistic Regression",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "training_samples": len(train_data),
    "testing_samples": len(test_data),
    "oof_folds": N_SPLITS,
    "text_features": "Existing tuned SVM",
    "graph_features": graph_columns,
    "fusion_features": 8,
    "classes": CLASS_LABELS
}

with open(output_dir / "late_fusion_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSAVED:")
print("- outputs/integration/late_fusion_predictions.csv")
print("- outputs/integration/late_fusion_oof_features.csv")
print("- outputs/integration/late_fusion_results.json")
print("- models/integration/late_fusion_model.pkl")
