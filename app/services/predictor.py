
import joblib
from pathlib import Path
from functools import lru_cache


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "detection"
    / "tuned_svm_pipeline.pkl"
)


@lru_cache(maxsize=1)
def load_model():
    """Load the trained Linear SVM pipeline once."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_tweet(text):
    """Predict the PHEME veracity category of a tweet."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a valid tweet.")

    model = load_model()

    prediction = model.predict([text])[0]

    decision_scores = model.decision_function([text])[0]

    scores = {
        label: float(score)
        for label, score in zip(
            model.classes_,
            decision_scores
        )
    }

    return {
        "prediction": prediction,
        "decision_scores": scores
    }
