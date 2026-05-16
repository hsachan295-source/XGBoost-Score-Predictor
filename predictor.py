"""
predictor.py
------------
Handles all model loading and inference logic for the XGBoost Score Predictor.
"""

import pickle
import numpy as np
import streamlit as st


# ---------------------------------------------------------------------------
# Constants – must match the feature order used during training
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "study_hours",
    "class_attendance",
    "sleep_hours",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]

CATEGORICAL_FEATURES = [
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]


# ---------------------------------------------------------------------------
# Resource loading – cached so the files are read only once per session
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    """Load and return the trained XGBoost model from disk."""
    with open("best_xgb_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_encoders():
    """Load and return the dict of LabelEncoders from disk."""
    with open("label_encoders.pkl", "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_score(inputs: dict) -> float:
    """
    Predict exam score for a single student.

    Parameters
    ----------
    inputs : dict
        Keys must match FEATURE_ORDER.  Categorical values should be the
        human-readable string (e.g. 'good', 'self-study').

    Returns
    -------
    float
        Predicted exam score (clamped to [0, 100]).
    """
    model = load_model()
    encoders = load_encoders()

    # Build feature vector in the correct order
    row = []
    for feature in FEATURE_ORDER:
        value = inputs[feature]
        if feature in CATEGORICAL_FEATURES:
            le = encoders[feature]
            value = le.transform([value])[0]
        row.append(float(value))

    X = np.array(row).reshape(1, -1)
    score = float(model.predict(X)[0])

    # Clamp to sensible range
    return max(0.0, min(100.0, score))


# ---------------------------------------------------------------------------
# Model metadata helpers
# ---------------------------------------------------------------------------
def get_model_params() -> dict:
    """Return a dict of key hyper-parameters for display in the UI."""
    model = load_model()
    return {
        "Algorithm": "XGBoost Regressor",
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "learning_rate": model.learning_rate,
        "objective": model.objective,
    }
