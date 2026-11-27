"""Predict the exam score of one student using the saved model.

Run from the project root:
    python -m src.predict
"""
import joblib
import pandas as pd

from .data_prep import ROOT, encode_features

MODEL_PATH = ROOT / "models" / "student_score_model.joblib"

# A new student, written with the original words (the same format as the CSV)
EXAMPLE_STUDENT = {
    "Hours_Studied": 23,
    "Attendance": 84,
    "Parental_Involvement": "Low",
    "Access_to_Resources": "High",
    "Extracurricular_Activities": "No",
    "Previous_Scores": 73,
    "Motivation_Level": "Low",
    "Internet_Access": "Yes",
    "Tutoring_Sessions": 0,
    "Family_Income": "Low",
    "Teacher_Quality": "Medium",
    "Peer_Influence": "Positive",
    "Physical_Activity": 3,
    "Learning_Disabilities": "No",
    "Parental_Education_Level": "High School",
    "Distance_from_Home": "Near",
}


def load_model(path=MODEL_PATH):
    """Return the saved pipeline and the list of columns it expects."""
    bundle = joblib.load(path)
    return bundle["model"], bundle["columns"]


def _prepare_row(student: dict, columns: list) -> pd.DataFrame:
    row = encode_features(pd.DataFrame([student]))
    missing = [c for c in columns if c not in row.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    return row[columns]


def predict_score(student: dict) -> float:
    """Predict the exam score for one student given as a dict of raw values."""
    model, columns = load_model()
    return float(model.predict(_prepare_row(student, columns))[0])


def explain_score(student: dict, model_bundle=None) -> dict:
    """Predict the score and show how much each column pushed it up or down.

    All columns are scaled so that an average student has a value of 0 in every
    column. Because the model is linear, the prediction is then

        score = baseline + sum(effects)

    where `baseline` is the score of an average student and each effect is
    (weight x scaled value) for one column.
    """
    model, columns = model_bundle if model_bundle is not None else load_model()
    row = _prepare_row(student, columns)
    scaled = model[:-1].transform(row)[0]
    linear = model.named_steps["model"]
    effects = pd.Series(linear.coef_ * scaled, index=columns).sort_values()
    return {
        "score": float(model.predict(row)[0]),
        "baseline": float(linear.intercept_),
        "effects": effects,
    }


if __name__ == "__main__":
    print(f"Predicted exam score: {predict_score(EXAMPLE_STUDENT):.1f}")
