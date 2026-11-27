"""Loading, cleaning and encoding the Student Performance Factors data.

The same functions are used for training and for predicting on a new student,
so the word -> number conversions are always identical.
"""
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "StudentPerformanceFactors.csv"

TARGET = "Exam_Score"
MAX_SCORE = 100  # a paper cannot give more than 100 marks

# Ordered categories: the numbers keep the real order (Low < Medium < High ...)
LOW_MED_HIGH = {"Low": 0, "Medium": 1, "High": 2}
ORDINAL_MAPS = {
    "Parental_Involvement": LOW_MED_HIGH,
    "Access_to_Resources": LOW_MED_HIGH,
    "Motivation_Level": LOW_MED_HIGH,
    "Family_Income": LOW_MED_HIGH,
    "Teacher_Quality": LOW_MED_HIGH,
    "Parental_Education_Level": {"High School": 0, "College": 1, "Postgraduate": 2},
    "Distance_from_Home": {"Near": 0, "Moderate": 1, "Far": 2},
    "Peer_Influence": {"Negative": 0, "Neutral": 1, "Positive": 2},
}

# Two-value columns: one 0/1 switch is enough
YES_NO = {"No": 0, "Yes": 1}
BINARY_MAPS = {
    "Extracurricular_Activities": YES_NO,
    "Internet_Access": YES_NO,
    "Learning_Disabilities": YES_NO,
    "School_Type": {"Public": 0, "Private": 1},
    "Gender": {"Female": 0, "Male": 1},
}

# Number columns used by the web app: (min, max, typical value) in the training data.
# The app limits its sliders to these ranges, so it never has to guess outside them.
FEATURE_RANGES = {
    "Hours_Studied": (1, 44, 20),
    "Attendance": (60, 100, 80),
    "Previous_Scores": (50, 100, 75),
    "Tutoring_Sessions": (0, 8, 1),
    "Physical_Activity": (0, 6, 3),
}

# Columns Lasso gave (almost) zero weight and that did not help cross-validation
DROPPED_FEATURES = ["School_Type", "Gender", "Sleep_Hours"]


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download StudentPerformanceFactors.csv from Kaggle "
            "(see data/README.md) and put it in data/raw/."
        )
    return pd.read_csv(path)


def remove_impossible_scores(df: pd.DataFrame, max_score: int = MAX_SCORE) -> pd.DataFrame:
    """Drop rows whose exam score is above the maximum possible marks."""
    return df[df[TARGET] <= max_score].copy()


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn word columns into numbers.

    Raises an error if a word is not in the mapping, because `.map()` would
    otherwise silently turn it into a missing value.
    """
    out = df.copy()
    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        if col not in out.columns:
            continue
        mapped = out[col].map(mapping)
        unknown = out.loc[mapped.isna() & out[col].notna(), col].unique()
        if len(unknown) > 0:
            raise ValueError(f"Unknown values in '{col}': {list(unknown)}")
        out[col] = mapped
    return out


def split_xy(df_encoded: pd.DataFrame):
    """Separate the inputs (X) from the target (y)."""
    return df_encoded.drop(columns=TARGET), df_encoded[TARGET]


def build_pipeline(model) -> Pipeline:
    """Fill gaps with the median, scale, then fit the model.

    Keeping all steps in one pipeline means medians and scaling are learned
    from the training data only (no test-set leakage).
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )
