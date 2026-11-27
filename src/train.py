"""Train, evaluate and save the final model.

Run from the project root:
    python -m src.train
"""
import json

import joblib
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from .data_prep import (
    DROPPED_FEATURES,
    ROOT,
    build_pipeline,
    encode_features,
    load_data,
    remove_impossible_scores,
    split_xy,
)

RANDOM_STATE = 42
MODEL_PATH = ROOT / "models" / "student_score_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"


def cv_r2(model, X, y):
    """Mean and std of R2 over 5 shuffled folds, with the whole pipeline inside."""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(build_pipeline(model), X, y, cv=kf, scoring="r2")
    return float(scores.mean()), float(scores.std())


def main():
    df = remove_impossible_scores(load_data())
    X, y = split_xy(encode_features(df))
    print(f"Rows after cleaning: {len(df)} | features: {X.shape[1]}")

    # 1) Compare the three model types (5-fold cross-validation, all features)
    candidates = {
        "Linear": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "Lasso (alpha=0.01)": Lasso(alpha=0.01),
    }
    model_cv = {}
    for name, model in candidates.items():
        mean, std = cv_r2(model, X, y)
        model_cv[name] = {"r2_mean": round(mean, 4), "r2_std": round(std, 4)}
        print(f"{name:20s} CV R2 = {mean:.4f} +/- {std:.4f}")

    # 2) Feature selection experiments with Ridge
    X_drop2 = X.drop(columns=["School_Type", "Gender"])
    X_drop3 = X.drop(columns=DROPPED_FEATURES)
    X_new = X_drop2.copy()
    X_new["Hours_x_Attendance"] = X_new["Hours_Studied"] * X_new["Attendance"]
    experiments = {
        "All 19 columns": X,
        "Drop School_Type, Gender": X_drop2,
        "Drop School_Type, Gender, Sleep_Hours": X_drop3,
        "Drop 2 + Hours x Attendance": X_new,
    }
    feature_cv = {}
    for name, Xexp in experiments.items():
        mean, std = cv_r2(Ridge(alpha=1.0), Xexp, y)
        feature_cv[name] = {"r2_mean": round(mean, 4), "r2_std": round(std, 4)}
        print(f"{name:40s} CV R2 = {mean:.4f} +/- {std:.4f}")

    # 3) Hold-out check of the final model (80/20 split)
    cols = [c for c in X.columns if c not in DROPPED_FEATURES]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X[cols], y, test_size=0.2, random_state=RANDOM_STATE
    )
    final = build_pipeline(Ridge(alpha=1.0)).fit(X_tr, y_tr)
    pred = final.predict(X_te)
    res = np.abs(y_te.to_numpy() - pred)
    holdout = {
        "r2": round(float(r2_score(y_te, pred)), 3),
        "mae": round(float(mean_absolute_error(y_te, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
        "within_1_mark_pct": round(float((res <= 1).mean() * 100), 1),
        "within_2_marks_pct": round(float((res <= 2).mean() * 100), 1),
    }
    print("Hold-out (20% test):", holdout)

    # 4) Fit on all rows and save (settings were chosen with cross-validation)
    final_all = build_pipeline(Ridge(alpha=1.0)).fit(X[cols], y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final_all, "columns": cols}, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH.relative_to(ROOT)}")

    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "rows_after_cleaning": int(len(df)),
                "model_comparison_cv": model_cv,
                "feature_experiments_cv": feature_cv,
                "holdout_final_model": holdout,
                "final_features": cols,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
