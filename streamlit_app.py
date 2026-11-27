"""Streamlit web app: predict a student's exam score.

Run from the project root:
    streamlit run streamlit_app.py
"""
import json

import matplotlib.pyplot as plt
import streamlit as st

from src.data_prep import BINARY_MAPS, FEATURE_RANGES, ORDINAL_MAPS, ROOT
from src.predict import explain_score, load_model

st.set_page_config(page_title="Exam Score Predictor", page_icon="🎓", layout="wide")

METRICS_PATH = ROOT / "reports" / "metrics.json"
FIGURES = ROOT / "reports" / "figures"

NUMBER_LABELS = {
    "Hours_Studied": "Hours studied per week",
    "Attendance": "Attendance (%)",
    "Previous_Scores": "Previous exam score",
    "Tutoring_Sessions": "Tutoring sessions",
    "Physical_Activity": "Physical activity",
}
CATEGORY_DEFAULTS = {
    "Extracurricular_Activities": "Yes",
    "Motivation_Level": "Medium",
    "Parental_Involvement": "Medium",
    "Access_to_Resources": "Medium",
    "Internet_Access": "Yes",
    "Teacher_Quality": "Medium",
    "Peer_Influence": "Positive",
    "Learning_Disabilities": "No",
    "Family_Income": "Medium",
    "Parental_Education_Level": "High School",
    "Distance_from_Home": "Near",
}
ALL_CATEGORIES = {**ORDINAL_MAPS, **BINARY_MAPS}


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def pretty(col: str) -> str:
    return col.replace("_", " ")


def number_input(col: str) -> int:
    low, high, typical = FEATURE_RANGES[col]
    return st.slider(NUMBER_LABELS[col], int(low), int(high), int(typical))


def category_input(col: str) -> str:
    options = list(ALL_CATEGORIES[col].keys())
    default = options.index(CATEGORY_DEFAULTS[col])
    return st.selectbox(pretty(col), options, index=default)


def effects_chart(effects):
    colors = ["#55A868" if v >= 0 else "#C44E52" for v in effects.values]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([pretty(c) for c in effects.index], effects.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Marks added (+) or removed (-) compared with an average student")
    fig.tight_layout()
    return fig


st.title("🎓 Exam Score Predictor")
st.caption(
    "A Ridge regression model trained on 6,606 students from the Kaggle "
    "'Student Performance Factors' dataset."
)

tab_predict, tab_model, tab_about = st.tabs(["Predict", "How good is the model?", "About"])

# ------------------------------------------------------------------ Predict
with tab_predict:
    st.write("Describe a student and press the button. Sliders only cover the range of the training data.")
    with st.form("student_form"):
        left, right = st.columns(2)
        student = {}
        with left:
            st.subheader("Study habits")
            for col in ["Hours_Studied", "Attendance", "Previous_Scores",
                        "Tutoring_Sessions", "Physical_Activity"]:
                student[col] = number_input(col)
            for col in ["Extracurricular_Activities", "Motivation_Level"]:
                student[col] = category_input(col)
        with right:
            st.subheader("School and support")
            for col in ["Parental_Involvement", "Access_to_Resources", "Internet_Access",
                        "Teacher_Quality", "Peer_Influence", "Learning_Disabilities"]:
                student[col] = category_input(col)
            st.subheader("Background")
            for col in ["Family_Income", "Parental_Education_Level", "Distance_from_Home"]:
                student[col] = category_input(col)
        submitted = st.form_submit_button("Predict exam score")

    if submitted:
        result = explain_score(student, get_model())
        shown = min(100.0, max(0.0, result["score"]))
        st.metric("Predicted exam score", f"{shown:.1f} / 100")

        metrics = get_metrics()
        if metrics:
            within = metrics["holdout_final_model"]["within_1_mark_pct"]
            st.caption(
                f"On held-out test students, {within}% of predictions were within 1 mark. "
                "Rare students with very high scores (above 80) cannot be predicted from these columns."
            )

        st.subheader("What moved the prediction?")
        st.write(
            f"An average student is predicted about **{result['baseline']:.1f}** marks. "
            "Each bar shows how much one answer adds or removes compared with that average."
        )
        st.pyplot(effects_chart(result["effects"]))
        st.caption("These are patterns in this dataset, not proof that changing a habit would change a score.")
    else:
        st.info("Fill in the form and press **Predict exam score**.")

# ------------------------------------------------------------------ Model quality
with tab_model:
    metrics = get_metrics()
    if metrics is None:
        st.warning("Run `python -m src.train` to create reports/metrics.json.")
    else:
        hold = metrics["holdout_final_model"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R² (hold-out test)", hold["r2"])
        c2.metric("Average miss (MAE)", f"{hold['mae']} marks")
        c3.metric("Within 1 mark", f"{hold['within_1_mark_pct']}%")
        c4.metric("Within 2 marks", f"{hold['within_2_marks_pct']}%")

        st.subheader("Model comparison (5-fold cross-validated R²)")
        rows = [
            {"Model": name, "Mean R²": v["r2_mean"], "Std": v["r2_std"]}
            for name, v in metrics["model_comparison_cv"].items()
        ]
        st.dataframe(rows, hide_index=True)
        st.write(
            "All three models score the same. With 19 columns and over 5,000 training rows, "
            "plain linear regression does not overfit much, so Ridge and Lasso add little here."
        )

        st.subheader("Feature selection (Ridge, cross-validated R²)")
        rows = [
            {"Columns used": name, "Mean R²": v["r2_mean"], "Std": v["r2_std"]}
            for name, v in metrics["feature_experiments_cv"].items()
        ]
        st.dataframe(rows, hide_index=True)

    fig_path = FIGURES / "actual_vs_predicted.png"
    if fig_path.exists():
        st.subheader("Actual vs predicted (test set)")
        st.image(str(fig_path), width=520)
        st.write("The points hug the dashed line, except a few students with very high scores that the model misses.")

# ------------------------------------------------------------------ About
with tab_about:
    st.markdown(
        """
**Data:** [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
on Kaggle (6,607 students, 19 input columns).

**Method:** cleaning, encoding words as numbers, leak-free scaling inside a scikit-learn
pipeline, Linear / Ridge / Lasso compared with cross-validation, feature selection, and a final
Ridge model with 16 columns.

**Limitations**
- Typical students are predicted almost perfectly, which real exam data rarely allows. The dataset
  may be synthetic or generated by a simple rule (not verified), so results may not carry over to real students.
- Students with very high scores (above 80) are predicted badly.
- Weights describe patterns in this data, not cause and effect.

**Code:** add your GitHub link here.
        """
    )
