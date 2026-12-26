"""Student Exam Score Predictor - Linear Regression model B.

Dataset: Student Performance Factors, Zenodo record 18338186,
DOI 10.5281/zenodo.18338186, licence CC BY 4.0 (Copyright Yu Chao).
Target: Exam_Score.

Provenance limitations, stated transparently:
    The Zenodo README documents the schema but gives no data-collection
    provenance, and a dataset of the same name, size (6,607 x 20) and file
    size circulates on Kaggle under CC0. We therefore cite the Zenodo DOI
    as instructed, treat results as a modelling exercise on this file, and
    do not claim the data represents any real student population.

Leakage check: no input column is derived from Exam_Score.
Previous_Scores is an earlier score, and Hours_Studied/Attendance/
Tutoring_Sessions describe behaviour before the exam, so they are
legitimate for a pre-exam estimate. experiments.py reports a sensitivity
model without Previous_Scores. The deployed model is explicitly Linear
Regression; Dummy, Ridge, Decision Tree, Random Forest and
HistGradientBoosting are comparisons.

Data-quality findings from Phase 1 inspection (kept, not silently fixed):
    - Exactly ONE row has Exam_Score = 101 (above the apparent 0-100 scale);
      one row has 100, the rest are 55-99. The 101 row is kept as-is and
      documented; a single row in 6,607 cannot materially move MAE/R2, and
      deleting it silently would be worse than reporting it.
    - Missing values exist only in three categorical columns, but the real
      counts are Teacher_Quality 78, Parental_Education_Level 90,
      Distance_from_Home 67 (235 total) - the README's claim of 78 in each
      is wrong for two columns. Missing is handled as its own explicit
      "Missing" category (the README's auditable Option A), fitted inside
      the pipeline so no test information leaks into preprocessing.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ai_models.evaluation import actual_vs_predicted, regression_metrics
from config import DATA_DIR, RANDOM_SEED, TEST_SIZE

DATA_PATH = DATA_DIR / "regression_exam" / "Student_Performance_Factors.csv"
MODEL_PATH = Path(__file__).resolve().parent / "saved" / "regression_exam.joblib"

NUMERIC_FEATURES = [
    "Hours_Studied", "Attendance", "Sleep_Hours",
    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity",
]
CATEGORICAL_FEATURES = [
    "Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
    "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Learning_Disabilities",
    "Parental_Education_Level", "Distance_from_Home", "Gender",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Exam_Score"


def load_data() -> pd.DataFrame:
    """Load the Zenodo CSV exactly as downloaded (101 row included)."""
    return pd.read_csv(DATA_PATH)


def data_quality_notes(frame: pd.DataFrame) -> dict:
    """Recompute the documented quality facts from the file itself."""
    missing = frame.isna().sum()
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "missing_by_column": missing[missing > 0].to_dict(),
        "exam_score_min": int(frame[TARGET].min()),
        "exam_score_max": int(frame[TARGET].max()),
        "rows_above_100": int((frame[TARGET] > 100).sum()),
    }


def build_pipeline(model=None, dense: bool = False,
                   features: list | None = None) -> Pipeline:
    """Missing-as-category imputation + one-hot encoding + model.

    The imputer sits inside the pipeline, so it is fitted on training data
    only and applied identically to new user-entered students.
    `dense=True` only changes matrix representation for
    HistGradientBoosting. `features` supports sensitivity runs.
    """
    used = features or FEATURES
    categorical = [c for c in CATEGORICAL_FEATURES if c in used]
    numeric = [c for c in NUMERIC_FEATURES if c in used]
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore",
                                 sparse_output=not dense)),
    ])
    preprocessing = ColumnTransformer([
        ("categorical", categorical_steps, categorical),
        ("numeric", "passthrough", numeric),
    ])
    return Pipeline([("preprocessing", preprocessing),
                     ("model", model if model is not None else LinearRegression())])


def needs_dense(model) -> bool:
    return isinstance(model, HistGradientBoostingRegressor)


def comparison_models() -> dict:
    """Untuned comparison set; Linear Regression is the deployed model."""
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "Dummy (median)": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            random_state=RANDOM_SEED),
    }


def train_and_evaluate() -> dict:
    """Train Linear Regression + comparisons; evaluate on held-out test.

    Lightweight GUI path. CV/tuning/error analysis: ai_models/experiments.py.
    Rows are independent students (not a time series), so a shuffled split
    is correct; a chronological split would be meaningless here.
    """
    frame = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame[TARGET],
        test_size=TEST_SIZE, random_state=RANDOM_SEED,
    )
    models = {}
    for name, model in comparison_models().items():
        pipeline = build_pipeline(model, dense=needs_dense(model))
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        models[name] = {
            "pipeline": pipeline,
            "metrics": regression_metrics(y_test, predictions),
            "train_metrics": regression_metrics(
                y_train, pipeline.predict(x_train)),
            "y_pred": predictions,
        }
    deployed = models["Linear Regression"]
    pipeline = deployed["pipeline"]
    predictions = deployed["y_pred"]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    encoded_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefficients = pd.Series(
        pipeline.named_steps["model"].coef_, index=encoded_names
    ).sort_values(key=abs, ascending=False)

    return {
        "rows": len(frame),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "features_used": FEATURES,
        "pipeline": pipeline,
        "deployed_name": "Linear Regression",
        "models": models,
        "metrics": deployed["metrics"],
        "train_metrics": deployed["train_metrics"],
        "actual_vs_predicted": actual_vs_predicted(y_test, predictions),
        "coefficients": coefficients,
        "intercept": float(pipeline.named_steps["model"].intercept_),
        "data_quality": data_quality_notes(frame),
        "x_test": x_test, "y_test": y_test,
    }


def predict_new_student(student: dict, pipeline=None) -> dict:
    """Predict Exam_Score for one user-entered student.

    Categorical values may be None (treated as the "Missing" category).
    Display value is clipped to 0-100; metrics always use raw predictions.
    """
    missing = [feature for feature in FEATURES if feature not in student]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    if pipeline is None:
        pipeline = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{feature: student[feature] for feature in FEATURES}])
    raw = float(pipeline.predict(row)[0])
    display = min(max(raw, 0.0), 100.0)
    return {
        "predicted_exam_score_raw": raw,
        "predicted_exam_score_display": display,
        "explanation": (
            f"Estimated exam score is about {display:.1f} out of 100, based "
            "on study hours, attendance, previous scores, tutoring and "
            "background factors in this dataset. It is an estimate from a "
            "linear model, not a guaranteed result."
        ),
    }


EXAMPLE_STUDENT = {
    "Hours_Studied": 20, "Attendance": 90, "Sleep_Hours": 7,
    "Previous_Scores": 75, "Tutoring_Sessions": 2, "Physical_Activity": 3,
    "Parental_Involvement": "Medium", "Access_to_Resources": "Medium",
    "Extracurricular_Activities": "Yes", "Motivation_Level": "High",
    "Internet_Access": "Yes", "Family_Income": "Medium",
    "Teacher_Quality": "High", "School_Type": "Public",
    "Peer_Influence": "Positive", "Learning_Disabilities": "No",
    "Parental_Education_Level": "College", "Distance_from_Home": "Near",
    "Gender": "Female",
}


if __name__ == "__main__":
    outcome = train_and_evaluate()
    metrics = outcome["metrics"]
    print(f"Rows: {outcome['rows']}  train: {outcome['train_rows']}  "
          f"test: {outcome['test_rows']}")
    print(f"Data quality: {outcome['data_quality']}")
    print(f"MAE={metrics['mae']:.4f} marks  RMSE={metrics['rmse']:.4f}  "
          f"R2={metrics['r2']:.4f}")
    print("\nActual vs predicted (first 10 test rows):")
    print(outcome["actual_vs_predicted"].head(10).round(2).to_string(index=False))
    print("\nLargest coefficients:")
    print(outcome["coefficients"].head(8).round(3).to_string())
    example = predict_new_student(EXAMPLE_STUDENT, outcome["pipeline"])
    print(f"\nExample new student -> Exam_Score about "
          f"{example['predicted_exam_score_display']:.2f} / 100")
    print(example["explanation"])
