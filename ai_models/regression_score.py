"""Student Academic Score Predictor - Linear Regression model A.

Dataset: UCI Student Performance (320), Portuguese course file ONLY
(student-por.csv, 649 rows) - Gul's Phase 2 decision. The Mathematics file
is not combined in, because 382 students appear in both files and combining
them could put the same student in both train and test (leakage).
Citation: Cortez & Silva (2008), CC BY 4.0.
Target: G3, the final grade on a 0-20 scale.

Prediction timing / leakage (important): G1 and G2 are the first- and
second-period grades in the same course, recorded BEFORE the final grade
G3 exists. They are therefore legitimate inputs for the stated prediction
point - "estimate G3 after G2 is known" - and are not target leakage.
They would only be leakage for a first-day prediction claim, which this
project does not make. experiments.py also reports a sensitivity model
without G1/G2 so the cost of predicting earlier is quantified honestly.
The deployed model is explicitly Linear Regression; Dummy, Ridge,
Decision Tree, Random Forest and HistGradientBoosting are comparisons.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ai_models.evaluation import actual_vs_predicted, regression_metrics
from config import DATA_DIR, RANDOM_SEED, TEST_SIZE

DATA_PATH = DATA_DIR / "regression_score" / "student-por.csv"
MODEL_PATH = Path(__file__).resolve().parent / "saved" / "regression_score.joblib"

# Meaningful features selected from the 32 available: earlier grades, study
# habits, background and support. Sensitive/noise columns (e.g. romantic,
# alcohol use) are left out deliberately.
NUMERIC_FEATURES = [
    "G1", "G2", "studytime", "failures", "absences",
    "age", "Medu", "Fedu", "traveltime", "freetime", "health",
]
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "schoolsup", "famsup",
    "paid", "activities", "higher", "internet",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "G3"


def load_data() -> pd.DataFrame:
    """Load the Portuguese file (semicolon-separated)."""
    return pd.read_csv(DATA_PATH, sep=";")


def build_pipeline(model=None, dense: bool = False,
                   features: list | None = None) -> Pipeline:
    """One-hot encode categories; numeric features pass through unchanged.

    No scaling: Linear Regression coefficients then stay in grade points,
    which makes them explainable (e.g. the G2 coefficient is roughly how
    many final-grade points one extra G2 point is associated with).
    `dense=True` only changes matrix representation for
    HistGradientBoosting. `features` supports the no-G1/G2 sensitivity run.
    Preprocessing is fitted inside the pipeline on training data only.
    """
    used = features or FEATURES
    categorical = [c for c in CATEGORICAL_FEATURES if c in used]
    numeric = [c for c in NUMERIC_FEATURES if c in used]
    preprocessing = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=not dense), categorical),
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
        "x_test": x_test, "y_test": y_test,
    }


def predict_new_student(student: dict, pipeline=None) -> dict:
    """Predict G3 for one user-entered student.

    Returns the raw model output plus a display value clipped to the valid
    0-20 grade range (clipping is for display only; metrics use raw values).
    """
    missing = [feature for feature in FEATURES if feature not in student]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    if pipeline is None:
        pipeline = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{feature: student[feature] for feature in FEATURES}])
    raw = float(pipeline.predict(row)[0])
    display = min(max(raw, 0.0), 20.0)
    return {
        "predicted_g3_raw": raw,
        "predicted_g3_display": display,
        "explanation": (
            f"Estimated final grade (G3) is about {display:.1f} out of 20, "
            "based mainly on the earlier grades G1/G2 plus study time, "
            "failures, absences and background factors. This estimate is "
            "made after G2 exists, not at the start of the course."
        ),
    }


EXAMPLE_STUDENT = {
    "G1": 12, "G2": 13, "studytime": 2, "failures": 0, "absences": 4,
    "age": 17, "Medu": 3, "Fedu": 3, "traveltime": 1, "freetime": 3,
    "health": 4, "school": "GP", "sex": "F", "address": "U",
    "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "yes", "higher": "yes", "internet": "yes",
}


if __name__ == "__main__":
    outcome = train_and_evaluate()
    metrics = outcome["metrics"]
    print(f"Portuguese-only rows: {outcome['rows']}  train: {outcome['train_rows']}  "
          f"test: {outcome['test_rows']}")
    print(f"MAE={metrics['mae']:.4f} grade points  RMSE={metrics['rmse']:.4f}  "
          f"R2={metrics['r2']:.4f}")
    print("\nActual vs predicted (first 10 test rows):")
    print(outcome["actual_vs_predicted"].head(10).round(2).to_string(index=False))
    print("\nLargest coefficients:")
    print(outcome["coefficients"].head(8).round(3).to_string())
    example = predict_new_student(EXAMPLE_STUDENT, outcome["pipeline"])
    print(f"\nExample new student -> G3 about {example['predicted_g3_display']:.2f} / 20")
    print(example["explanation"])
