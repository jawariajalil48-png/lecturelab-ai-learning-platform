"""Student Academic Outcome Predictor - classification model.

Dataset: UCI Predict Students' Dropout and Academic Success (697).
Citation: Realinho et al. (2021), DOI 10.24432/C5MC89, CC BY 4.0.
Target: Target, with three classes - Dropout, Enrolled, Graduate.

Prediction point and leakage (important):
    The dataset mixes information known at enrolment with academic
    performance at the end of semesters 1 and 2 (the 12 "Curricular units"
    columns). Using semester results to "predict early" would be data
    leakage - the model would peek at the future. The primary model here
    therefore uses ONLY enrolment-time features, so the claim "early
    warning at enrolment" is honest. This makes the task harder and the
    scores lower than a leaky model, which is exactly the point.

Models compared on the same split and preprocessing: Dummy (most
frequent), Logistic Regression, Decision Tree, Random Forest and
HistGradientBoosting (XGBoost is not installed in this project, so it is
not silently added as a dependency). Full cross-validation, tuning and
error analysis live in ai_models/experiments.py and ML_EXPERIMENTS.md;
the deployed model is chosen by the one-standard-error rule on
stratified-CV macro F1 on the training set only (simplest tuned model
within 1 SE of the best; selection never uses the test set).
Classes are imbalanced (Graduate 2,209 / Dropout 1,421 / Enrolled 794),
so the split is stratified and evaluation reports macro
precision/recall/F1 and balanced accuracy as well as accuracy.
Predictions are probabilities, not certainties about a student.
"""

from pathlib import Path

import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ai_models.evaluation import classification_metrics
from config import BASE_DIR, DATA_DIR, RANDOM_SEED, TEST_SIZE

DATA_PATH = DATA_DIR / "classification" / "data.csv"
# Deployed (best honest) model; the Random Forest artifact is also kept
# under its original name for comparison/backward compatibility.
MODEL_PATH = Path(__file__).resolve().parent / "saved" / "classification.joblib"
RF_MODEL_PATH = Path(__file__).resolve().parent / "saved" / "classification_rf.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
LABELS = ["Dropout", "Enrolled", "Graduate"]

# Columns that only exist AFTER semesters 1 and 2 - excluded to prevent leakage.
SEMESTER_COLUMNS = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]

# Integer codes that are really categories (e.g. Course 9119 = Informatics
# Engineering). One-hot encoding stops the model treating code numbers as
# quantities where bigger means more.
CATEGORICAL_FEATURES = [
    "Marital status", "Application mode", "Course",
    "Daytime/evening attendance", "Previous qualification", "Nacionality",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]

# Genuine quantities and 0/1 flags known at enrolment.
NUMERIC_FEATURES = [
    "Application order", "Previous qualification (grade)", "Admission grade",
    "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder",
    "Age at enrollment", "International",
    "Unemployment rate", "Inflation rate", "GDP",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES  # 24 enrolment-time features

EXPLANATIONS = {
    "Dropout": "The model estimates this student is most likely to leave "
               "without graduating, based on enrolment-time information. "
               "This is an early-warning signal for support, not a certainty.",
    "Enrolled": "The model estimates this student is most likely to still "
                "be enrolled at the end of the normal course duration.",
    "Graduate": "The model estimates this student is most likely to "
                "graduate within the normal course duration.",
}


def load_data() -> pd.DataFrame:
    """Load the UCI 697 CSV (semicolon-separated, with a BOM).

    Column names are stripped of whitespace - the raw file hides a trailing
    tab in 'Daytime/evening attendance', which would break feature lookup.
    """
    frame = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    frame.columns = [column.strip() for column in frame.columns]
    return frame


def build_pipeline(model, dense: bool = False) -> Pipeline:
    """Preprocessing + model in one leakage-safe pipeline.

    Keeping preprocessing inside the pipeline means it is fitted on the
    training data only - another leakage safeguard - and the exact same
    steps are applied to new user-entered students at prediction time.
    `dense=True` only changes the one-hot matrix representation (values
    are identical); HistGradientBoosting requires dense input.
    """
    preprocessing = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore",
                                      sparse_output=not dense),
         CATEGORICAL_FEATURES),
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


def needs_dense(model) -> bool:
    """HistGradientBoosting does not accept sparse one-hot matrices."""
    return isinstance(model, HistGradientBoostingClassifier)


def base_models() -> dict:
    """The untuned comparison set, in reporting order."""
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_SEED),
    }


def deployed_spec() -> dict:
    """Deployed model name/params chosen by train-only CV (metrics.json).

    Falls back to untuned Logistic Regression if the experiment file has
    not been generated yet; run `python -m ai_models.train_all` to create
    it. The test set is never used for this choice.
    """
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        deployed = data["classification"]["deployed"]
        return {"name": deployed["name"],
                "params": deployed.get("params", {}),
                "basis": deployed.get("selection_basis", "")}
    except (OSError, KeyError, TypeError, ValueError):
        return {"name": "Logistic Regression", "params": {},
                "basis": "Fallback before metrics.json is generated."}


def make_model(name: str, params: dict | None = None):
    """Instantiate a comparison model, optionally with tuned parameters."""
    model = base_models()[name]
    if params:
        clean = {key.removeprefix("model__"): value
                 for key, value in params.items()}
        model.set_params(**clean)
    return model


def train_and_evaluate() -> dict:
    """Train the comparison set + deployed model; evaluate on held-out test.

    This is the lightweight path used by the GUI. Cross-validation and
    tuning (which selected the deployed model) are in
    ai_models/experiments.py; here the deployed pipeline is retrained on
    the same training split with the selected parameters.
    """
    frame = load_data()
    features = frame[FEATURES]
    target = frame["Target"]

    # Stratified split keeps the class proportions equal in train and test.
    # These rows are independent students, not a time series, so a shuffled
    # stratified split (not a chronological one) is the correct design.
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=target,
    )

    def evaluate(pipeline):
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        train_predictions = pipeline.predict(x_train)
        return {
            "pipeline": pipeline,
            "metrics": classification_metrics(
                y_test, predictions, LABELS,
                y_proba=pipeline.predict_proba(x_test),
                proba_labels=list(pipeline.classes_)),
            "train_metrics": classification_metrics(
                y_train, train_predictions, LABELS),
            "y_test": y_test,
            "y_pred": predictions,
        }

    results = {name: evaluate(build_pipeline(model, dense=needs_dense(model)))
               for name, model in base_models().items()}

    spec = deployed_spec()
    deployed_model = make_model(spec["name"], spec["params"])
    deployed = evaluate(build_pipeline(
        deployed_model, dense=needs_dense(deployed_model)))
    deployed.update({"name": spec["name"], "params": spec["params"],
                     "selection_basis": spec["basis"]})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed["pipeline"], MODEL_PATH, compress=3)
    joblib.dump(results["Random Forest"]["pipeline"], RF_MODEL_PATH, compress=3)

    return {
        "rows": len(frame),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "class_counts": {str(k): int(v) for k, v in
                         target.value_counts().items()},
        "features_used": FEATURES,
        "features_excluded_for_leakage": SEMESTER_COLUMNS,
        "models": results,
        "deployed": deployed,
        "deployed_name": spec["name"],
        "x_test": x_test,
        "y_test": y_test,
    }


def feature_importance(pipeline, top_n: int = 10) -> pd.DataFrame:
    """Impurity-based Random Forest importance, aggregated per input feature.

    One-hot columns belonging to the same original feature are summed, so
    the chart answers "which enrolment-time inputs did the forest split on
    most?" - it is not a causal claim about any individual student.
    """
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])
    encoded = pipeline.named_steps["preprocessing"].get_feature_names_out()
    totals: dict[str, float] = {}
    for name, importance in zip(encoded, model.feature_importances_):
        # Names look like "categorical__Course_9119" / "numeric__Admission grade".
        bare = name.split("__", 1)[-1]
        original = bare
        for feature in sorted(FEATURES, key=len, reverse=True):
            if bare == feature or bare.startswith(feature + "_"):
                original = feature
                break
        totals[original] = totals.get(original, 0.0) + float(importance)
    frame = (pd.DataFrame(sorted(totals.items(), key=lambda item: -item[1]),
                          columns=["Feature", "Importance"])
             .head(top_n).reset_index(drop=True))
    return frame


def predict_new_student(student: dict, pipeline=None) -> dict:
    """Predict the outcome for one user-entered student record.

    `student` maps each of the 24 enrolment-time feature names to a value.
    Returns the predicted class, class probabilities and a plain-language
    explanation. Raises ValueError listing any missing features.
    """
    missing = [feature for feature in FEATURES if feature not in student]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    if pipeline is None:
        pipeline = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{feature: student[feature] for feature in FEATURES}])
    predicted = pipeline.predict(row)[0]
    probabilities = dict(zip(pipeline.classes_, pipeline.predict_proba(row)[0]))
    return {
        "predicted_class": predicted,
        "probabilities": probabilities,
        "explanation": EXPLANATIONS[predicted],
    }


# One example enrolment-time record, used by the demo run and the tests.
EXAMPLE_STUDENT = {
    "Marital status": 1, "Application mode": 1, "Application order": 1,
    "Course": 9119, "Daytime/evening attendance": 1,
    "Previous qualification": 1, "Previous qualification (grade)": 140.0,
    "Nacionality": 1, "Mother's qualification": 1, "Father's qualification": 1,
    "Mother's occupation": 5, "Father's occupation": 5,
    "Admission grade": 140.0, "Displaced": 1, "Educational special needs": 0,
    "Debtor": 0, "Tuition fees up to date": 1, "Gender": 0,
    "Scholarship holder": 0, "Age at enrollment": 19, "International": 0,
    "Unemployment rate": 10.8, "Inflation rate": 1.4, "GDP": 1.74,
}


if __name__ == "__main__":
    outcome = train_and_evaluate()
    print(f"Rows: {outcome['rows']}  train: {outcome['train_rows']}  "
          f"test: {outcome['test_rows']}")
    print(f"Classes: {outcome['class_counts']}")
    print(f"Features used: {len(outcome['features_used'])} enrolment-time; "
          f"excluded for leakage: {len(outcome['features_excluded_for_leakage'])}")
    for name, result in outcome["models"].items():
        metrics = result["metrics"]
        print(f"\n{name}")
        print(f"  accuracy={metrics['accuracy']:.4f}  "
              f"precision_macro={metrics['precision_macro']:.4f}  "
              f"recall_macro={metrics['recall_macro']:.4f}  "
              f"f1_macro={metrics['f1_macro']:.4f}")
        print(f"  F1 per class: "
              f"{ {k: round(v, 4) for k, v in metrics['f1_per_class'].items()} }")
        print(f"  confusion matrix (rows=actual {LABELS}):")
        print(metrics["confusion_matrix"])
    print(f"\nDeployed: {outcome['deployed_name']} "
          f"(test macro F1 {outcome['deployed']['metrics']['f1_macro']:.4f})")
    example = predict_new_student(
        EXAMPLE_STUDENT, outcome["deployed"]["pipeline"])
    print(f"\nExample new student -> {example['predicted_class']} "
          f"{ {k: round(v, 3) for k, v in example['probabilities'].items()} }")
    print(example["explanation"])
