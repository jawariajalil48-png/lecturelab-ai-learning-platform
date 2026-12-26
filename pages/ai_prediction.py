"""AI Prediction: classification + two Linear Regressions + Model Evidence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ai_models import classification, form_options, regression_exam, regression_score
from ai_models.evaluation import regression_comparison
from config import BASE_DIR
from pages.ui import NAVY, TEAL, section_header

METRICS_PATH = BASE_DIR / "metrics.json"
PLOTS_DIR = BASE_DIR / "assets" / "plots"


@st.cache_data(show_spinner=False)
def load_metrics():
    """Experiment evidence from metrics.json (None until train_all runs)."""
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# Illustrative presets (not real students) for quick viva demonstrations.
CLASSIFICATION_PRESETS = {
    "Example preset": {},
    "Needs-support preset": {
        "Previous qualification (grade)": 110.0, "Admission grade": 110.0,
        "Debtor": 1, "Tuition fees up to date": 0, "Scholarship holder": 0,
        "Age at enrollment": 22,
    },
    "Strong preset": {
        "Previous qualification (grade)": 170.0, "Admission grade": 170.0,
        "Debtor": 0, "Tuition fees up to date": 1, "Scholarship holder": 1,
        "Age at enrollment": 18,
    },
}
SCORE_PRESETS = {
    "Example preset": {},
    "Needs-support preset": {"G1": 6, "G2": 7, "studytime": 1,
                             "failures": 2, "absences": 15, "internet": "no"},
    "Strong preset": {"G1": 17, "G2": 18, "studytime": 4, "failures": 0,
                      "absences": 1, "internet": "yes"},
}
EXAM_PRESETS = {
    "Example preset": {},
    "Needs-support preset": {
        "Hours_Studied": 5, "Attendance": 65, "Previous_Scores": 55,
        "Tutoring_Sessions": 0, "Motivation_Level": "Low",
        "Access_to_Resources": "Low", "Internet_Access": "No",
    },
    "Strong preset": {
        "Hours_Studied": 35, "Attendance": 98, "Previous_Scores": 95,
        "Tutoring_Sessions": 4, "Motivation_Level": "High",
        "Access_to_Resources": "High", "Internet_Access": "Yes",
    },
}


def _load_from_evidence():
    """Fast path: deployed artifacts + metrics.json (no retraining).

    Comparison metrics come from the experiment run; deployed pipelines
    are loaded from ai_models/saved/. Returns None if evidence is absent,
    in which case the caller trains live as before.
    """
    import joblib
    from sklearn.model_selection import train_test_split

    from ai_models.evaluation import actual_vs_predicted
    from config import RANDOM_SEED, TEST_SIZE

    evidence = load_metrics()
    if not evidence:
        return None
    try:
        cls_ev = evidence["classification"]
        cls_models = {
            name: {"metrics": m["test"], "train_metrics": m["train"]}
            for name, m in cls_ev["models"].items()}
        cls_outcome = {
            "rows": cls_ev["rows"], "train_rows": cls_ev["train_rows"],
            "test_rows": cls_ev["test_rows"],
            "class_counts": cls_ev["class_counts"],
            "models": cls_models,
            "deployed_name": cls_ev["deployed"]["name"],
            "deployed": {
                "name": cls_ev["deployed"]["name"],
                "pipeline": joblib.load(classification.MODEL_PATH),
                "metrics": cls_ev["deployed"]["test"],
                "train_metrics": cls_ev["deployed"]["train"],
            },
        }
        outcomes = {"classification": cls_outcome}
        for key, module, ev_key in [
                ("score", regression_score, "regression_a"),
                ("exam", regression_exam, "regression_b")]:
            reg_ev = evidence[ev_key]
            pipeline = joblib.load(module.MODEL_PATH)
            frame = module.load_data()
            _, x_test, _, y_test = train_test_split(
                frame[module.FEATURES], frame[module.TARGET],
                test_size=TEST_SIZE, random_state=RANDOM_SEED)
            encoded = pipeline.named_steps[
                "preprocessing"].get_feature_names_out()
            coefficients = pd.Series(
                pipeline.named_steps["model"].coef_, index=encoded
            ).sort_values(key=abs, ascending=False)
            outcomes[key] = {
                "rows": reg_ev["rows"], "train_rows": reg_ev["train_rows"],
                "test_rows": reg_ev["test_rows"], "pipeline": pipeline,
                "deployed_name": "Linear Regression",
                "models": {name: {"metrics": m["test"],
                                  "train_metrics": m["train"]}
                           for name, m in reg_ev["models"].items()},
                "metrics": reg_ev["deployed"]["test"],
                "train_metrics": reg_ev["deployed"]["train"],
                "actual_vs_predicted": actual_vs_predicted(
                    y_test, pipeline.predict(x_test)),
                "coefficients": coefficients,
            }
        return outcomes
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Deployed artifacts + evidence if present; else train live once."""
    evidence_outcomes = _load_from_evidence()
    if evidence_outcomes is not None:
        return evidence_outcomes
    return {
        "classification": classification.train_and_evaluate(),
        "score": regression_score.train_and_evaluate(),
        "exam": regression_exam.train_and_evaluate(),
    }


@st.cache_data(show_spinner=False)
def _frames():
    return {
        "classification": classification.load_data(),
        "score": regression_score.load_data(),
        "exam": regression_exam.load_data(),
    }


def _apply_preset(prefix: str, example: dict, changes: dict) -> None:
    values = {**example, **changes}
    for feature, value in values.items():
        st.session_state[f"{prefix}_{feature}"] = value


def _preset_buttons(prefix: str, example: dict, presets: dict) -> None:
    st.caption("Quick presets (illustrative values, not real students):")
    columns = st.columns(len(presets))
    for column, (name, changes) in zip(columns, presets.items()):
        column.button(name, key=f"{prefix}_preset_{name}",
                      on_click=_apply_preset, args=(prefix, example, changes),
                      width="stretch")


def _feature_input(prefix, frame, feature, default, categorical):
    """One labelled widget; options/ranges come from the dataset itself."""
    key = f"{prefix}_{feature}"
    label = form_options.label_for(feature)
    if categorical or feature in form_options.ORDINAL_FEATURES:
        options = form_options.observed_options(frame, feature)
        if feature in form_options.MISSING_ALLOWED:
            options = options + [None]
        if default not in options:
            options = [default] + options
        return st.selectbox(
            label, options, index=options.index(default), key=key,
            format_func=lambda value, f=feature: form_options.value_label(f, value),
            help="Options are the values present in the dataset.")
    low, high = form_options.numeric_range(frame, feature)
    if form_options.is_integer_feature(frame, feature):
        return st.number_input(label, min_value=int(low), max_value=int(high),
                               value=int(default), step=1, key=key,
                               help=f"Dataset range: {int(low)} to {int(high)}.")
    step = 0.1 if high - low <= 30 else 1.0
    return st.number_input(label, min_value=float(low), max_value=float(high),
                           value=float(default), step=step, key=key,
                           help=f"Dataset range: {low:g} to {high:g}.")


def _student_form(prefix, frame, features, categorical, example):
    student = {}
    columns = st.columns(3)
    for index, feature in enumerate(features):
        with columns[index % 3]:
            student[feature] = _feature_input(
                prefix, frame, feature, example[feature],
                feature in categorical)
    return student


def _actual_vs_predicted_chart(frame, title):
    figure, axis = plt.subplots(figsize=(5.2, 4.1))
    axis.scatter(frame["actual"], frame["predicted"], alpha=0.55, s=20,
                 color=TEAL, edgecolors="white", linewidths=0.4)
    low = min(frame["actual"].min(), frame["predicted"].min())
    high = max(frame["actual"].max(), frame["predicted"].max())
    axis.plot([low, high], [low, high], color="#C0392B", linestyle="--",
              linewidth=1.4, label="Perfect prediction")
    axis.set_xlabel("Actual")
    axis.set_ylabel("Predicted")
    axis.set_title(title, color=NAVY, fontweight="bold")
    axis.grid(alpha=0.22)
    axis.legend(frameon=True)
    figure.tight_layout()
    return figure


def _classification_section(outcome, frame):
    st.subheader("🎯 1 · Student Academic Outcome Predictor — classification")
    st.info(
        "**Inputs:** 24 enrolment-time features (background, previous "
        "qualification, admission grade, finances, age, macro indicators). "
        "**Target:** Dropout / Enrolled / Graduate. **Test metric:** accuracy "
        "plus macro precision/recall/F1 (each class counts equally) and a "
        "confusion matrix, all on a held-out stratified test set."
    )
    deployed_name = outcome["deployed_name"]
    st.write(
        "UCI *Predict Students' Dropout and Academic Success* (697): 4,424 "
        "students. Every model uses **only enrolment-time features** — "
        "the 12 semester 1/2 performance columns are excluded to prevent "
        "data leakage, so this is an honest early-warning model. Dummy, "
        "Logistic Regression, Decision Tree, Random Forest and "
        f"HistGradientBoosting are compared; the deployed model is "
        f"**{deployed_name}**, selected by stratified cross-validation "
        "macro F1 on the training set only (see Model Evidence tab). "
        "Accuracy alone would favour the larger Graduate class, so macro "
        "F1 is the selection metric."
    )
    rows = []
    for name, result in outcome["models"].items():
        metrics = result["metrics"]
        rows.append({
            "Model": name, "Accuracy": round(metrics["accuracy"], 4),
            "Balanced acc": round(metrics["balanced_accuracy"], 4),
            "Precision (macro)": round(metrics["precision_macro"], 4),
            "Recall (macro)": round(metrics["recall_macro"], 4),
            "F1 (macro)": round(metrics["f1_macro"], 4),
            "Log loss": round(metrics.get("log_loss", float("nan")), 4),
            "Train F1 (macro)": round(result["train_metrics"]["f1_macro"], 4),
        })
    deployed_metrics = outcome["deployed"]["metrics"]
    rows.append({
        "Model": f"Deployed: {deployed_name} (tuned)",
        "Accuracy": round(deployed_metrics["accuracy"], 4),
        "Balanced acc": round(deployed_metrics["balanced_accuracy"], 4),
        "Precision (macro)": round(deployed_metrics["precision_macro"], 4),
        "Recall (macro)": round(deployed_metrics["recall_macro"], 4),
        "F1 (macro)": round(deployed_metrics["f1_macro"], 4),
        "Log loss": round(deployed_metrics.get("log_loss", float("nan")), 4),
        "Train F1 (macro)": round(
            outcome["deployed"]["train_metrics"]["f1_macro"], 4),
    })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Train {outcome['train_rows']} / test {outcome['test_rows']} "
               f"(stratified, seed 42). Classes: {outcome['class_counts']}. "
               "Tree ensembles memorise training data (train macro F1 near "
               "1.0) yet miss the minority Enrolled class; Enrolled is "
               "hardest at enrolment time. Full CV/tuning evidence is in "
               "the Model Evidence tab and ML_EXPERIMENTS.md.")
    per_class = pd.DataFrame([{
        "Class": label,
        "Support (test)": deployed_metrics["support_per_class"][label],
        "Precision": round(deployed_metrics["precision_per_class"][label], 4),
        "Recall": round(deployed_metrics["recall_per_class"][label], 4),
        "F1": round(deployed_metrics["f1_per_class"][label], 4),
    } for label in classification.LABELS])
    st.markdown(f"**Deployed {deployed_name} — per-class results (test)**")
    st.dataframe(per_class, hide_index=True, width="stretch")

    left, right = st.columns(2)
    metrics = outcome["deployed"]["metrics"]
    with left:
        st.markdown(f"**Deployed {deployed_name} confusion matrix (test set)**")
        figure, axis = plt.subplots(figsize=(4.6, 3.8))
        image = axis.imshow(metrics["confusion_matrix"], cmap="Blues")
        axis.set_xticks(range(3), metrics["labels"])
        axis.set_yticks(range(3), metrics["labels"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title("Actual vs predicted class", color=NAVY, fontweight="bold")
        threshold = max(max(row) for row in metrics["confusion_matrix"]) / 2
        for row in range(3):
            for column in range(3):
                value = metrics["confusion_matrix"][row][column]
                axis.text(column, row, value, ha="center", va="center",
                          color="white" if value > threshold else NAVY,
                          fontweight="bold")
        figure.colorbar(image, shrink=0.85)
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)
    with right:
        st.markdown("**What the deployed model relies on most**")
        evidence = load_metrics()
        if evidence:
            perm = pd.DataFrame(
                evidence["classification"]["permutation_importance_test"][:10])
            perm = perm.rename(columns={
                "feature": "Feature",
                "importance_mean": "Macro F1 drop when permuted",
                "importance_std": "Std"})
            st.bar_chart(
                perm.set_index("Feature")[["Macro F1 drop when permuted"]][::-1],
                color=TEAL, height=320)
            st.dataframe(perm.round(4), hide_index=True, width="stretch")
            st.caption("Permutation importance on the test set, grouped by "
                       "original input feature. It shows what the model "
                       "uses, not what causes a student's outcome.")
        else:
            importance = classification.feature_importance(
                outcome["models"]["Random Forest"]["pipeline"], top_n=10)
            if not importance.empty:
                st.bar_chart(importance.set_index("Feature")[::-1],
                             color=TEAL, height=320)
            st.caption("Run python -m ai_models.train_all for permutation "
                       "importance and full model evidence.")

    st.markdown("### Predict a new student (enrolment-time information)")
    _preset_buttons("cls", classification.EXAMPLE_STUDENT, CLASSIFICATION_PRESETS)
    student = _student_form("cls", frame, classification.FEATURES,
                            set(classification.CATEGORICAL_FEATURES)
                            | {"Displaced", "Educational special needs", "Debtor",
                               "Tuition fees up to date", "Gender",
                               "Scholarship holder", "International"},
                            classification.EXAMPLE_STUDENT)
    if st.button("Predict outcome", type="primary", key="cls_predict"):
        result = classification.predict_new_student(
            student, outcome["deployed"]["pipeline"])
        st.success(f"Predicted outcome: **{result['predicted_class']}**")
        probabilities = pd.DataFrame(
            [{"Class": name, "Probability": round(float(probability), 3)}
             for name, probability in result["probabilities"].items()])
        chart_col, table_col = st.columns(2)
        with chart_col:
            st.bar_chart(probabilities.set_index("Class"), color=TEAL,
                         height=240)
        with table_col:
            st.dataframe(probabilities, hide_index=True, width="stretch")
            st.write(result["explanation"])


def _regression_section(title, description, outcome, frame, example, features,
                        categorical, predict, prefix, unit, chart_title,
                        presets, inputs_text):
    st.subheader(title)
    st.info(inputs_text)
    st.write(description)
    metrics = outcome["metrics"]
    columns = st.columns(4)
    columns[0].metric("MAE", f"{metrics['mae']:.3f}", unit)
    columns[1].metric("RMSE", f"{metrics['rmse']:.3f}", unit)
    columns[2].metric("R²", f"{metrics['r2']:.3f}")
    columns[3].metric("Test rows", outcome["test_rows"],
                      f"train {outcome['train_rows']}")
    st.caption("MAE is the average absolute error in the target's own units; "
               "R² is the share of variance explained. Both are computed on "
               "the held-out test set (seed 42). The deployed model is "
               "Linear Regression explicitly; alternatives are compared "
               "below and by cross-validation in Model Evidence.")
    if "models" in outcome:
        comparison = pd.DataFrame([{
            "Model": name + (" (deployed)" if name == "Linear Regression" else ""),
            "Test MAE": round(result["metrics"]["mae"], 4),
            "Test RMSE": round(result["metrics"]["rmse"], 4),
            "Test R²": round(result["metrics"]["r2"], 4),
            "Test bias": round(result["metrics"]["bias"], 4),
            "Train MAE": round(result["train_metrics"]["mae"], 4),
            "Train R²": round(result["train_metrics"]["r2"], 4),
        } for name, result in outcome["models"].items()])
        st.dataframe(comparison, hide_index=True, width="stretch")
    chart_col, detail_col = st.columns([3, 2])
    with chart_col:
        st.pyplot(_actual_vs_predicted_chart(
            outcome["actual_vs_predicted"], chart_title), width="stretch")
        plt.close("all")
        frame_avp = outcome["actual_vs_predicted"]
        figure, axis = plt.subplots(figsize=(5.2, 3.4))
        axis.scatter(frame_avp["predicted"], frame_avp["error"], alpha=0.55,
                     s=20, color=NAVY, edgecolors="white", linewidths=0.4)
        axis.axhline(0, color="#C0392B", linestyle="--")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Residual (predicted - actual)")
        axis.set_title("Residuals vs predicted (test)", color=NAVY,
                       fontweight="bold")
        axis.grid(alpha=0.22)
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)
        st.caption("Residuals centred on zero with no strong pattern mean "
                   "the linear form is reasonable; spread at the extremes "
                   "shows where it struggles.")
    with detail_col:
        with st.expander("Actual vs predicted values (test set)"):
            st.dataframe(outcome["actual_vs_predicted"].round(2),
                         hide_index=True, width="stretch")
        with st.expander("Largest model coefficients"):
            st.dataframe(outcome["coefficients"].head(10).round(3)
                         .rename("coefficient"), width="stretch")
            st.caption("Positive = higher feature value is associated with a "
                       "higher predicted target, other features held fixed.")

    st.markdown("### Predict for a new student")
    _preset_buttons(prefix, example, presets)
    student = _student_form(prefix, frame, features, set(categorical), example)
    if st.button(f"Predict {unit}", key=f"{prefix}_predict", type="primary"):
        try:
            result = predict(student, outcome["pipeline"])
            st.success(result["explanation"])
        except ValueError as error:
            st.error(str(error))



def _evidence_table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _model_evidence_section():
    st.subheader("🔬 Model Evidence — comparison, CV, tuning, errors")
    evidence = load_metrics()
    if not evidence:
        st.warning("No metrics.json yet. Run `python -m ai_models.train_all` "
                   "from the project root to generate the full experiment "
                   "evidence (metrics.json, ML_EXPERIMENTS.md, plots).")
        return
    st.info(evidence["meta"]["cv_explanation"])
    st.write("**Selection rule:** " + evidence["meta"]["selection_rule"])
    st.caption(evidence["meta"]["xgboost"])

    cls = evidence["classification"]
    st.markdown("### Classification — UCI 697 (enrolment-time features only)")
    st.write(cls["leakage_note"])
    _evidence_table([{
        "Model": name,
        "CV accuracy": f"{m['cv']['accuracy']['mean']:.4f} ± {m['cv']['accuracy']['std']:.4f}",
        "CV macro F1": f"{m['cv']['f1_macro']['mean']:.4f} ± {m['cv']['f1_macro']['std']:.4f}",
        "Train macro F1": m["train"]["f1_macro"],
        "Test accuracy": m["test"]["accuracy"],
        "Test macro F1": m["test"]["f1_macro"],
        "Test log loss": m["test"].get("log_loss"),
        "Train-test F1 gap": m["train_test_f1_macro_gap"],
    } for name, m in cls["models"].items()])
    st.markdown("**Tuning — top 3 by CV macro F1 (training data only)**")
    _evidence_table([{
        "Model": name, "Best params": str(m["params"]),
        "Candidates": m["candidates_tried"], "CV macro F1": m["cv_f1_macro"],
        "Test accuracy": m["test"]["accuracy"],
        "Test macro F1": m["test"]["f1_macro"],
    } for name, m in cls["tuned_top3"].items()])
    st.success(f"Deployed: **{cls['deployed']['name']}** "
               f"{cls['deployed']['params']} — "
               f"{cls['deployed']['selection_basis']}")
    _evidence_table([{
        "Class": label,
        "Support": cls["deployed"]["test"]["support_per_class"][label],
        "Precision": cls["deployed"]["test"]["precision_per_class"][label],
        "Recall": cls["deployed"]["test"]["recall_per_class"][label],
        "F1": cls["deployed"]["test"]["f1_per_class"][label],
    } for label in classification.LABELS])
    st.markdown("**Top confusion pairs (deployed, test):** " + "; ".join(
        f"{p['actual']}→{p['predicted']} {p['count']}"
        for p in cls["error_analysis"]["top_confusion_pairs"][:4]))
    st.write(cls["error_analysis"]["reading"])
    for plot in ["classification_model_comparison.png",
                 "classification_confusion_matrix.png",
                 "classification_per_class_and_importance.png"]:
        path = PLOTS_DIR / plot
        if path.exists():
            st.image(str(path), width="stretch")

    for key, title in [("regression_a", "Regression A — G3 (UCI 320 Portuguese)"),
                       ("regression_b", "Regression B — Exam_Score (Zenodo)")]:
        reg = evidence[key]
        st.markdown(f"### {title}")
        st.write(reg["leakage_note"])
        _evidence_table([{
            "Model": name,
            "CV MAE": f"{m['cv']['mae']['mean']:.4f} ± {m['cv']['mae']['std']:.4f}",
            "CV R²": m["cv"]["r2"]["mean"],
            "Train MAE": m["train"]["mae"], "Train R²": m["train"]["r2"],
            "Test MAE": m["test"]["mae"], "Test RMSE": m["test"]["rmse"],
            "Test R²": m["test"]["r2"], "Test bias": m["test"]["bias"],
        } for name, m in reg["models"].items()])
        st.markdown("**Tuning (training data only)**")
        _evidence_table([{
            "Model": name, "Best params": str(m["params"]),
            "Candidates": m["candidates_tried"], "CV MAE": m["cv_mae"],
            "Test MAE": m["test"]["mae"], "Test R²": m["test"]["r2"],
        } for name, m in reg["tuned"].items()])
        st.success("Deployed: **Linear Regression** (explicit). "
                   + reg["deployed"]["selection_basis"])
        sens = reg["sensitivity_without_prior_grades"]
        st.write(f"Sensitivity without {sens['dropped_features']}: "
                 f"CV MAE {sens['cv_mae_mean']:.4f}, test MAE "
                 f"{sens['test']['mae']:.4f}, test R² {sens['test']['r2']:.4f} "
                 "— the honest cost of predicting earlier.")
        st.markdown("**Largest coefficients:** " + ", ".join(
            f"`{r['feature']}` {r['coefficient']:.3f}"
            for r in reg["coefficients_by_abs_value"][:6]))
        st.markdown("**Permutation importance (test MAE increase):** "
                    + ", ".join(f"{r['feature']} {r['mae_increase_mean']:.3f}"
                                for r in reg["permutation_importance_test"][:6]))
        err = reg["error_analysis"]
        st.write(f"Residual bias {err['residual_mean_bias']:.4f} {reg['unit']}, "
                 f"SD {err['residual_std']:.4f}, max absolute error "
                 f"{err['max_absolute_error']:.4f}. {err['reading']}")
        prefix = "regression_a" if key == "regression_a" else "regression_b"
        for plot in [f"{prefix}_model_comparison.png",
                     f"{prefix}_actual_vs_predicted.png",
                     f"{prefix}_residuals.png",
                     f"{prefix}_permutation_importance.png"]:
            path = PLOTS_DIR / plot
            if path.exists():
                st.image(str(path), width="stretch")
    st.caption("Full tables, subgroup errors and new-input demos: "
               "ML_EXPERIMENTS.md and metrics.json in the project root.")


def render(mode: str) -> None:
    section_header(
        "🎯", "AI Prediction",
        "One classification model and two Linear Regression models, trained "
        "live on cited real datasets and evaluated on held-out test data.",
        "Classification + two Linear Regressions")
    models = load_models()
    frames = _frames()

    tab_cls, tab_a, tab_b, tab_compare, tab_evidence = st.tabs([
        "🎯 Classification", "📈 Regression A (G3)",
        "📊 Regression B (Exam Score)", "⚖️ Regression comparison",
        "🔬 Model Evidence"])
    with tab_cls:
        _classification_section(models["classification"], frames["classification"])
    with tab_a:
        _regression_section(
            "📈 2 · Student Academic Score Predictor — Regression A",
            "UCI *Student Performance* (320), **Portuguese course only** "
            "(649 students; Mathematics is not combined because 382 students "
            "appear in both files). Multiple Linear Regression predicts final "
            "grade G3 (0-20) from earlier grades G1/G2, study time, failures, "
            "absences and background factors. Prediction point: after G2 exists.",
            models["score"], frames["score"], regression_score.EXAMPLE_STUDENT,
            regression_score.FEATURES, regression_score.CATEGORICAL_FEATURES,
            regression_score.predict_new_student, "rega", "grade points",
            "G3 actual vs predicted", SCORE_PRESETS,
            "**Inputs:** G1/G2 grades, study time, failures, absences, age, "
            "parental education, travel/free time, health and support flags. "
            "**Target:** G3 final grade (0-20). **Metrics:** MAE + R².")
    with tab_b:
        _regression_section(
            "📊 3 · Student Exam Score Predictor — Regression B",
            "Zenodo *Student Performance Factors* (6,607 students). Multiple "
            "Linear Regression predicts Exam_Score. Missing categorical values "
            "use an explicit Missing category (real counts 78/90/67). One "
            "record has Exam_Score 101 and is kept unchanged and documented; "
            "the dataset's provenance is limited, so results are a modelling "
            "exercise on this file, cited to the Zenodo DOI.",
            models["exam"], frames["exam"], regression_exam.EXAMPLE_STUDENT,
            regression_exam.FEATURES, regression_exam.CATEGORICAL_FEATURES,
            regression_exam.predict_new_student, "regb", "exam marks",
            "Exam_Score actual vs predicted", EXAM_PRESETS,
            "**Inputs:** study hours, attendance, sleep, previous scores, "
            "tutoring, activity and background categories. **Target:** "
            "Exam_Score. **Metrics:** MAE + R².")
    with tab_compare:
        st.subheader("⚖️ Regression comparison")
        comparison = regression_comparison([
            {"model": "Regression A", "dataset": "UCI 320 Portuguese",
             "target": "G3 (0-20)", "train_rows": models["score"]["train_rows"],
             "test_rows": models["score"]["test_rows"],
             "mae": models["score"]["metrics"]["mae"],
             "r2": models["score"]["metrics"]["r2"]},
            {"model": "Regression B", "dataset": "Zenodo Factors",
             "target": "Exam_Score (~55-101)",
             "train_rows": models["exam"]["train_rows"],
             "test_rows": models["exam"]["test_rows"],
             "mae": models["exam"]["metrics"]["mae"],
             "r2": models["exam"]["metrics"]["r2"]},
        ])
        st.dataframe(comparison.round(4), hide_index=True, width="stretch")
        st.warning("MAE units differ (grade points vs exam marks) because the "
                   "target scales differ — compare **R²** across models, and "
                   "MAE only within a model. Regression A explains more "
                   "variance, largely because G1/G2 are earlier grades in "
                   "the same course; Regression B predicts from habits and "
                   "background, a harder and earlier prediction point.")
    with tab_evidence:
        _model_evidence_section()
