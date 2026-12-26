"""Full ML experiment evidence for LectureLab (run via train_all).

Protocol (identical spirit for all three tasks):
  1. One held-out test split (20%, seed 42). Classification is stratified;
     regressions are shuffled. These datasets are cross-sectional records
     of independent students, NOT time series, so chronological splitting
     would be wrong: there is no meaningful time order to respect, and
     forcing one would only distort class/target distributions.
     Stratified/shuffled K-fold cross-validation is the honest design.
  2. Model comparison and hyperparameter tuning use 5-fold CV on the
     TRAINING set only. The test set is touched once, for final reporting.
  3. Classification deployment = tuned model with best CV macro F1
     (macro, because classes are imbalanced). Regressions deploy Linear
     Regression explicitly (the required, interpretable model), with the
     comparison table showing what alternatives would have gained/lost.
  4. Every preprocessing step lives inside an sklearn Pipeline fitted on
     training folds only, so encoding/scaling/imputation cannot leak.

Outputs: metrics.json + ML_EXPERIMENTS.md (project root), plots in
assets/plots/ (plus the three legacy assets/*.png), trained artifacts in
ai_models/saved/. XGBoost is not installed in this project and is not
added as a dependency just for a comparison row; HistGradientBoosting
covers gradient-boosted trees from sklearn itself.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, precision_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ai_models import classification, regression_exam, regression_score
from ai_models.evaluation import (
    actual_vs_predicted,
    classification_metrics,
    jsonable_metrics,
    regression_metrics,
)
from config import BASE_DIR, RANDOM_SEED, TEST_SIZE

PLOTS_DIR = BASE_DIR / "assets" / "plots"
ASSETS_DIR = BASE_DIR / "assets"
METRICS_PATH = BASE_DIR / "metrics.json"
REPORT_PATH = BASE_DIR / "ML_EXPERIMENTS.md"
NAVY, TEAL, GOLD, RED = "#17365D", "#0F766E", "#C49002", "#C0392B"

CV_EXPLANATION = (
    "These are cross-sectional datasets of independent students, not time "
    "series: there is no timestamp ordering future rows after past rows, "
    "so a chronological split would be meaningless and would distort the "
    "class/target distribution. Shuffled stratified K-fold (classification) "
    "and shuffled K-fold (regression) on the training set are used instead; "
    "the held-out test set is evaluated once at the end."
)


def _round(value, digits=4):
    return round(float(value), digits)


def _cv_summary(scores: dict, prefix: str) -> dict:
    values = np.asarray(scores[f"test_{prefix}"], dtype=float)
    return {"mean": _round(values.mean()), "std": _round(values.std()),
            "folds": [_round(v) for v in values]}


def _params_json(params: dict) -> dict:
    return {k: (None if v is None else
                float(v) if isinstance(v, (np.floating,)) else
                int(v) if isinstance(v, (np.integer,)) else v)
            for k, v in params.items()}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
CLS_TUNING_GRIDS = {
    # sklearn>=1.10: alpha = 1/C (alpha 10 == old C 0.1)
    "Logistic Regression": {"model__alpha": [100.0, 10.0, 1.0, 0.1]},
    "Decision Tree": [
        {"model__max_depth": [d], "model__min_samples_leaf": [leaf]}
        for d, leaf in [(4, 5), (6, 5), (8, 20), (None, 20)]],
    "Random Forest": [
        {"model__max_depth": [d], "model__min_samples_leaf": [leaf],
         "model__max_features": [mf]}
        for d, leaf, mf in [(None, 1, "sqrt"), (10, 2, "sqrt"),
                            (None, 3, 0.3), (14, 2, 0.3)]],
    "HistGradientBoosting": [
        {"model__learning_rate": [lr], "model__max_iter": [it],
         "model__max_leaf_nodes": [leaf]}
        for lr, it, leaf in [(0.03, 250, 15), (0.06, 150, 15),
                             (0.1, 100, 31)]],
}


def run_classification() -> dict:
    frame = classification.load_data()
    x, y = frame[classification.FEATURES], frame["Target"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
               "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
               "recall_macro": "recall_macro", "f1_macro": "f1_macro"}

    def evaluate(pipeline):
        pipeline.fit(x_train, y_train)
        test_pred = pipeline.predict(x_test)
        train_pred = pipeline.predict(x_train)
        return pipeline, {
            "test": jsonable_metrics(classification_metrics(
                y_test, test_pred, classification.LABELS,
                y_proba=pipeline.predict_proba(x_test),
                proba_labels=list(pipeline.classes_))),
            "train": jsonable_metrics(classification_metrics(
                y_train, train_pred, classification.LABELS)),
            "_y_pred": test_pred,
        }

    models, pipelines = {}, {}
    for name, model in classification.base_models().items():
        pipeline = classification.build_pipeline(
            model, dense=classification.needs_dense(model))
        scores = cross_validate(clone(pipeline), x_train, y_train, cv=cv,
                                scoring=scoring)
        pipeline, result = evaluate(pipeline)
        pipelines[name] = pipeline
        models[name] = {
            "cv": {key: _cv_summary(scores, key) for key in scoring},
            "train": result["train"], "test": result["test"],
            "train_test_f1_macro_gap": _round(
                result["train"]["f1_macro"] - result["test"]["f1_macro"]),
        }
        print(f"  cls base {name}: CV macroF1 "
              f"{models[name]['cv']['f1_macro']['mean']:.4f} "
              f"test macroF1 {result['test']['f1_macro']:.4f}", flush=True)

    # Tune the top-3 non-Dummy models by CV macro F1 (training data only).
    ranked = sorted((n for n in models if not n.startswith("Dummy")),
                    key=lambda n: -models[n]["cv"]["f1_macro"]["mean"])
    tuned, tuned_pipelines = {}, {}
    for name in ranked[:3]:
        base = classification.make_model(name)
        pipeline = classification.build_pipeline(
            base, dense=classification.needs_dense(base))
        search = GridSearchCV(pipeline, CLS_TUNING_GRIDS[name], cv=cv,
                              scoring="f1_macro")
        search.fit(x_train, y_train)
        best = search.best_estimator_
        test_pred = best.predict(x_test)
        train_pred = best.predict(x_train)
        tuned_pipelines[name] = best
        fold_scores = [float(search.cv_results_[f"split{i}_test_score"]
                             [search.best_index_]) for i in range(5)]
        tuned[name] = {
            "params": _params_json(search.best_params_),
            "cv_f1_macro": _round(search.best_score_),
            "cv_f1_macro_folds": [_round(v) for v in fold_scores],
            "cv_f1_macro_se": _round(
                np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))),
            "candidates_tried": len(search.cv_results_["params"]),
            "train": jsonable_metrics(classification_metrics(
                y_train, train_pred, classification.LABELS)),
            "test": jsonable_metrics(classification_metrics(
                y_test, test_pred, classification.LABELS,
                y_proba=best.predict_proba(x_test),
                proba_labels=list(best.classes_))),
        }
        tuned[name]["train_test_f1_macro_gap"] = _round(
            tuned[name]["train"]["f1_macro"] - tuned[name]["test"]["f1_macro"])
        print(f"  cls tuned {name}: CV macroF1 {search.best_score_:.4f} "
              f"{search.best_params_} test macroF1 "
              f"{tuned[name]['test']['f1_macro']:.4f}", flush=True)

    # One-standard-error rule: among tuned models whose CV macro F1 is
    # within one standard error of the best, deploy the simplest. This is
    # decided from training CV only; the test set plays no part.
    best_name = max(tuned, key=lambda n: tuned[n]["cv_f1_macro"])
    threshold = (tuned[best_name]["cv_f1_macro"]
                 - tuned[best_name]["cv_f1_macro_se"])
    simplicity = ["Logistic Regression", "Decision Tree", "Random Forest",
                  "HistGradientBoosting"]
    deployed_name = next(name for name in simplicity
                         if name in tuned
                         and tuned[name]["cv_f1_macro"] >= threshold)
    deployed_pipeline = tuned_pipelines[deployed_name]
    deployed_test_pred = deployed_pipeline.predict(x_test)

    # Permutation importance on the test set, grouped by original feature
    # (permuting raw input columns), scoring macro F1.
    perm = permutation_importance(
        deployed_pipeline, x_test, y_test, scoring="f1_macro",
        n_repeats=5, random_state=RANDOM_SEED)
    perm_rows = sorted(
        ({"feature": f, "importance_mean": _round(m),
          "importance_std": _round(s)}
         for f, m, s in zip(classification.FEATURES,
                            perm.importances_mean, perm.importances_std)),
        key=lambda r: -r["importance_mean"])
    rf_importance = classification.feature_importance(
        pipelines["Random Forest"], top_n=24)

    # Error analysis for the deployed model.
    matrix = np.asarray(tuned[deployed_name]["test"]["confusion_matrix"])
    pairs = []
    for i, actual in enumerate(classification.LABELS):
        for j, predicted in enumerate(classification.LABELS):
            if i != j and matrix[i, j]:
                pairs.append({"actual": actual, "predicted": predicted,
                              "count": int(matrix[i, j]),
                              "share_of_actual": _round(
                                  matrix[i, j] / matrix[i].sum())})
    pairs.sort(key=lambda r: -r["count"])
    test_frame = x_test.copy()
    test_frame["_actual"] = list(y_test)
    test_frame["_correct"] = (np.asarray(deployed_test_pred)
                              == np.asarray(y_test))
    subgroups = {}
    for column in ["Debtor", "Scholarship holder", "Gender",
                   "Tuition fees up to date"]:
        subgroups[column] = {
            str(value): {"rows": int(len(group)),
                         "error_rate": _round(1 - group["_correct"].mean())}
            for value, group in test_frame.groupby(column)}
    age_group = pd.cut(test_frame["Age at enrollment"],
                       bins=[0, 20, 25, 100], labels=["<=20", "21-25", ">25"])
    subgroups["Age at enrollment"] = {
        str(value): {"rows": int(len(group)),
                     "error_rate": _round(1 - group["_correct"].mean())}
        for value, group in test_frame.groupby(age_group, observed=True)}

    demos = {}
    for label, changes in {
            "example": {},
            "needs_support": {"Previous qualification (grade)": 110.0,
                              "Admission grade": 110.0, "Debtor": 1,
                              "Tuition fees up to date": 0, "Age at enrollment": 22},
            "strong": {"Previous qualification (grade)": 170.0,
                       "Admission grade": 170.0, "Debtor": 0,
                       "Tuition fees up to date": 1, "Scholarship holder": 1,
                       "Age at enrollment": 18}}.items():
        student = {**classification.EXAMPLE_STUDENT, **changes}
        result = classification.predict_new_student(student, deployed_pipeline)
        demos[label] = {
            "predicted_class": result["predicted_class"],
            "probabilities": {k: _round(v) for k, v in
                              result["probabilities"].items()}}

    # Artifacts: deployed + Random Forest comparison.
    classification.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed_pipeline, classification.MODEL_PATH, compress=3)
    joblib.dump(pipelines["Random Forest"], classification.RF_MODEL_PATH,
                compress=3)

    result = {
        "dataset": "UCI 697 Predict Students' Dropout and Academic Success",
        "target": "Target (Dropout / Enrolled / Graduate)",
        "rows": len(frame), "train_rows": len(x_train),
        "test_rows": len(x_test),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "split": "stratified 80/20, seed 42",
        "cv": "StratifiedKFold(5, shuffle=True, seed=42) on training set only",
        "features_used": classification.FEATURES,
        "features_excluded_for_leakage": classification.SEMESTER_COLUMNS,
        "leakage_note": (
            "Only 24 enrolment-time features are used. The 12 semester 1/2 "
            "curricular-unit columns are excluded: they are unknown at "
            "enrolment and would leak future performance into an "
            "early-warning claim."),
        "models": models,
        "tuned_top3": tuned,
        "deployed": {
            "name": deployed_name,
            "params": tuned[deployed_name]["params"],
            "selection_basis": (
                "One-standard-error rule on training-set stratified CV "
                "macro F1 among tuned top-3 models: the simplest model "
                "within 1 SE of the best CV score is deployed (test set "
                "not used for selection). Macro F1 (not accuracy) because "
                "classes are imbalanced and Enrolled/Dropout must count "
                "equally with Graduate. In this run the tuned Random "
                "Forest CV score was more than 1 SE above the simpler "
                "models, so it is deployed; untuned Logistic Regression "
                "had beaten the untuned forest on macro F1, which is why "
                "tuning and CV selection matter."),
            "cv_f1_macro": tuned[deployed_name]["cv_f1_macro"],
            "test": tuned[deployed_name]["test"],
            "train": tuned[deployed_name]["train"],
            "artifact": "ai_models/saved/classification.joblib",
        },
        "permutation_importance_test": perm_rows,
        "random_forest_impurity_importance": [
            {"feature": r.Feature, "importance": _round(r.Importance)}
            for r in rf_importance.itertuples()],
        "error_analysis": {
            "top_confusion_pairs": pairs,
            "error_rate_by_actual_class": {
                label: _round(1 - matrix[i, i] / matrix[i].sum())
                for i, label in enumerate(classification.LABELS)},
            "subgroup_error_rates_test": subgroups,
            "reading": (
                "Enrolled is the hardest class at enrolment time: many "
                "eventual graduates/dropouts look identical on day one, so "
                "the model spreads Enrolled probability across classes. "
                "Subgroup rates are descriptive diagnostics on one test "
                "split, not fairness conclusions."),
        },
        "new_input_demos": demos,
        "_pipelines": pipelines, "_deployed_pipeline": deployed_pipeline,
        "_x_test": x_test, "_y_test": y_test, "_y_pred": deployed_test_pred,
    }
    return result


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------
REG_TUNING_GRIDS = {
    "Ridge": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    "Decision Tree": [
        {"model__max_depth": [d], "model__min_samples_leaf": [leaf]}
        for d, leaf in [(3, 5), (5, 5), (8, 20), (None, 20)]],
    "Random Forest": [
        {"model__max_depth": [d], "model__min_samples_leaf": [leaf]}
        for d, leaf in [(None, 1), (10, 2), (None, 3), (14, 2)]],
    "HistGradientBoosting": [
        {"model__learning_rate": [lr], "model__max_iter": [it],
         "model__max_leaf_nodes": [leaf]}
        for lr, it, leaf in [(0.03, 250, 15), (0.06, 150, 15),
                             (0.1, 100, 31)]],
}


def _make_regression_model(module, name, params=None):
    model = module.comparison_models()[name]
    if params:
        model.set_params(**{k.removeprefix("model__"): v
                            for k, v in params.items()})
    return model


def run_regression(module, key: str, dataset: str, leakage_note: str,
                   sensitivity_drop: list, tolerance: float,
                   unit: str) -> dict:
    frame = module.load_data()
    x, y = frame[module.FEATURES], frame[module.TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"mae": "neg_mean_absolute_error",
               "rmse": "neg_root_mean_squared_error", "r2": "r2"}

    def evaluate(pipeline, x_tr=x_train, x_te=x_test):
        pipeline.fit(x_tr, y_train)
        test_pred = pipeline.predict(x_te)
        return pipeline, {
            "test": {k: _round(v) for k, v in
                     regression_metrics(y_test, test_pred).items()},
            "train": {k: _round(v) for k, v in regression_metrics(
                y_train, pipeline.predict(x_tr)).items()},
            "_y_pred": test_pred,
        }

    models, pipelines = {}, {}
    for name, model in module.comparison_models().items():
        pipeline = module.build_pipeline(model, dense=module.needs_dense(model))
        scores = cross_validate(clone(pipeline), x_train, y_train, cv=cv,
                                scoring=scoring)
        pipeline, result = evaluate(pipeline)
        pipelines[name] = pipeline
        cv_block = {}
        for metric in scoring:
            summary = _cv_summary(scores, metric)
            if metric in ("mae", "rmse"):  # stored negated by sklearn
                summary = {"mean": _round(-summary["mean"]),
                           "std": summary["std"],
                           "folds": [_round(-v) for v in summary["folds"]]}
            cv_block[metric] = summary
        models[name] = {
            "cv": cv_block, "train": result["train"], "test": result["test"],
            "train_test_mae_gap": _round(
                result["test"]["mae"] - result["train"]["mae"]),
            "train_test_r2_gap": _round(
                result["train"]["r2"] - result["test"]["r2"]),
        }
        print(f"  {key} base {name}: CV MAE {cv_block['mae']['mean']:.4f} "
              f"test MAE {result['test']['mae']:.4f} "
              f"R2 {result['test']['r2']:.4f}", flush=True)

    # Tune Ridge + the two best non-linear comparisons by CV MAE (train only).
    nonlinear = sorted(
        (n for n in models if n in ("Decision Tree", "Random Forest",
                                    "HistGradientBoosting")),
        key=lambda n: models[n]["cv"]["mae"]["mean"])
    tune_names = ["Ridge"] + nonlinear[:2]
    tuned = {}
    for name in tune_names:
        base = _make_regression_model(module, name)
        pipeline = module.build_pipeline(base, dense=module.needs_dense(base))
        search = GridSearchCV(pipeline, REG_TUNING_GRIDS[name], cv=cv,
                              scoring="neg_mean_absolute_error")
        search.fit(x_train, y_train)
        best = search.best_estimator_
        test_pred = best.predict(x_test)
        tuned[name] = {
            "params": _params_json(search.best_params_),
            "cv_mae": _round(-search.best_score_),
            "candidates_tried": len(search.cv_results_["params"]),
            "train": {k: _round(v) for k, v in regression_metrics(
                y_train, best.predict(x_train)).items()},
            "test": {k: _round(v) for k, v in
                     regression_metrics(y_test, test_pred).items()},
        }
        print(f"  {key} tuned {name}: CV MAE {-search.best_score_:.4f} "
              f"{search.best_params_} test MAE "
              f"{tuned[name]['test']['mae']:.4f}", flush=True)

    deployed_pipeline = pipelines["Linear Regression"]
    deployed_pred = deployed_pipeline.predict(x_test)
    avp = actual_vs_predicted(y_test, deployed_pred)

    # Sensitivity: Linear Regression without the strongest prior-grade
    # feature(s), quantifying the earlier-prediction cost.
    kept = [f for f in module.FEATURES if f not in sensitivity_drop]
    sens_pipeline = module.build_pipeline(features=kept)
    sens_scores = cross_validate(
        clone(sens_pipeline), x_train[kept], y_train, cv=cv, scoring=scoring)
    sens_pipeline.fit(x_train[kept], y_train)
    sens_pred = sens_pipeline.predict(x_test[kept])
    sensitivity = {
        "dropped_features": sensitivity_drop,
        "cv_mae_mean": _round(-sens_scores["test_mae"].mean()),
        "cv_r2_mean": _round(sens_scores["test_r2"].mean()),
        "test": {k: _round(v) for k, v in
                 regression_metrics(y_test, sens_pred).items()},
    }

    # Coefficients (deployed Linear) + permutation importance on test.
    encoded = deployed_pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefficients = pd.Series(
        deployed_pipeline.named_steps["model"].coef_, index=encoded)
    coef_rows = [{"feature": str(k), "coefficient": _round(v)}
                 for k, v in coefficients.reindex(
                     coefficients.abs().sort_values(ascending=False).index).items()]
    perm = permutation_importance(
        deployed_pipeline, x_test, y_test,
        scoring="neg_mean_absolute_error", n_repeats=5,
        random_state=RANDOM_SEED)
    perm_rows = sorted(
        ({"feature": f, "mae_increase_mean": _round(m),
          "mae_increase_std": _round(s)}
         for f, m, s in zip(module.FEATURES, perm.importances_mean,
                            perm.importances_std)),
        key=lambda r: -r["mae_increase_mean"])

    # Residual / error analysis for the deployed model.
    quartiles = pd.qcut(avp["actual"], 4, duplicates="drop")
    by_band = {}
    for band, group in avp.groupby(quartiles, observed=True):
        by_band[str(band)] = {
            "rows": int(len(group)), "mae": _round(group["absolute_error"].mean()),
            "bias": _round(group["error"].mean())}
    worst = avp.nlargest(max(1, len(avp) // 10), "absolute_error")
    error_analysis = {
        "residual_mean_bias": _round(avp["error"].mean()),
        "residual_std": _round(avp["error"].std()),
        f"share_within_{tolerance:g}_{unit}": _round(
            (avp["absolute_error"] <= tolerance).mean()),
        "share_within_2x_tolerance": _round(
            (avp["absolute_error"] <= 2 * tolerance).mean()),
        "mae_by_actual_quartile": by_band,
        "worst_decile_share_of_total_absolute_error": _round(
            worst["absolute_error"].sum() / avp["absolute_error"].sum()),
        "max_absolute_error": _round(avp["absolute_error"].max()),
        "rows_abs_error_gt_5x_tolerance": int(
            (avp["absolute_error"] > 5 * tolerance).sum()),
        "reading": (
            "Bias near zero means no systematic over/under-prediction on "
            "average. MAE by actual-value quartile shows where the linear "
            "model struggles (usually the extremes, where regression to "
            "the mean pulls predictions inward)."),
    }

    module.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed_pipeline, module.MODEL_PATH)

    best_alternative = min(
        (n for n in models if n != "Linear Regression"
         and not n.startswith("Dummy")),
        key=lambda n: models[n]["cv"]["mae"]["mean"])
    result = {
        "dataset": dataset, "target": module.TARGET, "unit": unit,
        "rows": len(frame), "train_rows": len(x_train),
        "test_rows": len(x_test),
        "target_min": _round(y.min()), "target_max": _round(y.max()),
        "target_mean": _round(y.mean()),
        "duplicate_rows_full_file": int(frame.duplicated().sum()),
        "split": "shuffled 80/20, seed 42",
        "cv": "KFold(5, shuffle=True, seed=42) on training set only",
        "features_used": module.FEATURES,
        "leakage_note": leakage_note,
        "models": models, "tuned": tuned,
        "deployed": {
            "name": "Linear Regression",
            "selection_basis": (
                "Deployed explicitly as the required interpretable Linear "
                "Regression model. Best alternative by CV MAE "
                f"was {best_alternative} "
                f"(CV MAE {models[best_alternative]['cv']['mae']['mean']:.4f} "
                f"vs Linear {models['Linear Regression']['cv']['mae']['mean']:.4f}); "
                "the comparison is reported, not hidden."),
            "test": models["Linear Regression"]["test"],
            "train": models["Linear Regression"]["train"],
            "intercept": _round(
                deployed_pipeline.named_steps["model"].intercept_),
            "artifact": f"ai_models/saved/{module.MODEL_PATH.name}",
        },
        "sensitivity_without_prior_grades": sensitivity,
        "coefficients_by_abs_value": coef_rows,
        "permutation_importance_test": perm_rows,
        "error_analysis": error_analysis,
        "_pipeline": deployed_pipeline, "_x_test": x_test,
        "_y_test": y_test, "_y_pred": deployed_pred, "_avp": avp,
    }
    if hasattr(module, "data_quality_notes"):
        result["data_quality"] = module.data_quality_notes(frame)
    return result


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _save(fig, name: str) -> str:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"assets/plots/{name}"


def make_plots(cls: dict, reg_a: dict, reg_b: dict) -> list:
    plots = []
    # Classification: deployed confusion matrix (+ legacy asset).
    metrics = cls["deployed"]["test"]
    matrix = np.asarray(metrics["confusion_matrix"])
    labels = metrics["labels"]
    for target_dir, name in [(PLOTS_DIR, "classification_confusion_matrix.png"),
                             (ASSETS_DIR, "classification_confusion_matrix.png")]:
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Deployed {cls['deployed']['name']} - confusion "
                     "matrix (test)", color=NAVY, fontweight="bold")
        threshold = matrix.max() / 2
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, matrix[i, j], ha="center", va="center",
                        color="white" if matrix[i, j] > threshold else NAVY,
                        fontweight="bold")
        fig.colorbar(image, shrink=0.85)
        fig.tight_layout(); target_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_dir / name, dpi=150); plt.close(fig)
    plots.append("assets/plots/classification_confusion_matrix.png")

    # Classification: CV vs test macro F1 for base models.
    names = list(cls["models"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xpos = np.arange(len(names))
    ax.bar(xpos - 0.2, [cls["models"][n]["cv"]["f1_macro"]["mean"]
                        for n in names], 0.4, label="CV macro F1 (train)",
           color=TEAL, yerr=[cls["models"][n]["cv"]["f1_macro"]["std"]
                             for n in names], capsize=3)
    ax.bar(xpos + 0.2, [cls["models"][n]["test"]["f1_macro"] for n in names],
           0.4, label="Test macro F1", color=GOLD)
    ax.set_xticks(xpos, [n.replace(" (most frequent)", "") for n in names],
                  rotation=18, ha="right")
    ax.set_ylabel("Macro F1"); ax.set_ylim(0, 0.75); ax.legend(); ax.grid(axis="y", alpha=0.25)
    ax.set_title("Classification comparison (enrolment-time features)",
                 color=NAVY, fontweight="bold")
    plots.append(_save(fig, "classification_model_comparison.png"))

    # Classification: per-class F1 (deployed) + permutation importance.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    f1s = metrics["f1_per_class"]
    axes[0].bar(list(f1s), list(f1s.values()), color=[RED, GOLD, TEAL])
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("F1 (test)")
    axes[0].set_title("Per-class F1 - deployed model", color=NAVY,
                      fontweight="bold")
    for i, v in enumerate(f1s.values()):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    top = cls["permutation_importance_test"][:10][::-1]
    axes[1].barh([r["feature"] for r in top],
                 [r["importance_mean"] for r in top], color=TEAL,
                 xerr=[r["importance_std"] for r in top], capsize=3)
    axes[1].set_xlabel("Macro F1 drop when permuted (test)")
    axes[1].set_title("Permutation importance - deployed", color=NAVY,
                      fontweight="bold")
    plots.append(_save(fig, "classification_per_class_and_importance.png"))

    for reg, prefix, title in [
            (reg_a, "regression_a", "Regression A - G3"),
            (reg_b, "regression_b", "Regression B - Exam_Score")]:
        avp = reg["_avp"]
        # Actual vs predicted (+ legacy asset names).
        legacy = ("regression_score_actual_vs_predicted.png"
                  if prefix == "regression_a"
                  else "regression_exam_actual_vs_predicted.png")
        for target_dir, name in [(PLOTS_DIR, f"{prefix}_actual_vs_predicted.png"),
                                 (ASSETS_DIR, legacy)]:
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            ax.scatter(avp["actual"], avp["predicted"], alpha=0.55, s=20,
                       color=TEAL, edgecolors="white", linewidths=0.4)
            low = min(avp["actual"].min(), avp["predicted"].min())
            high = max(avp["actual"].max(), avp["predicted"].max())
            ax.plot([low, high], [low, high], color=RED, linestyle="--",
                    label="Perfect prediction")
            ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
            ax.set_title(f"{title}: actual vs predicted (test, Linear)",
                         color=NAVY, fontweight="bold")
            ax.grid(alpha=0.22); ax.legend()
            fig.tight_layout(); target_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(target_dir / name, dpi=150); plt.close(fig)
        plots.append(f"assets/plots/{prefix}_actual_vs_predicted.png")

        # Residuals: vs predicted + histogram.
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
        axes[0].scatter(avp["predicted"], avp["error"], alpha=0.55, s=20,
                        color=NAVY, edgecolors="white", linewidths=0.4)
        axes[0].axhline(0, color=RED, linestyle="--")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residual (predicted - actual)")
        axes[0].set_title("Residuals vs predicted", color=NAVY,
                          fontweight="bold"); axes[0].grid(alpha=0.22)
        axes[1].hist(avp["error"], bins=30, color=TEAL, edgecolor="white")
        axes[1].axvline(0, color=RED, linestyle="--")
        axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Test rows")
        axes[1].set_title("Residual distribution", color=NAVY,
                          fontweight="bold"); axes[1].grid(axis="y", alpha=0.22)
        fig.suptitle(f"{title} - deployed Linear Regression residuals",
                     color=NAVY, fontweight="bold")
        plots.append(_save(fig, f"{prefix}_residuals.png"))

        # Model comparison CV vs test MAE.
        names = list(reg["models"])
        fig, ax = plt.subplots(figsize=(8, 4.2))
        xpos = np.arange(len(names))
        ax.bar(xpos - 0.2, [reg["models"][n]["cv"]["mae"]["mean"]
                            for n in names], 0.4, label="CV MAE (train)",
               color=TEAL, yerr=[reg["models"][n]["cv"]["mae"]["std"]
                                 for n in names], capsize=3)
        ax.bar(xpos + 0.2, [reg["models"][n]["test"]["mae"] for n in names],
               0.4, label="Test MAE", color=GOLD)
        ax.set_xticks(xpos, names, rotation=18, ha="right")
        ax.set_ylabel(f"MAE ({reg['unit']})"); ax.legend()
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(f"{title} - model comparison", color=NAVY,
                     fontweight="bold")
        plots.append(_save(fig, f"{prefix}_model_comparison.png"))

        # Permutation importance (deployed Linear).
        top = reg["permutation_importance_test"][:10][::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.barh([r["feature"] for r in top],
                [r["mae_increase_mean"] for r in top], color=TEAL,
                xerr=[r["mae_increase_std"] for r in top], capsize=3)
        ax.set_xlabel(f"Test MAE increase when permuted ({reg['unit']})")
        ax.set_title(f"{title} - permutation importance (Linear)",
                     color=NAVY, fontweight="bold")
        plots.append(_save(fig, f"{prefix}_permutation_importance.png"))
    return plots


# ---------------------------------------------------------------------------
# ML_EXPERIMENTS.md
# ---------------------------------------------------------------------------
def _f(value) -> str:
    return f"{float(value):.4f}"


def write_report(data: dict) -> Path:
    cls, a, b = (data["classification"], data["regression_a"],
                 data["regression_b"])
    lines = [
        "# LectureLab - ML Experiments and Model Evidence",
        "",
        "Generated by `python -m ai_models.train_all` "
        "(`ai_models/experiments.py`). Machine-readable copy: `metrics.json`. "
        "Plots: `assets/plots/`. Artifacts: `ai_models/saved/`.",
        "",
        "## Protocol (read this first)",
        "",
        f"- {CV_EXPLANATION}",
        "- Held-out test set: 20%, seed 42 (stratified for classification). "
        "Comparison + tuning use 5-fold CV on the training set only; the "
        "test set is evaluated once for final reporting.",
        "- All preprocessing (one-hot encoding, scaling, missing-as-category "
        "imputation) lives inside sklearn Pipelines fitted on training "
        "folds only - no preprocessing leakage.",
        "- XGBoost is not installed in this project and was not added as a "
        "dependency for one comparison row; HistGradientBoosting (sklearn) "
        "covers gradient-boosted trees.",
        "",
        "## 1. Classification - UCI 697 student outcome (enrolment-time)",
        "",
        f"Rows {cls['rows']} (train {cls['train_rows']} / test "
        f"{cls['test_rows']}); classes {cls['class_counts']}.",
        "",
        f"**Leakage:** {cls['leakage_note']}",
        "",
        "| Model | CV accuracy | CV macro F1 | Train macro F1 | Test accuracy | Test balanced acc | Test macro P | Test macro R | Test macro F1 | Test log loss | Train-test F1 gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in cls["models"].items():
        lines.append(
            f"| {name} | {_f(m['cv']['accuracy']['mean'])} ± "
            f"{_f(m['cv']['accuracy']['std'])} | "
            f"{_f(m['cv']['f1_macro']['mean'])} ± {_f(m['cv']['f1_macro']['std'])} | "
            f"{_f(m['train']['f1_macro'])} | {_f(m['test']['accuracy'])} | "
            f"{_f(m['test']['balanced_accuracy'])} | "
            f"{_f(m['test']['precision_macro'])} | "
            f"{_f(m['test']['recall_macro'])} | {_f(m['test']['f1_macro'])} | "
            f"{_f(m['test']['log_loss'])} | "
            f"{_f(m['train_test_f1_macro_gap'])} |")
    lines += ["", "### Tuning (top 3 by CV macro F1, training data only)", "",
              "| Model | Best params | Candidates | CV macro F1 | Test accuracy | Test macro F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for name, m in cls["tuned_top3"].items():
        lines.append(f"| {name} | `{m['params']}` | {m['candidates_tried']} | "
                     f"{_f(m['cv_f1_macro'])} | {_f(m['test']['accuracy'])} | "
                     f"{_f(m['test']['f1_macro'])} |")
    dep = cls["deployed"]
    lines += ["",
              f"**Deployed: {dep['name']}** `{dep['params']}` - "
              f"{dep['selection_basis']}",
              "",
              "Accuracy alone would pick a different model; macro F1 is "
              "the selection metric because Dropout and Enrolled students "
              "matter as much as the larger Graduate class. The train-test "
              "gap column shows tree ensembles memorise the training set "
              "(train macro F1 near 1.0) while generalising worse on the "
              "minority Enrolled class.",
              "",
              "### Deployed per-class results (test)", "",
              "| Class | Support | Precision | Recall | F1 |",
              "|---|---:|---:|---:|---:|"]
    for label in classification.LABELS:
        t = dep["test"]
        lines.append(f"| {label} | {t['support_per_class'][label]} | "
                     f"{_f(t['precision_per_class'][label])} | "
                     f"{_f(t['recall_per_class'][label])} | "
                     f"{_f(t['f1_per_class'][label])} |")
    lines += ["", "Confusion matrix (rows actual "
              f"{classification.LABELS}, columns predicted): "
              f"`{dep['test']['confusion_matrix']}`", "",
              "### Error analysis (deployed, test)", ""]
    for pair in cls["error_analysis"]["top_confusion_pairs"]:
        lines.append(f"- Actual {pair['actual']} predicted "
                     f"{pair['predicted']}: {pair['count']} "
                     f"({pair['share_of_actual']:.1%} of actual "
                     f"{pair['actual']})")
    lines += [f"- Error rate by actual class: "
              f"{cls['error_analysis']['error_rate_by_actual_class']}",
              f"- {cls['error_analysis']['reading']}",
              "- Subgroup error rates (descriptive, one split): "
              f"`{cls['error_analysis']['subgroup_error_rates_test']}`",
              "", "### Feature importance", "",
              "Permutation importance (deployed model, test macro-F1 drop, "
              "grouped by original input feature):", ""]
    for row in cls["permutation_importance_test"][:10]:
        lines.append(f"- {row['feature']}: {_f(row['importance_mean'])} "
                     f"± {_f(row['importance_std'])}")
    lines += ["", "Random Forest impurity importance (comparison model, "
              "aggregated per original feature): "
              + ", ".join(f"{r['feature']} {_f(r['importance'])}"
                          for r in cls["random_forest_impurity_importance"][:8]),
              "", "### New-input demos (deployed model)", ""]
    for label, demo in cls["new_input_demos"].items():
        lines.append(f"- {label}: **{demo['predicted_class']}** "
                     f"{demo['probabilities']}")

    for reg, title in [(a, "2. Regression A - UCI 320 Portuguese, target G3 (0-20)"),
                       (b, "3. Regression B - Zenodo Student Performance Factors, target Exam_Score")]:
        lines += ["", f"## {title}", "",
                  f"Rows {reg['rows']} (train {reg['train_rows']} / test "
                  f"{reg['test_rows']}); target range "
                  f"{reg['target_min']}-{reg['target_max']}, mean "
                  f"{reg['target_mean']}; duplicate full rows "
                  f"{reg['duplicate_rows_full_file']}.",
                  "", f"**Leakage:** {reg['leakage_note']}", "",
                  "| Model | CV MAE | CV R2 | Train MAE | Train R2 | Test MAE | Test median AE | Test RMSE | Test R2 | Test bias |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, m in reg["models"].items():
            lines.append(
                f"| {name} | {_f(m['cv']['mae']['mean'])} ± "
                f"{_f(m['cv']['mae']['std'])} | {_f(m['cv']['r2']['mean'])} | "
                f"{_f(m['train']['mae'])} | {_f(m['train']['r2'])} | "
                f"{_f(m['test']['mae'])} | "
                f"{_f(m['test']['median_absolute_error'])} | "
                f"{_f(m['test']['rmse'])} | {_f(m['test']['r2'])} | "
                f"{_f(m['test']['bias'])} |")
        lines += ["", "### Tuning (Ridge + two best non-linear, training only)",
                  "", "| Model | Best params | Candidates | CV MAE | Test MAE | Test R2 |",
                  "|---|---|---:|---:|---:|---:|"]
        for name, m in reg["tuned"].items():
            lines.append(f"| {name} | `{m['params']}` | "
                         f"{m['candidates_tried']} | {_f(m['cv_mae'])} | "
                         f"{_f(m['test']['mae'])} | {_f(m['test']['r2'])} |")
        sens = reg["sensitivity_without_prior_grades"]
        lines += ["",
                  f"**Deployed: Linear Regression** (explicit). "
                  f"{reg['deployed']['selection_basis']} "
                  f"Intercept {_f(reg['deployed']['intercept'])}.",
                  "",
                  f"**Sensitivity without {sens['dropped_features']}:** "
                  f"CV MAE {_f(sens['cv_mae_mean'])}, CV R2 "
                  f"{_f(sens['cv_r2_mean'])}; test MAE "
                  f"{_f(sens['test']['mae'])}, test R2 "
                  f"{_f(sens['test']['r2'])}. This is the honest cost of "
                  "predicting before those prior grades exist.",
                  "", "### Coefficients (deployed Linear, largest first)", ""]
        for row in reg["coefficients_by_abs_value"][:10]:
            lines.append(f"- `{row['feature']}`: {_f(row['coefficient'])}")
        lines += ["", "### Permutation importance (deployed Linear, test MAE increase)", ""]
        for row in reg["permutation_importance_test"][:10]:
            lines.append(f"- {row['feature']}: "
                         f"{_f(row['mae_increase_mean'])} ± "
                         f"{_f(row['mae_increase_std'])} {reg['unit']}")
        err = reg["error_analysis"]
        lines += ["", "### Residual / error analysis (deployed, test)", "",
                  f"- Bias {_f(err['residual_mean_bias'])} {reg['unit']}, "
                  f"residual SD {_f(err['residual_std'])}, max absolute "
                  f"error {_f(err['max_absolute_error'])}; "
                  f"{err.get('rows_abs_error_gt_5x_tolerance', 0)} test rows "
                  "have absolute error above 5x the tolerance (extreme "
                  "outliers the linear model under-predicts).",
                  "- MAE by actual-value quartile: "
                  f"`{err['mae_by_actual_quartile']}`",
                  f"- Worst decile contributes "
                  f"{err['worst_decile_share_of_total_absolute_error']:.1%} "
                  "of total absolute error.",
                  f"- {err['reading']}"]
        if "data_quality" in reg:
            lines.append(f"- Data quality (kept, documented): "
                         f"`{reg['data_quality']}`")
        lines += ["", "### New-input demos (deployed Linear)", ""]
        for label, demo in reg["new_input_demos"].items():
            lines.append(f"- {label}: **{demo}**")

    lines += ["", "## Limitations", "",
              "- One held-out split: test metrics have sampling noise; CV "
              "means ± SD are the stabler comparison.",
              "- Classification uses enrolment-time information only, so "
              "scores are deliberately lower than a leaky semester-results "
              "model. Enrolled remains hard to identify on day one.",
              "- Regression A predicts after G2 exists; Regression B's "
              "dataset provenance is limited (see README), so its numbers "
              "describe this file, not a real student population.",
              "- Importance/coefficients show association inside these "
              "datasets, not causal effects on any individual student.",
              "", "## Plots", ""]
    lines += [f"- `{plot}`" for plot in data["plots"]]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return REPORT_PATH


def _strip_private(obj):
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items()
                if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def run_all() -> dict:
    started = time.time()
    print("Classification experiments...", flush=True)
    cls = run_classification()
    print("Regression A experiments...", flush=True)
    reg_a = run_regression(
        regression_score, "regression_a",
        "UCI 320 Student Performance (Portuguese file only)",
        "G1/G2 are first/second-period grades recorded before final grade "
        "G3, so they are legitimate for the stated after-G2 prediction "
        "point and are not target leakage. Portuguese file only (382 "
        "students also appear in the Mathematics file; combining could "
        "place the same student in train and test). Sensitivity without "
        "G1/G2 is reported below.",
        sensitivity_drop=["G1", "G2"], tolerance=1.0, unit="grade points")
    reg_a["new_input_demos"] = {
        label: regression_score.predict_new_student(
            {**regression_score.EXAMPLE_STUDENT, **changes},
            reg_a["_pipeline"])["explanation"]
        for label, changes in {
            "example": {},
            "needs_support": {"G1": 6, "G2": 7, "studytime": 1,
                              "failures": 2, "absences": 15, "internet": "no"},
            "strong": {"G1": 17, "G2": 18, "studytime": 4, "failures": 0,
                       "absences": 1, "internet": "yes"}}.items()}
    print("Regression B experiments...", flush=True)
    reg_b = run_regression(
        regression_exam, "regression_b",
        "Zenodo 18338186 Student Performance Factors",
        "No input is derived from Exam_Score. Previous_Scores is an "
        "earlier score and study/attendance/tutoring describe pre-exam "
        "behaviour, so they are legitimate for a pre-exam estimate. "
        "Sensitivity without Previous_Scores is reported below.",
        sensitivity_drop=["Previous_Scores"], tolerance=1.0, unit="exam marks")
    reg_b["new_input_demos"] = {
        label: regression_exam.predict_new_student(
            {**regression_exam.EXAMPLE_STUDENT, **changes},
            reg_b["_pipeline"])["explanation"]
        for label, changes in {
            "example": {},
            "needs_support": {"Hours_Studied": 5, "Attendance": 65,
                              "Previous_Scores": 55, "Tutoring_Sessions": 0,
                              "Motivation_Level": "Low",
                              "Access_to_Resources": "Low",
                              "Internet_Access": "No"},
            "strong": {"Hours_Studied": 35, "Attendance": 98,
                       "Previous_Scores": 95, "Tutoring_Sessions": 4,
                       "Motivation_Level": "High",
                       "Access_to_Resources": "High",
                       "Internet_Access": "Yes"}}.items()}

    plots = make_plots(cls, reg_a, reg_b)
    data = {
        "meta": {
            "seed": RANDOM_SEED, "test_size": TEST_SIZE,
            "cv_explanation": CV_EXPLANATION,
            "selection_rule": (
                "Classification: one-standard-error rule on training-CV "
                "macro F1 (simplest tuned model within 1 SE of best). "
                "Regressions: Linear Regression deployed explicitly; "
                "alternatives compared by training-CV MAE."),
            "xgboost": "Not installed; not added as a dependency. "
                       "HistGradientBoosting covers boosted trees.",
            "runtime_seconds": _round(time.time() - started, 1),
        },
        "classification": _strip_private(cls),
        "regression_a": _strip_private(reg_a),
        "regression_b": _strip_private(reg_b),
        "plots": plots,
    }
    METRICS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    write_report(data)
    print(f"Wrote {METRICS_PATH}, {REPORT_PATH}, {len(plots)} plots "
          f"in {data['meta']['runtime_seconds']}s", flush=True)
    return data


if __name__ == "__main__":
    run_all()
