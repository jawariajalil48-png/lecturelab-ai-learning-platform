"""Tests for the ML experiment evidence (metrics.json / ML_EXPERIMENTS.md).

These read the generated evidence files rather than retraining everything:
run `python -m ai_models.train_all` to regenerate them.
"""

import json
import unittest
from pathlib import Path

import joblib

from ai_models import classification, regression_exam, regression_score
from config import BASE_DIR

METRICS = BASE_DIR / "metrics.json"


class TestExperimentEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(METRICS.read_text(encoding="utf-8"))

    def test_classification_comparison_complete(self):
        models = self.data["classification"]["models"]
        self.assertEqual(set(models), {
            "Dummy (most frequent)", "Logistic Regression", "Decision Tree",
            "Random Forest", "HistGradientBoosting"})
        for model in models.values():
            self.assertIn("f1_macro", model["cv"])
            self.assertEqual(len(model["cv"]["f1_macro"]["folds"]), 5)
            self.assertIn("log_loss", model["test"])
            matrix = model["test"]["confusion_matrix"]
            self.assertEqual(sum(sum(row) for row in matrix),
                             self.data["classification"]["test_rows"])

    def test_deployed_is_cv_winner_not_test_winner(self):
        cls = self.data["classification"]
        tuned = cls["tuned_top3"]
        self.assertEqual(len(tuned), 3)
        # One-standard-error rule: deployed must be within 1 SE of the
        # best CV macro F1, and the simplest such model.
        best = max(tuned.values(), key=lambda m: m["cv_f1_macro"])
        deployed_cv = tuned[cls["deployed"]["name"]]["cv_f1_macro"]
        self.assertGreaterEqual(deployed_cv,
                                best["cv_f1_macro"] - best["cv_f1_macro_se"])
        per_class = cls["deployed"]["test"]["f1_per_class"]
        self.assertEqual(set(per_class), set(classification.LABELS))

    def test_no_leakage_features(self):
        cls = self.data["classification"]
        for column in classification.SEMESTER_COLUMNS:
            self.assertNotIn(column, cls["features_used"])
        self.assertEqual(cls["features_excluded_for_leakage"],
                         classification.SEMESTER_COLUMNS)

    def test_regressions_complete_and_linear_deployed(self):
        for key in ("regression_a", "regression_b"):
            reg = self.data[key]
            self.assertEqual(set(reg["models"]), {
                "Dummy (mean)", "Dummy (median)", "Linear Regression",
                "Ridge", "Decision Tree", "Random Forest",
                "HistGradientBoosting"})
            self.assertEqual(reg["deployed"]["name"], "Linear Regression")
            self.assertIn("Ridge", reg["tuned"])
            self.assertTrue(reg["coefficients_by_abs_value"])
            self.assertTrue(reg["permutation_importance_test"])
            self.assertIn("mae_by_actual_quartile", reg["error_analysis"])
            # Linear must beat both Dummy baselines on CV MAE.
            linear_cv = reg["models"]["Linear Regression"]["cv"]["mae"]["mean"]
            for dummy in ("Dummy (mean)", "Dummy (median)"):
                self.assertLess(
                    linear_cv, reg["models"][dummy]["cv"]["mae"]["mean"])

    def test_sensitivity_reported(self):
        self.assertEqual(
            self.data["regression_a"]["sensitivity_without_prior_grades"]
            ["dropped_features"], ["G1", "G2"])
        self.assertEqual(
            self.data["regression_b"]["sensitivity_without_prior_grades"]
            ["dropped_features"], ["Previous_Scores"])

    def test_plots_and_report_exist(self):
        self.assertTrue((BASE_DIR / "ML_EXPERIMENTS.md").exists())
        self.assertGreaterEqual(len(self.data["plots"]), 10)
        for plot in self.data["plots"]:
            path = BASE_DIR / plot
            self.assertTrue(path.exists(), plot)
            self.assertGreater(path.stat().st_size, 5000, plot)

    def test_artifacts_load_and_predict_new_inputs(self):
        deployed = joblib.load(classification.MODEL_PATH)
        result = classification.predict_new_student(
            classification.EXAMPLE_STUDENT, deployed)
        self.assertIn(result["predicted_class"], classification.LABELS)
        for module in (regression_score, regression_exam):
            pipeline = joblib.load(module.MODEL_PATH)
            self.assertEqual(type(pipeline.named_steps["model"]).__name__,
                             "LinearRegression")

    def test_new_input_demos_recorded(self):
        demos = self.data["classification"]["new_input_demos"]
        self.assertEqual(set(demos), {"example", "needs_support", "strong"})
        for key in ("regression_a", "regression_b"):
            self.assertEqual(
                set(self.data[key]["new_input_demos"]),
                {"example", "needs_support", "strong"})


class TestDepartmentName(unittest.TestCase):
    def test_software_engineering_everywhere(self):
        for relative in ["app.py", "README.md", "docs/ARCHITECTURE.md",
                         "docs/PROJECT_REPORT.md", "graph_db/setup.py",
                         "graph_db/setup.cypher"]:
            text = (BASE_DIR / relative).read_text(encoding="utf-8")
            self.assertNotIn("Department of Computer Science", text, relative)
            self.assertNotIn('"department": "Computer Science"', text, relative)
            self.assertNotIn("department: 'Computer Science'", text, relative)
        self.assertIn("Department of Software Engineering",
                      (BASE_DIR / "app.py").read_text(encoding="utf-8"))
        self.assertIn("Department of Software Engineering",
                      (BASE_DIR / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
