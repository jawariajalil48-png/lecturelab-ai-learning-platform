"""Tests for the three LectureLab AI models.

Run from the project root:  python -m unittest discover -s tests -v

These tests train the real models on the real datasets and check that
metrics are sane, leakage safeguards hold, and user-entered predictions work.
"""

import unittest

from ai_models import classification, regression_exam, regression_score


class TestClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outcome = classification.train_and_evaluate()

    def test_shape_and_split(self):
        self.assertEqual(self.outcome["rows"], 4424)
        self.assertEqual(self.outcome["train_rows"] + self.outcome["test_rows"], 4424)

    def test_no_semester_leakage_features(self):
        for column in classification.SEMESTER_COLUMNS:
            self.assertNotIn(column, self.outcome["features_used"])
        self.assertEqual(len(self.outcome["features_used"]), 24)

    def test_metrics_are_valid(self):
        for result in self.outcome["models"].values():
            metrics = result["metrics"]
            for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
                self.assertGreaterEqual(metrics[key], 0.0)
                self.assertLessEqual(metrics[key], 1.0)
            self.assertEqual(metrics["confusion_matrix"].sum(),
                             self.outcome["test_rows"])

    def test_predict_new_student(self):
        pipeline = self.outcome["models"]["Random Forest"]["pipeline"]
        result = classification.predict_new_student(
            classification.EXAMPLE_STUDENT, pipeline)
        self.assertIn(result["predicted_class"], classification.LABELS)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)

    def test_comparison_models_and_deployed(self):
        self.assertEqual(set(self.outcome["models"]), {
            "Dummy (most frequent)", "Logistic Regression", "Decision Tree",
            "Random Forest", "HistGradientBoosting"})
        # Dummy must be clearly worse than every real model on macro F1.
        dummy = self.outcome["models"]["Dummy (most frequent)"]["metrics"]
        for name, result in self.outcome["models"].items():
            if not name.startswith("Dummy"):
                self.assertGreater(result["metrics"]["f1_macro"],
                                   dummy["f1_macro"], name)
        deployed = self.outcome["deployed"]
        result = classification.predict_new_student(
            classification.EXAMPLE_STUDENT, deployed["pipeline"])
        self.assertIn(result["predicted_class"], classification.LABELS)
        self.assertIn("log_loss", deployed["metrics"])
        self.assertEqual(
            set(deployed["metrics"]["f1_per_class"]),
            set(classification.LABELS))

    def test_missing_feature_raises(self):
        with self.assertRaises(ValueError):
            classification.predict_new_student({"Course": 9119})


class TestRegressionScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outcome = regression_score.train_and_evaluate()

    def test_portuguese_only(self):
        self.assertEqual(self.outcome["rows"], 649)

    def test_metrics_are_valid(self):
        metrics = self.outcome["metrics"]
        self.assertGreater(metrics["mae"], 0)
        self.assertLessEqual(metrics["r2"], 1.0)
        self.assertEqual(len(self.outcome["actual_vs_predicted"]),
                         self.outcome["test_rows"])

    def test_comparison_models_and_linear_deployed(self):
        self.assertEqual(set(self.outcome["models"]), {
            "Dummy (mean)", "Dummy (median)", "Linear Regression", "Ridge",
            "Decision Tree", "Random Forest", "HistGradientBoosting"})
        self.assertEqual(self.outcome["deployed_name"], "Linear Regression")
        self.assertEqual(
            type(self.outcome["pipeline"].named_steps["model"]).__name__,
            "LinearRegression")
        linear = self.outcome["models"]["Linear Regression"]["metrics"]
        for dummy in ("Dummy (mean)", "Dummy (median)"):
            self.assertLess(linear["mae"],
                            self.outcome["models"][dummy]["metrics"]["mae"])

    def test_predict_new_student(self):
        result = regression_score.predict_new_student(
            regression_score.EXAMPLE_STUDENT, self.outcome["pipeline"])
        self.assertGreaterEqual(result["predicted_g3_display"], 0)
        self.assertLessEqual(result["predicted_g3_display"], 20)


class TestRegressionExam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.outcome = regression_exam.train_and_evaluate()

    def test_shape_and_quality_facts(self):
        self.assertEqual(self.outcome["rows"], 6607)
        quality = self.outcome["data_quality"]
        self.assertEqual(quality["rows_above_100"], 1)
        self.assertEqual(quality["exam_score_max"], 101)
        self.assertEqual(quality["missing_by_column"], {
            "Teacher_Quality": 78,
            "Parental_Education_Level": 90,
            "Distance_from_Home": 67,
        })

    def test_metrics_are_valid(self):
        metrics = self.outcome["metrics"]
        self.assertGreater(metrics["mae"], 0)
        self.assertLessEqual(metrics["r2"], 1.0)

    def test_comparison_models_and_linear_deployed(self):
        self.assertEqual(set(self.outcome["models"]), {
            "Dummy (mean)", "Dummy (median)", "Linear Regression", "Ridge",
            "Decision Tree", "Random Forest", "HistGradientBoosting"})
        self.assertEqual(self.outcome["deployed_name"], "Linear Regression")
        linear = self.outcome["models"]["Linear Regression"]["metrics"]
        for dummy in ("Dummy (mean)", "Dummy (median)"):
            self.assertLess(linear["mae"],
                            self.outcome["models"][dummy]["metrics"]["mae"])

    def test_predict_new_student_with_missing_category(self):
        student = dict(regression_exam.EXAMPLE_STUDENT)
        student["Teacher_Quality"] = None  # must be handled as "Missing"
        result = regression_exam.predict_new_student(student, self.outcome["pipeline"])
        self.assertGreaterEqual(result["predicted_exam_score_display"], 0)
        self.assertLessEqual(result["predicted_exam_score_display"], 100)


if __name__ == "__main__":
    unittest.main()
