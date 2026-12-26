"""Tests for GUI-support logic: journey flow, form metadata, graph schema,
generator difficulty, and Random Forest feature importance."""

import tempfile
import unittest
from pathlib import Path

from agent.journey import (
    agent_mastery_from_results,
    clear_journey_results,
    load_journey_results,
    save_journey_results,
    infer_concept,
    journey_summary,
    merge_results,
    recommended_graph_concept,
    results_from_agent_state,
    results_from_quiz,
)
from agent.scenarios import start_scenario
from ai_models import classification, form_options, regression_exam, regression_score
from generator.content_generator import generate_package
from graph_db.schema_info import (
    offline_lecture_preview,
    prerequisite_chain,
    schema_summary,
)


class TestJourneyFlow(unittest.TestCase):
    def test_infer_concept_from_topic(self):
        self.assertEqual(infer_concept("Linear Regression"), "Linear Regression")
        self.assertEqual(infer_concept("Neo4j Cypher queries"), "Graph Databases")
        self.assertEqual(infer_concept("Photosynthesis"), "Photosynthesis")

    def test_quiz_result_builds_profile_and_graph_recommendation(self):
        results = results_from_quiz(
            "Linear Regression", {"score": 2, "total": 5, "percentage": 40.0})
        self.assertEqual(results, {"Linear Regression": (0.4, 1)})
        summary = journey_summary(results, {"percentage": 40.0})
        self.assertTrue(summary["has_profile"])
        self.assertEqual(summary["weakest_concept"], "Linear Regression")
        self.assertEqual(summary["graph_concept"], "Linear Regression")
        self.assertEqual(summary["recommended_difficulty"], "beginner")
        self.assertTrue(summary["recommendations"])

    def test_merge_results_weighted_average(self):
        merged = merge_results({"Classification": (0.4, 1)},
                               {"Classification": (0.8, 1),
                                "Graph Databases": (0.9, 2)})
        self.assertEqual(merged["Classification"], (0.6, 2))
        self.assertEqual(merged["Graph Databases"], (0.9, 2))

    def test_journey_profile_persists_to_local_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journey_profile.json"
            self.assertEqual(load_journey_results(path), {})
            save_journey_results({"Linear Regression": (0.8, 2),
                                  "Classification": (0.4, 1)}, path)
            self.assertEqual(load_journey_results(path),
                             {"Linear Regression": (0.8, 2),
                              "Classification": (0.4, 1)})
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(load_journey_results(path), {})
            save_journey_results({"Classification": (0.4, 1)}, path)
            clear_journey_results(path)
            self.assertEqual(load_journey_results(path), {})

    def test_merge_results_zero_attempts_no_crash(self):
        # Regression: agent state carries mastery for unattempted concepts
        # with 0 attempts; merging those must not divide by zero.
        merged = merge_results({"Linear Regression": (1.0, 1)},
                               {"Linear Regression": (0.2, 0),
                                "Classification": (0.2, 0)})
        self.assertEqual(merged["Linear Regression"], (1.0, 1))
        state = {"mastery": {"Linear Regression": 0.3, "Classification": 0.2},
                 "history": [{"concept": "Linear Regression"}]}
        self.assertEqual(results_from_agent_state(state),
                         {"Linear Regression": (0.3, 1)})

    def test_agent_mastery_and_personalised_scenario(self):
        results = {"Linear Regression": (0.35, 1), "Classification": (0.9, 1)}
        mastery = agent_mastery_from_results(results)
        self.assertEqual(mastery["Linear Regression"], 0.35)
        self.assertEqual(mastery["Classification"], 0.9)
        session = start_scenario("personalised", mastery_by_concept=mastery)
        self.assertEqual(session.scenario_name, "personalised")
        self.assertAlmostEqual(session.state.mastery["Linear Regression"], 0.35)
        question = session.get_current_question()
        session.submit_answer(question.correct_index)
        agent_results = results_from_agent_state(session.state.snapshot())
        self.assertIn("Linear Regression", agent_results)
        self.assertGreater(agent_results["Linear Regression"][0], 0.35)

    def test_recommended_graph_concept_default(self):
        self.assertEqual(recommended_graph_concept({}), "Linear Regression")
        self.assertEqual(
            recommended_graph_concept({"Classification": (0.3, 1),
                                       "Linear Regression": (0.9, 1)}),
            "Classification")


class TestFormOptions(unittest.TestCase):
    def test_classification_options_come_from_dataset(self):
        frame = classification.load_data()
        courses = form_options.observed_options(frame, "Course")
        self.assertIn(9119, courses)
        self.assertEqual(form_options.value_label("Course", 9119),
                         "9119 - Informatics Engineering")
        self.assertEqual(form_options.value_label("Debtor", 1), "Yes")
        low, high = form_options.numeric_range(frame, "Admission grade")
        self.assertEqual((low, high), (95.0, 190.0))

    def test_regression_labels_and_ranges(self):
        frame = regression_score.load_data()
        self.assertEqual(form_options.observed_options(frame, "school"),
                         ["GP", "MS"])
        self.assertIn("Gabriel Pereira",
                      form_options.value_label("school", "GP"))
        self.assertEqual(form_options.numeric_range(frame, "G2"), (0.0, 19.0))
        exam = regression_exam.load_data()
        self.assertIn("Missing", form_options.value_label("Teacher_Quality", None))
        self.assertEqual(form_options.observed_options(exam, "Gender"),
                         ["Female", "Male"])


class TestGraphSchemaInfo(unittest.TestCase):
    def test_schema_summary_matches_setup_counts(self):
        summary = schema_summary()
        self.assertEqual(summary["total_nodes"], 28)
        self.assertEqual(summary["total_relationships"], 48)
        self.assertIn("Concept", summary["node_counts"])
        self.assertIn("REQUIRES", summary["relationship_counts"])
        self.assertIn("difficulty", summary["node_properties"]["Concept"])
        self.assertIn("score",
                      summary["relationship_properties"]["STRUGGLES_WITH"])

    def test_prerequisite_chain_and_offline_preview(self):
        chain = prerequisite_chain("Linear Regression")
        names = [row["prerequisite"] for row in chain]
        self.assertIn("Basic Statistics", names)
        self.assertIn("Data Preprocessing", names)
        self.assertIn("Python Basics", names)  # indirect, via preprocessing
        preview = offline_lecture_preview("Linear Regression")
        self.assertTrue(preview)
        self.assertTrue(all(row["recommended_lecture"] for row in preview))
        self.assertEqual(prerequisite_chain("Python Basics"), [])


class TestGeneratorDifficulty(unittest.TestCase):
    def test_difficulty_changes_quiz_count_and_exercises(self):
        beginner = generate_package(topic="Linear Regression",
                                    difficulty="Beginner")
        advanced = generate_package(topic="Linear Regression",
                                    difficulty="Advanced")
        self.assertEqual(beginner["difficulty"], "Beginner")
        self.assertEqual(len(beginner["quiz"]), 3)
        self.assertEqual(len(generate_package(
            topic="Linear Regression", difficulty="Intermediate")["quiz"]), 5)
        self.assertEqual(len(advanced["quiz"]), 8)
        self.assertTrue(all(e["answer"] for e in beginner["exercises"]))
        self.assertTrue(all(q["correct_answer"] in q["options"]
                            for q in advanced["quiz"]))
        with self.assertRaises(ValueError):
            generate_package(topic="X", difficulty="Extreme")


class TestFeatureImportance(unittest.TestCase):
    def test_importance_aggregated_per_original_feature(self):
        outcome = classification.train_and_evaluate()
        importance = classification.feature_importance(
            outcome["models"]["Random Forest"]["pipeline"], top_n=10)
        self.assertFalse(importance.empty)
        self.assertLessEqual(len(importance), 10)
        self.assertTrue(set(importance["Feature"]).issubset(
            set(classification.FEATURES)))
        self.assertGreater(importance["Importance"].sum(), 0)
        self.assertTrue(importance["Importance"].is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main()
