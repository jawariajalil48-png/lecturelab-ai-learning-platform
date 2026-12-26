"""Tests for Learning DNA personalised profiles.

Run: .venv/bin/python -m unittest tests.test_learning_dna -v
"""

import unittest

from agent.learning_dna import (
    before_after_demo,
    build_profile,
    profile_from_agent_session,
    recommend,
)
from agent.scenarios import start_scenario


class TestProfile(unittest.TestCase):
    def test_mastered_weak_and_difficulty(self):
        profile = build_profile("A", {
            "Linear Regression": (0.30, 6),
            "Classification": (0.90, 2),
        })
        self.assertEqual(profile.weak_concepts, ["Linear Regression"])
        self.assertEqual(profile.mastered_concepts, ["Classification"])
        self.assertEqual(profile.total_attempts, 8)
        self.assertIn(profile.recommended_difficulty,
                      ("beginner", "intermediate", "advanced"))

    def test_invalid_score_raises(self):
        with self.assertRaises(ValueError):
            build_profile("A", {"Linear Regression": (1.5, 1)})


class TestRecommendations(unittest.TestCase):
    def test_weak_vs_strong_recommendations_differ(self):
        weak = build_profile("Weak", {"Linear Regression": (0.30, 6),
                                      "Classification": (0.40, 5)})
        strong = build_profile("Strong", {"Linear Regression": (0.92, 2),
                                          "Classification": (0.88, 2)})
        weak_recs = recommend(weak)
        strong_recs = recommend(strong)
        self.assertNotEqual([r["action"] for r in weak_recs],
                            [r["action"] for r in strong_recs])
        self.assertTrue(all(r["difficulty"] == "beginner" for r in weak_recs))
        self.assertTrue(all(r["difficulty"] == "advanced" for r in strong_recs))
        self.assertEqual(weak.recommended_difficulty, "beginner")
        self.assertEqual(strong.recommended_difficulty, "advanced")

    def test_weakest_concept_recommended_first(self):
        profile = build_profile("A", {"Classification": (0.45, 3),
                                      "Linear Regression": (0.20, 5)})
        self.assertEqual(recommend(profile)[0]["concept"], "Linear Regression")
        self.assertEqual(recommend(profile)[0]["priority"], "high")

    def test_before_after_demo_changes(self):
        demo = before_after_demo()
        before = demo["improving_student"]["before"]
        after = demo["improving_student"]["after"]
        self.assertNotEqual(
            [r["action"] for r in before["recommendations"]],
            [r["action"] for r in after["recommendations"]])
        self.assertLess(before["profile"]["progress"],
                        after["profile"]["progress"])
        two = demo["two_students"]
        self.assertNotEqual(
            two["student_a"]["profile"]["recommended_difficulty"],
            two["student_b"]["profile"]["recommended_difficulty"])


class TestAgentIntegration(unittest.TestCase):
    def test_profile_from_agent_session(self):
        session = start_scenario("struggling")
        question = session.get_current_question()
        session.submit_answer(question.correct_index)
        profile = profile_from_agent_session(session, "Demo Student")
        self.assertEqual(profile.student_name, "Demo Student")
        self.assertIn("Linear Regression", profile.results)
        self.assertEqual(profile.results["Linear Regression"].attempts, 1)
        self.assertGreater(profile.results["Linear Regression"].score, 0.20)
        self.assertTrue(recommend(profile))


if __name__ == "__main__":
    unittest.main()
