"""Tests for the Adaptive Learning Agent.

Run: .venv/bin/python -m unittest tests.test_agent -v
"""

import unittest

from agent.learning_agent import (
    CONCEPT_ORDER,
    Action,
    AdaptiveLearningAgent,
    AgentState,
)
from agent.scenarios import start_scenario


def answer_correctly(session):
    question = session.get_current_question()
    return session.submit_answer(question.correct_index)


def answer_wrongly(session):
    question = session.get_current_question()
    wrong = (question.correct_index + 1) % len(question.options)
    return session.submit_answer(wrong)


class TestQuestionBank(unittest.TestCase):
    def test_four_concepts_with_all_difficulties(self):
        from agent.learning_agent import CONCEPT_BANK
        self.assertGreaterEqual(len(CONCEPT_ORDER), 4)
        for concept in CONCEPT_BANK.values():
            for difficulty in ("easy", "normal", "advanced"):
                self.assertGreaterEqual(len(concept.questions[difficulty]), 1)
                for question in concept.questions[difficulty]:
                    self.assertEqual(len(question.options), 4)
                    self.assertTrue(0 <= question.correct_index < 4)
                    self.assertTrue(question.explanation)
            self.assertTrue(concept.simple_explanation)


class TestScenarios(unittest.TestCase):
    def test_struggling_starts_easy_with_explanation(self):
        session = start_scenario("struggling")
        self.assertEqual(session.state.difficulty, "easy")
        self.assertIn(session.state.current_action,
                      (Action.EXPLAIN, Action.SIMPLIFY, Action.EASIER_PRACTICE))
        self.assertTrue(session.state.current_reason)

    def test_high_performing_starts_advanced(self):
        session = start_scenario("high_performing")
        self.assertEqual(session.state.difficulty, "advanced")
        self.assertEqual(session.state.current_action, Action.ADVANCED_QUESTION)

    def test_scenarios_get_different_actions(self):
        struggling = start_scenario("struggling")
        strong = start_scenario("high_performing")
        self.assertNotEqual(struggling.state.current_action,
                            strong.state.current_action)
        self.assertNotEqual(struggling.state.difficulty, strong.state.difficulty)

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            start_scenario("nope")


class TestStateUpdates(unittest.TestCase):
    def test_correct_answer_raises_mastery_and_score(self):
        session = start_scenario("struggling")
        before_mastery = session.state.current_mastery
        result = answer_correctly(session)
        self.assertTrue(result["was_correct"])
        self.assertGreater(session.state.mastery["Linear Regression"], before_mastery)
        self.assertGreater(session.state.score, 0)
        self.assertEqual(session.state.attempts, 1)
        self.assertEqual(session.state.correct, 1)
        self.assertTrue(result["next_reason"])

    def test_wrong_answers_trigger_revision(self):
        session = start_scenario("struggling")
        answer_wrongly(session)
        result = answer_wrongly(session)
        self.assertFalse(result["was_correct"])
        self.assertEqual(session.state.consecutive_wrong, 2)
        self.assertEqual(result["next_action"], Action.REVISE.value)

    def test_high_performer_advances_concept(self):
        session = start_scenario("high_performing")
        first_concept = session.state.current_concept
        result = answer_correctly(session)  # 0.80 + 0.20 -> mastery 1.0
        self.assertEqual(result["next_action"], Action.ADVANCE.value)
        self.assertNotEqual(session.state.current_concept, first_concept)

    def test_action_depends_on_state_not_script(self):
        agent = AdaptiveLearningAgent()
        low = AgentState(mastery={c: 0.2 for c in CONCEPT_ORDER},
                         concept_attempts={c: 1 for c in CONCEPT_ORDER})
        high = AgentState(mastery={c: 0.8 for c in CONCEPT_ORDER},
                          concept_attempts={c: 1 for c in CONCEPT_ORDER})
        self.assertNotEqual(agent.decide(low)[0], agent.decide(high)[0])

    def test_invalid_choice_raises(self):
        session = start_scenario("struggling")
        with self.assertRaises(ValueError):
            session.submit_answer(99)

    def test_reset_restores_initial_state(self):
        session = start_scenario("struggling")
        answer_correctly(session)
        answer_wrongly(session)
        snapshot = session.reset()
        self.assertEqual(snapshot["attempts"], 0)
        self.assertEqual(snapshot["score"], 0)
        self.assertEqual(snapshot["current_concept"], CONCEPT_ORDER[0])
        self.assertAlmostEqual(snapshot["current_mastery"], 0.20)


if __name__ == "__main__":
    unittest.main()
