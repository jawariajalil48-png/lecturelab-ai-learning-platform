"""Tests for the multi-subject offline knowledge-pack library."""

import unittest

from generator.content_generator import generate_package
from generator.diagrams import build_diagram, render_diagram_png
from generator.knowledge_packs import PACKS, match_topic, topics_by_subject


class TestPackCompleteness(unittest.TestCase):
    def test_at_least_24_packs_across_subjects(self):
        self.assertGreaterEqual(len(PACKS), 24)
        subjects = topics_by_subject()
        for subject in ["AI / Computer Science", "Biology", "Chemistry",
                        "Physics", "Mathematics"]:
            self.assertIn(subject, subjects)
        self.assertIn("Microorganisms", subjects["Biology"])

    def test_every_pack_has_real_content(self):
        for pack in PACKS:
            with self.subTest(pack=pack["name"]):
                self.assertTrue(pack["definition"])
                self.assertTrue(pack["intuition"])
                self.assertGreaterEqual(len(pack["terms"]), 4)
                self.assertGreaterEqual(len(pack["steps"]), 4)
                self.assertTrue(pack["formula"])
                self.assertTrue(any(ch.isdigit() for ch in pack["example"]))
                self.assertGreaterEqual(len(pack["mistakes"]), 3)
                self.assertGreaterEqual(len(pack["quiz"]), 8)
                for question in pack["quiz"]:
                    self.assertIn(question["correct_answer"],
                                  question["options"])
                    self.assertTrue(question["explanation"])
                self.assertGreaterEqual(len(pack["exercises"]), 3)
                for exercise in pack["exercises"]:
                    self.assertTrue(exercise["answer"])

    def test_every_pack_diagram_renders(self):
        for pack in PACKS:
            with self.subTest(pack=pack["name"]):
                png = render_diagram_png(
                    build_diagram(pack["name"], [], pack["diagram"]))
                self.assertGreater(len(png), 5000)


class TestTopicMatching(unittest.TestCase):
    def test_aliases_and_fuzzy(self):
        cases = {"regression": "Linear Regression",
                 "random forest": "Classification and Random Forest",
                 "a star": "Search Algorithms (BFS, DFS, A*)",
                 "agents": "Intelligent Agents",
                 "microbes": "Microorganisms",
                 "photosynthesis": "Photosynthesis",
                 "acids": "Acids and Bases",
                 "newton laws": "Newton's Laws of Motion",
                 "quadratic": "Quadratic Equations",
                 "probability": "Probability Basics",
                 "Linear Regressoin": "Linear Regression"}
        for topic, expected in cases.items():
            with self.subTest(topic=topic):
                self.assertEqual(match_topic(topic)["name"], expected)

    def test_unknown_topic_honest_message(self):
        self.assertIsNone(match_topic("Ancient Roman History"))
        with self.assertRaises(ValueError) as ctx:
            generate_package(topic="Ancient Roman History")
        message = str(ctx.exception)
        self.assertIn("Biology", message)
        self.assertIn("upload", message.lower())


class TestStudentTeacherOrdering(unittest.TestCase):
    def test_student_notes_first_teacher_slides_first(self):
        student = generate_package(topic="Microorganisms", mode="Student")
        teacher = generate_package(topic="Microorganisms", mode="Teacher")
        self.assertEqual(student["tab_order"][0], "Study Notes")
        self.assertEqual(teacher["tab_order"][0], "Slides")
        self.assertEqual(teacher["tab_order"][1], "Teaching Script")
        self.assertEqual(student["subject"], "Biology")
        self.assertTrue(any("binary fission" in s["body"].lower()
                            for s in student["notes"]["sections"]))
        self.assertTrue(any("0–5 min" in s["heading"]
                            for s in teacher["teaching_script"]))
        self.assertTrue(all(s.get("board_work") and s.get("homework")
                            for s in teacher["teaching_script"]))

    def test_no_scaffold_filler_in_topic_mode(self):
        package = generate_package(topic="Linear Regression")
        text = " ".join(s["body"] for s in package["notes"]["sections"])
        self.assertNotIn("in your own words, then list", text)
        self.assertIn("6.4", text)


if __name__ == "__main__":
    unittest.main()
