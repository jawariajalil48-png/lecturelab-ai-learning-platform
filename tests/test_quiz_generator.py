"""Teacher Quiz Generator + themed PPTX tests."""

import io
import unittest

from pptx import Presentation

from generator.content_generator import generate_package
from generator.export_manager import export_slides_pptx
from generator.knowledge_packs import PACKS, match_topic
from generator.quiz_generator import (
    export_quiz_docx, export_quiz_pdf, generate_quiz_paper, question_bank,
)


class TestQuizGenerator(unittest.TestCase):
    def test_all_packs_have_all_question_types(self):
        for pack in PACKS:
            with self.subTest(pack=pack["name"]):
                types = {q["type"] for q in question_bank(pack)}
                self.assertEqual(types, {"MCQ", "Objective", "Subjective"})
                subtypes = {q["subtype"] for q in question_bank(pack)}
                self.assertTrue({"True/False", "Fill in the blank",
                                 "Short answer"} <= subtypes)
                for q in question_bank(pack):
                    self.assertIn(q["clo"], ("CLO1", "CLO2", "CLO3"))
                    self.assertTrue(q["bloom"])
                    self.assertTrue(q["answer"])
                    self.assertTrue(q["marking"])

    def test_paper_types_clo_marks_total(self):
        pack = match_topic("Microorganisms")
        paper = generate_quiz_paper(
            pack, types=("MCQ", "Objective", "Subjective"), count=9,
            marks_per_question=2)
        self.assertEqual(len(paper["questions"]), 9)
        self.assertEqual(paper["total_marks"], 18)
        self.assertEqual({q["type"] for q in paper["questions"]},
                         {"MCQ", "Objective", "Subjective"})
        clo3 = generate_quiz_paper(pack, types=("Objective", "Subjective"),
                                   count=5, clo="CLO3", marks_per_question=5)
        self.assertTrue(all(q["clo"] == "CLO3" for q in clo3["questions"]))
        self.assertEqual(clo3["total_marks"],
                         5 * len(clo3["questions"]))
        self.assertGreater(len(export_quiz_docx(paper, with_answers=True)), 1000)
        self.assertGreater(len(export_quiz_pdf(paper)), 1000)

    def test_student_package_has_practice_quiz_only(self):
        student = generate_package(topic="Microorganisms", mode="Student")
        self.assertEqual(student["tab_order"][0], "Study Notes")
        self.assertTrue(student["quiz"])  # practice MCQs exist
        # Generator controls are Teacher-mode UI; package itself carries
        # no quiz paper for students.
        self.assertNotIn("quiz_paper", student)


class TestThemedPptx(unittest.TestCase):
    def test_pptx_themed_with_diagram(self):
        package = generate_package(topic="Microorganisms", mode="Teacher")
        data = export_slides_pptx(package)
        prs = Presentation(io.BytesIO(data))
        self.assertGreaterEqual(len(prs.slides), 10)
        for slide in prs.slides:
            rgb = str(slide.background.fill.fore_color.rgb)
            self.assertNotEqual(rgb, "FFFFFF")  # no plain white slides
        pictures = sum(1 for s in prs.slides for sh in s.shapes
                       if sh.shape_type == 13)
        self.assertGreaterEqual(pictures, 1)  # diagram embedded


if __name__ == "__main__":
    unittest.main()
