"""Tests for the lecture generator.

Run from the project root:
    .venv/bin/python -m unittest tests.test_generator -v
Fixtures (a small PDF and PPTX) are created in-memory inside the tests.
"""

import io
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from docx import Document
from pptx import Presentation
from pypdf import PdfReader

from generator.content_generator import (
    export_notes_docx,
    export_notes_pdf,
    export_quiz_exercises_docx,
    export_script_docx,
    export_slides_pptx,
    generate_package,
)
from generator.diagrams import render_diagram_png
from generator.pdf_processor import extract_pdf
from generator.ppt_processor import extract_pptx
from generator.quizzes import score_quiz

SOURCE_TEXT = """Introduction to Photosynthesis
Photosynthesis is the process by which green plants convert sunlight into
chemical energy stored in glucose molecules. Chlorophyll inside chloroplasts
absorbs sunlight most strongly in the blue and red regions of the spectrum.

Light Dependent Reactions
During the light dependent reactions, water molecules are split and oxygen
is released as a by-product. The energy captured produces ATP and NADPH,
which carry chemical energy to the next stage of photosynthesis.

Calvin Cycle
The Calvin cycle uses ATP and NADPH to fix carbon dioxide into organic
sugars inside the stroma. Enzymes such as rubisco catalyse the fixation
reactions that build glucose from carbon dioxide and water."""


def make_pdf_bytes() -> bytes:
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        figure = plt.figure(figsize=(8.27, 11.69))
        figure.text(0.07, 0.95, SOURCE_TEXT, va="top", fontsize=10,
                    family="monospace", wrap=True)
        plt.axis("off")
        pdf.savefig(figure)
        plt.close(figure)
    return buffer.getvalue()


def make_pptx_bytes() -> bytes:
    presentation = Presentation()
    layout = presentation.slide_layouts[1]  # title + content
    for title, bullets in [
        ("Introduction to Photosynthesis",
         ["Photosynthesis converts sunlight into chemical energy in glucose.",
          "Chlorophyll absorbs sunlight inside chloroplasts."]),
        ("Calvin Cycle",
         ["The Calvin cycle fixes carbon dioxide into organic sugars.",
          "Rubisco catalyses carbon fixation reactions in the stroma."]),
    ]:
        slide = presentation.slides.add_slide(layout)
        slide.shapes.title.text = title
        frame = slide.placeholders[1].text_frame
        frame.text = bullets[0]
        for bullet in bullets[1:]:
            frame.add_paragraph().text = bullet
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


class TestTopicPackage(unittest.TestCase):
    def test_topic_package_completeness(self):
        package = generate_package(topic="Linear Regression", mode="Student")
        for key in ["title", "objectives", "notes", "slides",
                    "teaching_script", "diagram", "quiz", "exercises",
                    "source_note", "key_terms"]:
            self.assertIn(key, package)
        self.assertEqual(package["title"], "Linear Regression")
        self.assertTrue(package["notes"]["sections"])
        self.assertTrue(package["slides"])
        self.assertTrue(package["teaching_script"])
        self.assertTrue(package["diagram"]["nodes"])
        self.assertTrue(package["diagram"]["edges"])
        self.assertTrue(package["quiz"])
        self.assertTrue(package["exercises"])
        self.assertIn("built-in offline", package["source_note"])
        for question in package["quiz"]:
            self.assertIn(question["correct_answer"], question["options"])
            self.assertTrue(question["explanation"])

    def test_teacher_mode_and_quiz_scoring(self):
        package = generate_package(topic="Microorganisms", mode="Teacher")
        self.assertEqual(package["mode"], "Teacher")
        answers = [q["correct_answer"] for q in package["quiz"]]
        result = score_quiz(package["quiz"], answers)
        self.assertEqual(result["score"], result["total"])
        self.assertEqual(result["percentage"], 100.0)

    def test_no_input_raises(self):
        with self.assertRaises(ValueError):
            generate_package()
        with self.assertRaises(ValueError):
            generate_package(topic="X", mode="Admin")


class TestUploadPackages(unittest.TestCase):
    def test_pdf_extraction_and_package(self):
        result = extract_pdf(make_pdf_bytes())
        self.assertIn("Photosynthesis", result["text"])
        self.assertEqual(result["page_count"], 1)
        package = generate_package(source_text=result["text"],
                                   source_name="photosynthesis.pdf")
        self.assertTrue(package["notes"]["sections"])
        self.assertTrue(any(s["source"] == "source"
                            for s in package["notes"]["sections"]))
        self.assertIn("uploaded material", package["source_note"])

    def test_source_text_package_quiz_from_source(self):
        package = generate_package(topic="Photosynthesis",
                                   source_text=SOURCE_TEXT,
                                   source_name="notes.txt")
        self.assertTrue(any(q["source"] == "source" for q in package["quiz"]))

    def test_pptx_extraction_and_package(self):
        result = extract_pptx(make_pptx_bytes())
        self.assertEqual(result["slide_count"], 2)
        self.assertIn("Calvin Cycle", result["headings"])
        package = generate_package(source_text=result["text"],
                                   source_name="lecture.pptx")
        headings = [s["heading"] for s in package["notes"]["sections"]]
        self.assertTrue(any("Calvin" in h for h in headings))

    def test_invalid_and_empty_uploads(self):
        for bad in [b"", b"not a pdf at all", None]:
            with self.assertRaises(ValueError):
                extract_pdf(bad)
        for bad in [b"", b"not a pptx", None]:
            with self.assertRaises(ValueError):
                extract_pptx(bad)


class TestExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = generate_package(topic="Photosynthesis",
                                       source_text=SOURCE_TEXT,
                                       source_name="notes.txt")

    def test_docx_exports_reopenable(self):
        for exporter in [export_notes_docx, export_script_docx,
                         export_quiz_exercises_docx]:
            data = exporter(self.package)
            self.assertGreater(len(data), 1000)
            document = Document(io.BytesIO(data))
            self.assertTrue(document.paragraphs)
            self.assertIn("Photosynthesis",
                          "\n".join(p.text for p in document.paragraphs))

    def test_pptx_export_reopenable(self):
        data = export_slides_pptx(self.package)
        self.assertGreater(len(data), 1000)
        presentation = Presentation(io.BytesIO(data))
        self.assertEqual(len(presentation.slides), len(self.package["slides"]) + 3)  # + diagram, quiz, next steps
        notes = presentation.slides[0].notes_slide.notes_text_frame.text
        self.assertTrue(notes.strip())

    def test_pdf_export_reopenable(self):
        data = export_notes_pdf(self.package)
        self.assertTrue(data.startswith(b"%PDF"))
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("Photosynthesis", text)

    def test_diagram_png(self):
        png = render_diagram_png(self.package["diagram"])
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertGreater(len(png), 1000)


if __name__ == "__main__":
    unittest.main()
