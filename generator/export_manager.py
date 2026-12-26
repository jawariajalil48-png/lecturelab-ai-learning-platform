"""Downloadable exports for a learning package. All functions return bytes,
ready for Streamlit's st.download_button(data=..., file_name=...).

    export_notes_docx(package)            -> .docx bytes
    export_script_docx(package)           -> .docx bytes
    export_quiz_exercises_docx(package)   -> .docx bytes (with answer key)
    export_slides_pptx(package)           -> .pptx bytes (with speaker notes)
    export_notes_pdf(package)             -> .pdf bytes (real text PDF)

No reportlab is installed, so the PDF is built with matplotlib's PdfPages
text pages - a genuine, readable, text-based PDF.
"""

import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from docx import Document
from pptx import Presentation
from pptx.util import Inches, Pt


def _docx_bytes(document: Document) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export_notes_docx(package: dict) -> bytes:
    """Study notes as a Word document."""
    notes = package["notes"]
    document = Document()
    document.add_heading(notes["title"], level=0)
    document.add_paragraph(package["source_note"])
    document.add_heading("Learning Objectives", level=1)
    for objective in notes["objectives"]:
        document.add_paragraph(objective, style="List Bullet")
    for section in notes["sections"]:
        document.add_heading(section["heading"], level=1)
        document.add_paragraph(f"[{section.get('source', 'supplementary')}]")
        document.add_paragraph(section["body"])
        document.add_heading("Key Points", level=2)
        for point in section.get("key_points", []):
            document.add_paragraph(point, style="List Bullet")
    document.add_heading("Revision Summary", level=1)
    for line in notes["revision_summary"]:
        document.add_paragraph(line, style="List Bullet")
    return _docx_bytes(document)


def export_script_docx(package: dict) -> bytes:
    """Teaching script as a Word document."""
    document = Document()
    document.add_heading(f"Teaching Script - {package['title']}", level=0)
    document.add_paragraph(package["source_note"])
    for item in package["teaching_script"]:
        document.add_heading(item["heading"], level=1)
        document.add_paragraph(item["script"])
        document.add_paragraph(f"Question for students: "
                               f"{item['question_for_students']}")
        document.add_paragraph(f"Classroom activity: {item['activity']}")
        if item.get("board_work"):
            document.add_paragraph(f"Board work: {item['board_work']}")
        if item.get("homework"):
            document.add_paragraph(f"Homework: {item['homework']}")
    return _docx_bytes(document)


def export_quiz_exercises_docx(package: dict) -> bytes:
    """Quiz (with answer key) and exercises as a Word document."""
    document = Document()
    document.add_heading(f"Quiz and Exercises - {package['title']}", level=0)
    document.add_paragraph(package["source_note"])
    document.add_heading("Multiple-Choice Quiz", level=1)
    for number, question in enumerate(package["quiz"], start=1):
        document.add_paragraph(
            f"Q{number}. [{question.get('source', 'supplementary')}] "
            f"{question['question']}")
        for letter, option in zip("ABCD", question["options"]):
            document.add_paragraph(f"{letter}. {option}", style="List Bullet")
    document.add_heading("Answer Key", level=1)
    for number, question in enumerate(package["quiz"], start=1):
        document.add_paragraph(
            f"Q{number}: {question['correct_answer']} - "
            f"{question['explanation']}")
    document.add_heading("Exercises", level=1)
    for exercise in package["exercises"]:
        document.add_paragraph(f"[{exercise['type']}] {exercise['question']}")
        document.add_paragraph(f"Marking guidance: {exercise['guidance']}")
    return _docx_bytes(document)


def export_slides_pptx(package: dict) -> bytes:
    """Themed, classroom-ready PowerPoint (16:9, colours/diagram/flowchart).

    Title slide with shapes, objectives, content slides with rotating
    section accent colours and bullet panels, a flowchart slide built
    from the how-it-works steps (boxes + arrows), embedded labelled
    diagram slide, worked example, summary, quiz/activity and
    next-steps slides. Speaker notes carry the teaching script.
    No plain white slides; fully offline.
    """
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

    NAVY = RGBColor(0x17, 0x36, 0x5D)
    NAVY2 = RGBColor(0x1E, 0x45, 0x74)
    TEAL = RGBColor(0x0F, 0x76, 0x6E)
    GOLD = RGBColor(0xF6, 0xC4, 0x53)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    LIGHT = RGBColor(0xD9, 0xE2, 0xEC)
    ACCENTS = [TEAL, RGBColor(0xC0, 0x39, 0x2B), RGBColor(0x6C, 0x34, 0x8E),
               RGBColor(0xB7, 0x79, 0x00), RGBColor(0x1E, 0x7A, 0x34),
               RGBColor(0x1D, 0x5F, 0xA8), RGBColor(0xA8, 0x2A, 0x6B)]
    ICONS = {"objectives": "◎", "key terms": "⚿", "how it works": "⚙",
             "formula": "∑", "worked example": "✎", "mistakes": "⚠",
             "summary": "★", "quiz": "?", "next": "➜", "diagram": "⬡",
             "flowchart": "⇶"}
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    blank = presentation.slide_layouts[6]
    W, H = 13.333, 7.5
    script = package.get("teaching_script", [])

    def bg(slide, colour=NAVY):
        fill = slide.background.fill
        fill.solid(); fill.fore_color.rgb = colour

    def shape(slide, kind, left, top, width, height, colour, line=None):
        s = slide.shapes.add_shape(kind, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
        s.fill.solid(); s.fill.fore_color.rgb = colour
        if line is None:
            s.line.fill.background()
        else:
            s.line.color.rgb = line; s.line.width = Pt(1.5)
        s.shadow.inherit = False
        return s

    def rect(slide, left, top, width, height, colour):
        return shape(slide, MSO_SHAPE.RECTANGLE, left, top, width, height,
                     colour)

    def text(slide, left, top, width, height, value, size=24, colour=WHITE,
             bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                       Inches(width), Inches(height))
        frame = box.text_frame; frame.word_wrap = True
        frame.vertical_anchor = anchor
        frame.margin_left = frame.margin_right = Inches(0.05)
        frame.margin_top = frame.margin_bottom = Inches(0.02)
        para = frame.paragraphs[0]; para.text = value; para.alignment = align
        para.font.size = Pt(size); para.font.bold = bold
        para.font.color.rgb = colour; para.font.name = "Calibri"
        return box

    def icon_for(title):
        low = title.lower()
        for key, glyph in ICONS.items():
            if key in low:
                return glyph
        return "●"

    def header(slide, title, number, accent):
        bg(slide)
        # decorative corner circles
        shape(slide, MSO_SHAPE.OVAL, 12.15, -0.75, 1.9, 1.9, accent)
        shape(slide, MSO_SHAPE.OVAL, 12.55, -0.45, 1.15, 1.15, GOLD)
        rect(slide, 0, 0, W, 1.15, accent)
        rect(slide, 0, 1.15, W, 0.07, GOLD)
        rect(slide, 0, 1.22, 0.16, H - 1.22, accent)
        text(slide, 0.45, 0.18, 0.85, 0.85, icon_for(title), size=36,
             colour=GOLD, bold=True, align=PP_ALIGN.CENTER)
        text(slide, 1.35, 0.22, 9.6, 0.8, title,
             size=32 if len(title) <= 42 else 25, bold=True)
        text(slide, 11.15, 0.3, 0.8, 0.6, str(number), size=20,
             colour=WHITE, bold=True, align=PP_ALIGN.RIGHT)
        text(slide, 0.55, 7.05, 9, 0.35, f"LectureLab · {package['title']}",
             size=12, colour=LIGHT)

    def bullet_panels(slide, items, accent):
        items = [str(i) for i in items][:6]
        top, avail = 1.55, 5.3
        gap = 0.14
        panel_h = (avail - gap * (len(items) - 1)) / max(len(items), 1)
        for i, item in enumerate(items):
            y = top + i * (panel_h + gap)
            panel = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.65, y,
                          12.05, panel_h, NAVY2)
            panel.adjustments[0] = 0.08
            shape(slide, MSO_SHAPE.OVAL, 0.92, y + panel_h / 2 - 0.17,
                  0.34, 0.34, accent if i % 2 == 0 else GOLD)
            size = 20 if len(item) <= 110 else (17 if len(item) <= 170 else 15)
            text(slide, 1.55, y + 0.06, 10.9, panel_h - 0.12, item,
                 size=size, anchor=MSO_ANCHOR.MIDDLE)

    def notes_for(index, fallback):
        parts = [fallback or ""]
        if index < len(script):
            item = script[index]
            parts.append(f"Teaching script — {item.get('heading', '')}: "
                         f"{item.get('script', '')}")
            if item.get("question_for_students"):
                parts.append("Ask: " + item["question_for_students"])
            if item.get("activity"):
                parts.append("Activity: " + item["activity"])
            if item.get("board_work"):
                parts.append("Board work: " + item["board_work"])
            if item.get("homework"):
                parts.append("Homework: " + item["homework"])
        return "\n\n".join(p for p in parts if p)

    slides_data = package["slides"]
    # 1. Title slide — shapes, colour blocks, subject pill
    slide = presentation.slides.add_slide(blank); bg(slide)
    shape(slide, MSO_SHAPE.OVAL, 9.6, -1.7, 5.2, 5.2, TEAL)
    shape(slide, MSO_SHAPE.OVAL, 10.7, -0.9, 3.4, 3.4, GOLD)
    shape(slide, MSO_SHAPE.OVAL, -1.1, 4.9, 3.6, 3.6, ACCENTS[2])
    rect(slide, 0, 5.55, W, 1.95, TEAL); rect(slide, 0, 5.45, W, 0.1, GOLD)
    text(slide, 0.8, 0.65, 11.7, 0.6, "🎓  LECTURELAB · OFFLINE LECTURE LIBRARY",
         size=18, colour=GOLD, bold=True)
    text(slide, 0.8, 1.55, 10.6, 2.2, package["title"], size=54, bold=True)
    pill = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 0.8, 3.85, 7.4, 0.72,
                 GOLD)
    pill.adjustments[0] = 0.5
    text(slide, 1.0, 3.97, 7.0, 0.55,
         f"{package.get('subject', '')}  ·  {package.get('mode', '')} mode",
         size=22, colour=NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(slide, 0.8, 6.05, 11.7, 0.8,
         "From learning material to a complete learning experience.",
         size=22, colour=WHITE)
    if slides_data:
        slide.notes_slide.notes_text_frame.text = notes_for(
            0, slides_data[0]["speaker_notes"])
    number = 1

    def flowchart_slide(steps, accent):
        nonlocal number
        steps = [s.strip() for s in steps if s.strip()][:6]
        if len(steps) < 3:
            return
        number += 1
        slide = presentation.slides.add_slide(blank)
        header(slide, "Flowchart — How It Works", number, accent)
        cols = 3
        box_w, box_h = 3.72, 1.95
        x0, y_top, y_bot = 0.62, 1.75, 4.55
        xs = [x0 + i * (box_w + 0.45) for i in range(cols)]
        positions = []
        for i in range(len(steps)):
            row, col = divmod(i, cols)
            if row == 1:
                col = cols - 1 - col  # snake back right-to-left
            positions.append((xs[col], y_top if row == 0 else y_bot))
        for i, (step, (x, y)) in enumerate(zip(steps, positions)):
            colour = ACCENTS[i % len(ACCENTS)]
            box = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y,
                        box_w, box_h, colour)
            box.adjustments[0] = 0.07
            shape(slide, MSO_SHAPE.OVAL, x + 0.14, y + 0.12, 0.46, 0.46,
                  WHITE)
            text(slide, x + 0.14, y + 0.17, 0.46, 0.4, str(i + 1),
                 size=18, colour=NAVY, bold=True, align=PP_ALIGN.CENTER)
            size = 15 if len(step) <= 95 else 13
            text(slide, x + 0.22, y + 0.66, box_w - 0.44, box_h - 0.78,
                 step, size=size, anchor=MSO_ANCHOR.TOP)
            if i < len(steps) - 1:
                nx, ny = positions[i + 1]
                if ny == y:  # horizontal arrow
                    if nx > x:
                        shape(slide, MSO_SHAPE.RIGHT_ARROW, x + box_w + 0.04,
                              y + box_h / 2 - 0.16, 0.37, 0.32, GOLD)
                    else:
                        shape(slide, MSO_SHAPE.LEFT_ARROW, nx + box_w + 0.04,
                              y + box_h / 2 - 0.16, 0.37, 0.32, GOLD)
                else:  # down arrow at the turn
                    shape(slide, MSO_SHAPE.DOWN_ARROW, x + box_w / 2 - 0.16,
                          y + box_h + 0.08, 0.32, 0.62, GOLD)
        slide.notes_slide.notes_text_frame.text = (
            "Flowchart: walk the class through each numbered step in order; "
            "ask what happens next before moving to the next box.")

    # 2.. content slides (skip the plain title data slide)
    for idx, slide_data in enumerate(slides_data[1:], start=1):
        number += 1
        accent = ACCENTS[(idx - 1) % len(ACCENTS)]
        slide = presentation.slides.add_slide(blank)
        header(slide, slide_data["title"], number, accent)
        bullet_panels(slide, slide_data["bullets"], accent)
        slide.notes_slide.notes_text_frame.text = notes_for(
            idx, slide_data["speaker_notes"])
        if "how it works" in slide_data["title"].lower():
            flowchart_slide(slide_data["bullets"],
                            ACCENTS[idx % len(ACCENTS)])
    # Diagram slide with embedded generated diagram
    try:
        from generator.diagrams import render_diagram_png
        png = render_diagram_png(package["diagram"])
        number += 1
        slide = presentation.slides.add_slide(blank)
        header(slide, "Diagram — see the whole idea", number, TEAL)
        frame = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 1.3, 1.42,
                      10.73, 5.5, WHITE)
        frame.adjustments[0] = 0.03
        slide.shapes.add_picture(io.BytesIO(png), Inches(1.45), Inches(1.52),
                                 width=Inches(10.43), height=Inches(5.3))
        slide.notes_slide.notes_text_frame.text = (
            "Walk through the diagram left to right; ask students to label "
            "each part before revealing the explanation.")
    except Exception:
        pass
    # Quiz / activity slide
    number += 1
    slide = presentation.slides.add_slide(blank)
    header(slide, "Quiz and Class Activity", number, ACCENTS[6])
    quiz_items = [q["question"] for q in package.get("quiz", [])[:4]]
    bullet_panels(slide, quiz_items +
                  ["Discuss answers in pairs before checking."], ACCENTS[6])
    slide.notes_slide.notes_text_frame.text = \
        "Answers are in the teacher answer key."
    # References / next steps
    number += 1
    slide = presentation.slides.add_slide(blank)
    header(slide, "Next Steps", number, ACCENTS[4])
    bullet_panels(slide, [
        "Complete the exercises and check the model answers.",
        "Revise from the study notes, flowchart and diagram.",
        "Next lesson: bring one question from today's topic.",
        "Content: LectureLab built-in offline library / uploaded material.",
    ], ACCENTS[4])
    buffer = io.BytesIO(); presentation.save(buffer)
    return buffer.getvalue()


def _pdf_text_pages(lines: list[str], lines_per_page: int = 42) -> bytes:
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for start in range(0, max(len(lines), 1), lines_per_page):
            page_lines = lines[start:start + lines_per_page]
            figure = plt.figure(figsize=(8.27, 11.69))  # A4
            figure.text(0.07, 0.95, "\n".join(page_lines), va="top",
                        ha="left", fontsize=10, family="monospace")
            plt.axis("off")
            pdf.savefig(figure)
            plt.close(figure)
    return buffer.getvalue()


def export_notes_pdf(package: dict) -> bytes:
    """Study notes as a readable text PDF."""
    notes = package["notes"]
    lines = [notes["title"], ""]
    lines += textwrap.wrap(package["source_note"], width=88) + [""]
    lines.append("LEARNING OBJECTIVES")
    for objective in notes["objectives"]:
        lines += textwrap.wrap(f"- {objective}", width=88)
    lines.append("")
    for section in notes["sections"]:
        lines.append(section["heading"].upper())
        lines += textwrap.wrap(section["body"], width=88)
        lines.append("Key points:")
        for point in section.get("key_points", []):
            lines += textwrap.wrap(f"- {point}", width=88)
        lines.append("")
    lines.append("REVISION SUMMARY")
    for line in notes["revision_summary"]:
        lines += textwrap.wrap(f"- {line}", width=88)
    return _pdf_text_pages(lines)
