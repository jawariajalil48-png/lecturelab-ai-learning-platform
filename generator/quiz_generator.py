"""Teacher-only Quiz Generator: MCQ / Objective / Subjective papers.

Questions are built from the topic's knowledge pack (all multi-subject
packs): MCQs from the pack quiz, objective items (true/false from common
mistakes and summary, fill-in-the-blank from key terms, short answer from
terms/exercises) and subjective descriptive questions with marking
schemes (key points + mark allocation). Every question is tagged with a
CLO and Bloom level. Students never see this generator; they only get
the Practice Quiz in the Lecture Generator page.
"""

import io
import textwrap

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"]
CLOS = {
    "CLO1": "Remember and understand core concepts and terminology",
    "CLO2": "Apply concepts and formulas to problems and examples",
    "CLO3": "Analyse, evaluate and justify with evidence",
}
_CLO_BLOOM = {"CLO1": ["Remember", "Understand"],
              "CLO2": ["Apply"],
              "CLO3": ["Analyse", "Evaluate", "Create"]}
QUESTION_TYPES = ["MCQ", "Objective", "Subjective"]


def _tag(bloom):
    for clo, levels in _CLO_BLOOM.items():
        if bloom in levels:
            return clo
    return "CLO1"


def question_bank(pack):
    """All generatable questions for a pack, tagged CLO + Bloom."""
    bank = []
    bloom_by_diff = {"Easy": "Remember", "Medium": "Understand", "Hard": "Apply"}
    for q in pack["quiz"]:
        bloom = bloom_by_diff.get(q.get("difficulty", "Easy"), "Understand")
        bank.append({"type": "MCQ", "subtype": "Multiple choice",
                     "question": q["question"], "options": q["options"],
                     "answer": q["correct_answer"],
                     "marking": [q["explanation"]], "bloom": bloom,
                     "clo": _tag(bloom)})
    for statement in pack["summary"]:
        bank.append({"type": "Objective", "subtype": "True/False",
                     "question": f"True or False: {statement}",
                     "options": ["True", "False"], "answer": "True",
                     "marking": ["Statement is correct as written."],
                     "bloom": "Remember", "clo": "CLO1"})
    for mistake in pack["mistakes"]:
        bank.append({"type": "Objective", "subtype": "True/False",
                     "question": f"True or False: {mistake}",
                     "options": ["True", "False"], "answer": "False",
                     "marking": ["This is a common mistake; the statement is false."],
                     "bloom": "Analyse", "clo": "CLO3"})
    for term, definition in pack["terms"]:
        bank.append({"type": "Objective", "subtype": "Fill in the blank",
                     "question": f"Fill in the blank: __________ — {definition}",
                     "options": [], "answer": term,
                     "marking": [f"Accept '{term}' (exact term)."],
                     "bloom": "Remember", "clo": "CLO1"})
        bank.append({"type": "Objective", "subtype": "Short answer",
                     "question": f"Define '{term}' in one or two sentences.",
                     "options": [], "answer": definition,
                     "marking": [definition], "bloom": "Understand",
                     "clo": "CLO1"})
    # Subjective: descriptive questions with marking schemes.
    bank.append({
        "type": "Subjective", "subtype": "Descriptive",
        "question": f"Explain {pack['name']} in detail: definition, intuition, "
                    "how it works step by step, and one worked example.",
        "options": [], "answer": pack["definition"],
        "marking": [f"Definition: {pack['definition']}",
                    f"Intuition/analogy: {pack['intuition']}",
                    "Steps: " + " ".join(pack["steps"]),
                    f"Worked example: {pack['example']}"],
        "bloom": "Understand", "clo": "CLO1"})
    bank.append({
        "type": "Subjective", "subtype": "Descriptive",
        "question": f"Using the relationship {pack['formula']}, solve a new "
                    f"problem on {pack['name']} and justify each step. "
                    "State assumptions and check your answer.",
        "options": [], "answer": pack["example"],
        "marking": [f"Correct relationship: {pack['formula']}",
                    f"Method mirrors worked example: {pack['example']}",
                    "Units/assumptions stated; answer checked for sense."],
        "bloom": "Apply", "clo": "CLO2"})
    bank.append({
        "type": "Subjective", "subtype": "Descriptive",
        "question": f"Critically discuss common mistakes in {pack['name']} "
                    "and how a student can avoid each one, with examples.",
        "options": [], "answer": " ".join(pack["mistakes"]),
        "marking": list(pack["mistakes"]),
        "bloom": "Evaluate", "clo": "CLO3"})
    for exercise in pack["exercises"]:
        bank.append({"type": "Subjective", "subtype": "Descriptive",
                     "question": exercise["question"], "options": [],
                     "answer": exercise["answer"],
                     "marking": [exercise["answer"]],
                     "bloom": "Apply", "clo": "CLO2"})
    return bank


def generate_quiz_paper(pack, types=("MCQ",), count=5, clo="All",
                        bloom="All", marks_per_question=1,
                        difficulty="Intermediate"):
    """Select questions matching type/CLO/Bloom filters; compute totals."""
    bank = [q for q in question_bank(pack) if q["type"] in types]
    if clo != "All":
        bank = [q for q in bank if q["clo"] == clo]
    if bloom != "All":
        bank = [q for q in bank if q["bloom"] == bloom]
    if difficulty == "Beginner":
        bank.sort(key=lambda q: BLOOM_LEVELS.index(q["bloom"]))
    elif difficulty == "Advanced":
        bank.sort(key=lambda q: -BLOOM_LEVELS.index(q["bloom"]))
    # Round-robin across requested types so mixed papers stay balanced.
    selected, pools = [], {t: [q for q in bank if q["type"] == t] for t in types}
    while len(selected) < count and any(pools.values()):
        for t in types:
            if pools[t] and len(selected) < count:
                selected.append(pools[t].pop(0))
    for q in selected:
        q["marks"] = marks_per_question
    total = sum(q["marks"] for q in selected)
    minutes = max(5, round(total * 1.5))
    return {"title": pack["name"], "subject": pack["subject"],
            "questions": selected, "total_marks": total,
            "time_minutes": minutes, "difficulty": difficulty,
            "instructions": "Attempt all questions. Write clearly. "
                            "Marks for each question are shown in brackets."}


def _paper_lines(paper, with_answers=False):
    lines = [f"QUIZ — {paper['title']}", f"Subject: {paper['subject']}",
             f"Total Marks: {paper['total_marks']}    "
             f"Time Allowed: {paper['time_minutes']} minutes    "
             f"Level: {paper['difficulty']}",
             f"Instructions: {paper['instructions']}", ""]
    for i, q in enumerate(paper["questions"], 1):
        lines.append(f"Q{i}. [{q['type']} · {q['subtype']} · {q['clo']} · "
                     f"Bloom: {q['bloom']}] ({q['marks']} mark"
                     f"{'s' if q['marks'] != 1 else ''})")
        lines += textwrap.wrap(q["question"], 88)
        for letter, option in zip("ABCD", q.get("options") or []):
            lines.append(f"    {letter}. {option}")
        if with_answers:
            lines.append(f"    ANSWER: {q['answer']}")
            lines.append("    Marking scheme:")
            for point in q["marking"]:
                lines += textwrap.wrap(f"      - {point}", 88)
        lines.append("")
    return lines


def export_quiz_docx(paper, with_answers=False):
    from docx import Document
    doc = Document()
    doc.add_heading(("Answer Key — " if with_answers else "Quiz — ")
                    + paper["title"], level=0)
    for line in _paper_lines(paper, with_answers)[1:]:
        doc.add_paragraph(line)
    buf = io.BytesIO(); doc.save(buf); return buf.getvalue()


def export_quiz_pdf(paper, with_answers=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    lines = _paper_lines(paper, with_answers)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for start in range(0, max(len(lines), 1), 42):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.95, "\n".join(lines[start:start + 42]),
                     va="top", ha="left", fontsize=10, family="monospace")
            plt.axis("off"); pdf.savefig(fig); plt.close(fig)
    return buf.getvalue()
