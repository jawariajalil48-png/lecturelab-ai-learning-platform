"""Generate a complete LectureLab learning package with real content.

Two routes, both fully offline (no API key, no internet):
1. Topic route: the topic is matched (aliases + fuzzy) to a built-in
   multi-subject knowledge pack (AI/CS, Biology, Chemistry, Physics,
   Mathematics) containing real teaching content: definition, intuition,
   key terms, how-it-works steps, formula, worked example, common
   mistakes, summary, quiz with answers, exercises with model answers,
   slides and a timed teacher script. Unknown topics raise ValueError
   listing supported topics by subject — no scaffold filler is produced.
2. Upload route (any subject): sections, key points and cloze quiz
   questions are built from the extracted PDF/PPTX text and labelled
   "source". If the topic also matches a knowledge pack, real pack
   sections are added and labelled "supplementary".

Arbitrary-topic generation without an upload would require an AI API;
that is future work, not a current claim.

Returned dict keys: title, subject, mode, difficulty, objectives, notes,
slides, teaching_script, diagram, quiz, exercises, source_note,
key_terms, tab_order (Student: notes first; Teacher: slides/script first).
"""

from generator import diagrams
from generator import notes as notes_module
from generator import quizzes
from generator.knowledge_packs import match_topic, supported_topics_message
from generator.pdf_processor import detect_headings

from generator.export_manager import (  # noqa: E402,F401
    export_notes_docx,
    export_notes_pdf,
    export_quiz_exercises_docx,
    export_script_docx,
    export_slides_pptx,
)

DIFFICULTIES = ("Beginner", "Intermediate", "Advanced")
QUIZ_COUNTS = {"Beginner": 3, "Intermediate": 5, "Advanced": 8}
STUDENT_TABS = ["Study Notes", "Slides", "Teaching Script", "Diagram",
                "Quiz", "Exercises"]
TEACHER_TABS = ["Slides", "Teaching Script", "Study Notes", "Diagram",
                "Quiz", "Exercises"]


def _sentences(text):
    import re
    cleaned = re.sub(r"\s+", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def _key_points(body, limit=4):
    points = []
    for sentence in _sentences(body):
        if len(sentence) < 25:
            continue
        points.append(sentence if len(sentence) <= 320
                      else sentence[:317] + "...")
        if len(points) >= limit:
            break
    return points or [body.strip()[:160]]


def _sections_from_source(source_text):
    headings = detect_headings(source_text)
    sections = []
    if headings:
        current_heading, current_lines = None, []
        heading_set = set(headings)
        for line in source_text.splitlines():
            stripped = line.strip()
            if stripped in heading_set:
                if current_heading is not None:
                    sections.append((current_heading, "\n".join(current_lines)))
                elif current_lines and "\n".join(current_lines).strip():
                    sections.append(("Introduction", "\n".join(current_lines)))
                current_heading, current_lines = stripped, []
            else:
                current_lines.append(line)
        if current_heading is not None:
            sections.append((current_heading, "\n".join(current_lines)))
        sections = [(h, b.strip()) for h, b in sections if len(b.strip()) >= 20]
    if not sections:
        import re
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", source_text)
                      if len(p.strip()) >= 20] or [source_text.strip()]
        chunk = max(1, -(-len(paragraphs) // 6))
        for index in range(0, len(paragraphs), chunk):
            body = "\n\n".join(paragraphs[index:index + chunk])
            sections.append((f"Section {len(sections) + 1}", body))
    return [{"heading": h, "body": b, "key_points": _key_points(b),
             "source": "source"} for h, b in sections[:8]]


def _sections_from_pack(pack, source_label="knowledge pack"):
    terms_body = "\n".join(f"• {term}: {definition}"
                           for term, definition in pack["terms"])
    steps_body = "\n".join(f"{i}. {step}"
                           for i, step in enumerate(pack["steps"], 1))
    return [
        {"heading": "Definition and Intuition",
         "body": pack["definition"] + "\n\n" + pack["intuition"],
         "key_points": [pack["definition"]], "source": source_label},
        {"heading": "Key Terms", "body": terms_body,
         "key_points": [f"{t}: {d}" for t, d in pack["terms"][:4]],
         "source": source_label},
        {"heading": "How It Works — Step by Step", "body": steps_body,
         "key_points": pack["steps"][:4], "source": source_label},
        {"heading": "Formula / Key Relationship", "body": pack["formula"],
         "key_points": [pack["formula"]], "source": source_label},
        {"heading": f"Worked Example: {pack['example_title']}",
         "body": pack["example"], "key_points": _key_points(pack["example"]),
         "source": source_label},
        {"heading": "Common Mistakes",
         "body": "\n".join(f"• {m}" for m in pack["mistakes"]),
         "key_points": pack["mistakes"][:3], "source": source_label},
        {"heading": "Summary",
         "body": "\n".join(f"• {s}" for s in pack["summary"]),
         "key_points": pack["summary"], "source": source_label},
    ]


def _objectives(title, mode, difficulty):
    verb = "Teach learners to" if mode == "Teacher" else "Be able to"
    return [f"{verb} define {title} and explain the intuition behind it ({difficulty} level).",
            f"{verb} use the key terms and formula/relationship correctly.",
            f"{verb} work through the example and avoid the common mistakes.",
            f"{verb} apply {title} in the quiz and exercises."]


def _slides_from_pack(pack, objectives, mode):
    slides = [
        {"title": pack["name"],
         "bullets": [pack["definition"],
                     f"Subject: {pack['subject']} · LectureLab offline lecture library"],
         "speaker_notes": "Hook: " + pack["intuition"]},
        {"title": "Learning Objectives", "bullets": objectives,
         "speaker_notes": "Share these as the checklist for the lesson."},
        {"title": "Key Terms",
         "bullets": [f"{t}: {d}" for t, d in pack["terms"][:6]],
         "speaker_notes": "Introduce terms as they appear; students copy definitions."},
        {"title": "How It Works", "bullets": pack["steps"],
         "speaker_notes": "Walk through each step slowly; ask for predictions before revealing the next."},
        {"title": "Formula / Key Relationship", "bullets": [pack["formula"]],
         "speaker_notes": "Explain every symbol; point at the diagram next."},
        {"title": f"Worked Example: {pack['example_title']}",
         "bullets": _key_points(pack["example"], limit=5),
         "speaker_notes": pack["example"]},
        {"title": "Common Mistakes to Avoid", "bullets": pack["mistakes"],
         "speaker_notes": "Ask students which mistake they have made before; normalise errors."},
        {"title": "Summary and Practice", "bullets": pack["summary"] +
         ["Now attempt the quiz, then one exercise."],
         "speaker_notes": "Recap against objectives, then set quiz/exercises."},
    ]
    return slides


def _slides_from_sections(title, objectives, sections):
    slides = [{"title": title,
               "bullets": ["LectureLab learning package from your uploaded material."],
               "speaker_notes": f"Introduce {title} and the objectives."},
              {"title": "Learning Objectives", "bullets": objectives,
               "speaker_notes": "Checklist for the session."}]
    for section in sections:
        slides.append({"title": section["heading"],
                       "bullets": (section.get("key_points") or [section["body"][:140]])[:5],
                       "speaker_notes": section["body"][:600]})
    slides.append({"title": "Conclusion and Revision",
                   "bullets": ["Revisit the objectives.",
                               "Attempt the quiz without looking at the notes.",
                               "Complete one exercise and check the model answer."],
                   "speaker_notes": "Summarise and set follow-up work."})
    return slides


def _script_from_pack(pack, objectives):
    return [
        {"heading": "0–5 min · Hook and Definition",
         "script": f"Say: \"{pack['intuition']}\" Then give the definition: {pack['definition']}",
         "question_for_students": f"Where have you seen {pack['name']} in real life?",
         "activity": "Take two examples from the class and link them to the definition.",
         "board_work": f"Write the title '{pack['name']}' and the one-line definition on the board; underline the key terms.",
         "homework": "Read the study notes definition section before next class."},
        {"heading": "5–15 min · Key Terms and How It Works",
         "script": "Teach the steps in order: " + " ".join(
             f"({i}) {s}" for i, s in enumerate(pack["steps"], 1)),
         "question_for_students": "Which step is least clear so far, and why?",
         "activity": "Students label the diagram / annotate key terms in pairs.",
         "board_work": "Number the how-it-works steps on the board as you teach them; leave them visible all lesson.",
         "homework": "Copy the key-terms table into notebooks with one example each."},
        {"heading": "15–25 min · Formula and Worked Example",
         "script": f"Write the relationship: {pack['formula']} Then work the example aloud: {pack['example']}",
         "question_for_students": "What changes if one value in the example doubles?",
         "activity": "Students redo the example with changed numbers; compare answers.",
         "board_work": f"Write {pack['formula']} large on the board; work the example step by step beside it, boxing the final answer.",
         "homework": "Complete Exercise 1 and check against the model answer."},
        {"heading": "25–35 min · Common Mistakes",
         "script": "Warn against: " + " ".join(pack["mistakes"]),
         "question_for_students": "Which of these mistakes is easiest to make?",
         "activity": "Spot-the-mistake: show a wrong answer and let students correct it.",
         "board_work": "Two-column board: 'Mistake' vs 'Correct thinking' — fill it in with the class.",
         "homework": "Write one common mistake and its correction in your own words."},
        {"heading": "35–45 min · Summary, Quiz and Exercises",
         "script": "Summarise: " + " ".join(pack["summary"]) +
                   " Then run the quiz and set exercises with model answers for self-checking.",
         "question_for_students": "Which objective can you now explain without notes?",
         "activity": "Exit ticket: one thing learned, one question remaining.",
         "board_work": "Tick off each learning objective on the board as the class confirms it.",
         "homework": "Finish the remaining exercises; bring one question to the next lesson."},
    ]


def _script_from_sections(title, objectives, sections):
    script = [{"heading": "Introduction",
               "script": f"Welcome. Today: {title}. Objectives: " + "; ".join(objectives),
               "question_for_students": f"What do you already know about {title}?",
               "activity": "Collect two or three starting ideas."}]
    for section in sections:
        script.append({"heading": section["heading"], "script": section["body"],
                       "question_for_students": f"What is the main idea of '{section['heading']}'?",
                       "activity": "Write one key point, compare with a partner."})
    script.append({"heading": "Conclusion",
                   "script": "Revisit objectives; direct learners to quiz and exercises.",
                   "question_for_students": "Which objective still feels unclear?",
                   "activity": "Exit ticket."})
    return script


def generate_package(topic=None, source_text=None, source_name=None,
                     mode="Student", difficulty="Intermediate"):
    if mode not in ("Student", "Teacher"):
        raise ValueError("mode must be 'Student' or 'Teacher'.")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"difficulty must be one of {DIFFICULTIES}.")
    topic = (topic or "").strip()
    source_text = (source_text or "").strip()
    if not topic and not source_text:
        raise ValueError("Enter a topic or upload a PDF/PowerPoint file first. "
                         + supported_topics_message())

    pack = match_topic(topic) if topic else None
    quiz_count = QUIZ_COUNTS[difficulty]

    if source_text:
        sections = _sections_from_source(source_text)
        title = topic or (source_name.rsplit(".", 1)[0].replace("_", " ")
                          if source_name else sections[0]["heading"])
        if pack is None:
            pack = match_topic(title) or match_topic(
                " ".join(s["heading"] for s in sections))
        quiz = quizzes.build_quiz(title, [], sections, source_text,
                                  count=quiz_count)
        # Replace any filler template questions with real pack questions.
        quiz = [q for q in quiz if q.get("source") == "source"]
        if pack is not None and len(quiz) < quiz_count:
            quiz += pack["quiz"][:quiz_count - len(quiz)]
            sections = sections + _sections_from_pack(pack, "supplementary")
        exercises = []
        if pack is not None:
            exercises = [dict(e, difficulty=difficulty)
                         for e in pack["exercises"]]
        if not exercises:
            exercises = [{
                "type": "Conceptual",
                "question": f"Explain '{s['heading']}' from the uploaded material in your own words.",
                "guidance": "Model answer points: " + "; ".join(s.get("key_points", [])[:3]),
                "answer": "; ".join(s.get("key_points", [])[:3]),
                "source": "source", "difficulty": difficulty}
                for s in sections[:3]]
        source_note = (
            "Built from your uploaded material"
            + (f" ({source_name})" if source_name else "")
            + ": sections and quiz questions labelled 'source' come from the "
              "file itself."
            + (f" Supplementary sections/quiz/exercises come from the "
               f"built-in {pack['name']} knowledge pack."
               if pack else " Upload works for any subject."))
        objectives = _objectives(title, mode, difficulty)
        slides = _slides_from_sections(title, objectives, sections)
        script = _script_from_sections(title, objectives, sections)
        diagram_type = pack["diagram"] if pack else "concept_map"
        subject = pack["subject"] if pack else "Uploaded material"
        key_terms = ([t for t, _ in pack["terms"]] if pack
                     else quizzes.key_terms(source_text))
    else:
        if pack is None:
            raise ValueError(
                f"'{topic}' is not in the built-in library yet. "
                + supported_topics_message())
        title = pack["name"]
        subject = pack["subject"]
        sections = _sections_from_pack(pack)
        objectives = _objectives(title, mode, difficulty)
        slides = _slides_from_pack(pack, objectives, mode)
        script = _script_from_pack(pack, objectives)
        quiz = [dict(q) for q in pack["quiz"][:quiz_count]]
        exercises = [dict(e, difficulty=difficulty) for e in pack["exercises"]]
        diagram_type = pack["diagram"]
        key_terms = [t for t, _ in pack["terms"]]
        source_note = (
            f"Real teaching content from LectureLab's built-in offline "
            f"{subject} library ({title} knowledge pack) — definition, "
            "worked example, diagram, quiz and exercises included. "
            "No internet or API key used.")

    return {
        "title": title, "subject": subject, "mode": mode,
        "difficulty": difficulty, "objectives": objectives,
        "notes": notes_module.build_notes(title, objectives, sections, mode),
        "slides": slides, "teaching_script": script,
        "diagram": diagrams.build_diagram(title, sections, diagram_type),
        "quiz": quiz, "exercises": exercises,
        "source_note": source_note, "key_terms": key_terms,
        "tab_order": TEACHER_TABS if mode == "Teacher" else STUDENT_TABS,
    }
