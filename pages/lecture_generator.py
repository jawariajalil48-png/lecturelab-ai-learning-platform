"""Lecture Generator: topic or uploaded PDF/PPTX -> complete learning package."""

import streamlit as st

from agent.journey import (infer_concept, merge_results, results_from_quiz,
                           save_journey_results)
from generator.content_generator import (
    DIFFICULTIES,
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
from generator.knowledge_packs import match_topic, topics_by_subject
from generator.quiz_generator import (
    BLOOM_LEVELS, CLOS, QUESTION_TYPES, export_quiz_docx, export_quiz_pdf,
    generate_quiz_paper,
)
from generator.quizzes import score_quiz
from pages.ui import flow, go_to, section_header


def render(mode: str) -> None:
    section_header(
        "📚", "Lecture Generator",
        "Enter a topic from the built-in multi-subject library (AI/CS, "
        "Biology, Chemistry, Physics, Mathematics), or upload slides/PDF "
        "for any subject. Student mode gives complete study notes first; "
        "Teacher mode gives the full lecture plan, script and slides "
        "first — with examples, diagrams, quiz and exercises. Fully "
        "offline, no API key.",
        "Connected flow · quiz feeds Learning DNA")
    flow(["Topic / upload", "Learning package", "Scored quiz",
          "Learning DNA profile", "Agent + graph recommendation"])

    left, right = st.columns([3, 2])
    with left:
        topic = st.text_input("Lecture topic (optional if uploading)",
                              placeholder="e.g. Linear Regression")
        uploaded = st.file_uploader("Upload PDF or PowerPoint (optional)",
                                    type=["pdf", "pptx"])
    with right:
        difficulty = st.selectbox(
            "Difficulty level", DIFFICULTIES, index=1,
            help="Beginner: 3 quiz questions + guided recall. "
                 "Intermediate: 5 questions. Advanced: 8 questions + "
                 "critical-evaluation challenge.")
        st.caption(f"Audience: **{mode}** (change in the sidebar). "
                   + ("Teacher: lecture plan, script and slides first."
                      if mode == "Teacher" else
                      "Student: complete study notes first."))
        with st.expander("Built-in topics by subject"):
            for subject, names in topics_by_subject().items():
                st.markdown(f"**{subject}:** " + " · ".join(names))
            st.caption("Any other subject/topic: upload your slides or PDF "
                       "and LectureLab builds the package from your material.")

    if st.button("Generate learning package", type="primary"):
        source_text, source_name, source_meta = None, None, ""
        try:
            if uploaded is not None:
                if uploaded.name.lower().endswith(".pdf"):
                    result = extract_pdf(uploaded.getvalue())
                    source_meta = (f"PDF · {result['page_count']} page(s) · "
                                   f"{len(result['headings'])} heading(s) detected")
                else:
                    result = extract_pptx(uploaded.getvalue())
                    source_meta = (f"PowerPoint · {result['slide_count']} slide(s) · "
                                   f"{len(result['headings'])} slide title(s)")
                source_text, source_name = result["text"], uploaded.name
            package = generate_package(
                topic=topic.strip() or None, source_text=source_text,
                source_name=source_name, mode=mode, difficulty=difficulty)
            st.session_state["package"] = package
            st.session_state["package_source_meta"] = source_meta
            st.session_state.pop("quiz_result", None)
        except ValueError as error:
            st.error(str(error))

    package = st.session_state.get("package")
    if not package:
        st.info("Generate a package to see notes, slides, script, diagram, "
                "quiz and exercises here. Try **Linear Regression** or "
                "**Microorganisms**, then submit the quiz to start your journey.")
        return

    st.success(f"Generated: {package['title']} · {package.get('subject', '')} · "
               f"{package['mode']} mode · "
               f"{package.get('difficulty', 'Intermediate')} level")
    if package["mode"] == "Teacher":
        st.info("👩‍🏫 **Teacher mode:** lecture plan first — Slides, then the "
                "timed Teaching Script (what to say/ask, board work, class "
                "activity and homework for every segment), then Study Notes "
                "to share with students.")
    else:
        st.info("🎓 **Student mode:** complete Study Notes first, then "
                "slides, diagram, quiz and exercises for revision.")
    if st.session_state.get("package_source_meta"):
        st.caption("Source: " + st.session_state["package_source_meta"])
    st.caption(package["source_note"])
    if package.get("key_terms"):
        st.markdown("**Key terms:** " + " · ".join(package["key_terms"][:12]))
    st.markdown("**Learning objectives**")
    for objective in package["objectives"]:
        st.markdown(f"- {objective}")

    icons = {"Study Notes": "📝", "Slides": "🖥️", "Teaching Script": "🎤",
             "Diagram": "🧩", "Quiz": "❓", "Exercises": "✏️"}
    order = package.get("tab_order") or list(icons)
    tab_objects = st.tabs([f"{icons[name]} {name}" for name in order])
    tabs = dict(zip(order, tab_objects))
    notes_tab = tabs["Study Notes"]; slides_tab = tabs["Slides"]
    script_tab = tabs["Teaching Script"]; diagram_tab = tabs["Diagram"]
    quiz_tab = tabs["Quiz"]; exercises_tab = tabs["Exercises"]

    with notes_tab:
        for section in package["notes"]["sections"]:
            st.markdown(f"### {section['heading']}")
            st.caption(f"Source: {section['source']}")
            st.write(section["body"])
            for point in section["key_points"]:
                st.markdown(f"- {point}")
        st.markdown("### Revision summary")
        for line in package["notes"]["revision_summary"]:
            st.markdown(f"- {line}")

    with slides_tab:
        st.caption("Themed slide preview — the downloaded PPTX uses the "
                   "same navy/teal/gold design, ready to present in class.")
        import html as _html
        for number, slide in enumerate(package["slides"], start=1):
            bullets = "".join(
                f"<li style='margin:6px 0;color:#FFFFFF'>{_html.escape(b)}</li>"
                for b in slide["bullets"])
            st.markdown(
                f"<div style='background:#17365D;border-radius:14px;"
                f"overflow:hidden;margin:14px 0;box-shadow:0 4px 14px rgba(0,0,0,.18)'>"
                f"<div style='background:#0F766E;padding:14px 22px;"
                f"border-bottom:4px solid #F6C453;display:flex;"
                f"justify-content:space-between'>"
                f"<span style='color:white;font-size:24px;font-weight:700'>"
                f"{_html.escape(slide['title'])}</span>"
                f"<span style='color:#F6C453;font-weight:700'>{number}</span></div>"
                f"<ul style='color:white;font-size:17px;line-height:1.5;"
                f"padding:16px 34px 20px 52px;margin:0'>{bullets}</ul>"
                f"<div style='color:#D9E2EC;font-size:12px;padding:0 22px 12px'>"
                f"LectureLab · {_html.escape(package['title'])}</div></div>",
                unsafe_allow_html=True)
            st.caption(f"Speaker notes: {slide['speaker_notes']}")

    with script_tab:
        for part in package["teaching_script"]:
            st.markdown(f"### {part['heading']}")
            st.write(part["script"])
            st.markdown(f"**Ask students:** {part['question_for_students']}")
            st.markdown(f"**Activity:** {part['activity']}")
            if part.get("board_work"):
                st.markdown(f"**Board work:** {part['board_work']}")
            if part.get("homework"):
                st.markdown(f"**Homework:** {part['homework']}")

    with diagram_tab:
        st.image(render_diagram_png(package["diagram"]),
                 caption=f"{package['diagram']['type']} for {package['title']}",
                 width="stretch")

    with quiz_tab:
        if package["mode"] == "Teacher":
            st.info(f"👩‍🏫 **Teacher quiz:** {len(package['quiz'])} real MCQs "
                    f"({package.get('difficulty', 'Intermediate')} level — "
                    "Beginner 3 / Intermediate 5 / Advanced 8, change "
                    "difficulty above and regenerate). Answer key with "
                    "explanations is below and in the Quiz + Answer Key "
                    "download.")
            with st.expander("🔑 Teacher answer key (with explanations)"):
                for number, question in enumerate(package["quiz"], start=1):
                    st.markdown(f"**Q{number}. {question['question']}**")
                    st.markdown(f"✅ Correct answer: **{question['correct_answer']}**")
                    st.caption(question["explanation"])
        if package["mode"] == "Teacher":
            st.markdown("### 🧑‍🏫 Quiz Generator (Teacher only)")
            pack = match_topic(package["title"])
            if pack is None:
                st.warning("Quiz Generator needs a built-in library topic; "
                           "for uploaded material use the quiz below and "
                           "the answer-key download.")
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    qtypes = st.multiselect(
                        "Question types", QUESTION_TYPES,
                        default=["MCQ", "Objective", "Subjective"],
                        help="Objective = True/False, fill-in-the-blank, "
                             "short answer. Subjective = descriptive with "
                             "marking scheme.")
                    qcount = st.number_input("Number of questions", 1, 30, 10)
                with c2:
                    clo = st.selectbox(
                        "CLO", ["All"] + list(CLOS),
                        format_func=lambda c: c if c == "All"
                        else f"{c} — {CLOS[c]}")
                    bloom = st.selectbox("Bloom level",
                                         ["All"] + BLOOM_LEVELS)
                with c3:
                    qdiff = st.selectbox("Quiz difficulty", DIFFICULTIES,
                                         index=1)
                    qmarks = st.number_input("Marks per question", 1, 20, 2)
                if st.button("Generate quiz paper", type="primary"):
                    st.session_state["quiz_paper"] = generate_quiz_paper(
                        pack, types=tuple(qtypes) or ("MCQ",),
                        count=int(qcount), clo=clo, bloom=bloom,
                        marks_per_question=int(qmarks), difficulty=qdiff)
                paper = st.session_state.get("quiz_paper")
                if paper and paper["title"] == package["title"]:
                    st.success(f"Quiz paper ready: {len(paper['questions'])} "
                               f"questions · Total marks "
                               f"{paper['total_marks']} · Suggested time "
                               f"{paper['time_minutes']} minutes")
                    st.markdown(f"**Quiz — {paper['title']}** · "
                                f"{paper['subject']} · Total marks: "
                                f"{paper['total_marks']} · Time: "
                                f"{paper['time_minutes']} min")
                    st.caption("Instructions: " + paper["instructions"])
                    for i, q in enumerate(paper["questions"], 1):
                        st.markdown(
                            f"**Q{i}. [{q['type']} · {q['subtype']} · "
                            f"{q['clo']} · Bloom: {q['bloom']}] "
                            f"({q['marks']} marks)** {q['question']}")
                        for letter, option in zip("ABCD", q.get("options") or []):
                            st.markdown(f"&nbsp;&nbsp;{letter}. {option}")
                    with st.expander("🔑 Answer key + marking scheme"):
                        for i, q in enumerate(paper["questions"], 1):
                            st.markdown(f"**Q{i} answer:** {q['answer']}")
                            for point in q["marking"]:
                                st.caption(f"Marking: {point}")
                    dcols = st.columns(4)
                    downloads = [
                        ("Quiz paper (DOCX)", export_quiz_docx(paper),
                         "quiz_paper.docx"),
                        ("Quiz paper (PDF)", export_quiz_pdf(paper),
                         "quiz_paper.pdf"),
                        ("Answer key (DOCX)",
                         export_quiz_docx(paper, with_answers=True),
                         "quiz_answer_key.docx"),
                        ("Answer key (PDF)",
                         export_quiz_pdf(paper, with_answers=True),
                         "quiz_answer_key.pdf"),
                    ]
                    for col, (label, data, fname) in zip(dcols, downloads):
                        with col:
                            st.download_button(label, data=data,
                                               file_name=fname,
                                               width="stretch")
            st.markdown("### Preview quiz (as students see it)")
        else:
            st.markdown("### 🎓 Practice Quiz")
            st.caption("Attempt the questions for instant score and "
                       "explanations. Your result feeds your Learning DNA "
                       "profile. (Quiz paper generation is a Teacher-mode "
                       "feature.)")
        answers = []
        for number, question in enumerate(package["quiz"], start=1):
            st.markdown(f"**Q{number}. {question['question']}**")
            st.caption(f"Difficulty: {question['difficulty']} · "
                       f"Source: {question['source']}")
            answers.append(st.radio(
                f"Answer {number}", question["options"],
                key=f"quiz_{number}", label_visibility="collapsed"))
        if st.button("Submit quiz", type="primary"):
            result = score_quiz(package["quiz"], answers)
            st.session_state["quiz_result"] = result
            st.session_state["journey_results"] = merge_results(
                st.session_state.get("journey_results"),
                results_from_quiz(package["title"], result))
            save_journey_results(st.session_state["journey_results"])
            st.session_state["journey_concept"] = infer_concept(package["title"])
        result = st.session_state.get("quiz_result")
        if result:
            st.success(f"Score: {result['score']} / {result['total']} "
                       f"({result['percentage']:.0f}%) — saved to your "
                       "saved learning profile.")
            for item in result["results"]:
                st.write(("✅ Correct. " if item["correct"] else
                          f"❌ Not quite — correct answer: {item['correct_answer']}. ")
                         + item["explanation"])
            st.markdown("**Next in your journey:**")
            buttons = st.columns(3)
            buttons[0].button("See Learning DNA profile", on_click=go_to,
                              args=("Learning DNA",), width="stretch")
            buttons[1].button("Play adaptive agent", on_click=go_to,
                              args=("Learning Agent",), width="stretch")
            buttons[2].button("Graph recommendation", on_click=go_to,
                              args=("Knowledge Graph",), width="stretch")

    with exercises_tab:
        for exercise in package["exercises"]:
            with st.container(border=True):
                st.markdown(f"**{exercise['type'].title()}** · "
                            f"{exercise.get('difficulty', package.get('difficulty', ''))}")
                st.write(exercise["question"])
                with st.expander("Model answer"):
                    st.write(exercise.get("answer") or exercise["guidance"])

    st.markdown("### Downloads")
    columns = st.columns(5)
    downloads = [
        ("Notes (DOCX)", export_notes_docx(package), "lecture_notes.docx",
         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("Notes (PDF)", export_notes_pdf(package), "lecture_notes.pdf",
         "application/pdf"),
        ("Slides (PPTX)", export_slides_pptx(package), "lecture_slides.pptx",
         "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("Script (DOCX)", export_script_docx(package), "teaching_script.docx",
         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("Quiz + Answer Key (DOCX)" if package["mode"] == "Teacher"
         else "Quiz + Exercises", export_quiz_exercises_docx(package),
         "quiz_and_exercises.docx",
         "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ]
    for column, (label, data, filename, mime) in zip(columns, downloads):
        with column:
            st.download_button(label, data=data, file_name=filename, mime=mime,
                               width="stretch")
