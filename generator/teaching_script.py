"""Build a teacher-friendly teaching script from package sections."""


def build_teaching_script(title: str, objectives: list[str],
                          sections: list[dict]) -> list[dict]:
    """Introduction, one script section per content section, conclusion.

    Each item: {"heading", "script", "question_for_students", "activity"}.
    Source-derived sections quote/paraphrase only the supplied text;
    template sections are labelled supplementary in the script itself.
    """
    script = [{
        "heading": "Introduction",
        "script": (f"Welcome everyone. Today we are learning about {title}. "
                   "By the end of this session you will be able to: "
                   + "; ".join(objectives) + "."),
        "question_for_students": f"What do you already know about {title}?",
        "activity": "Take two or three answers and note them for comparison "
                    "at the end of the lesson.",
    }]
    for section in sections:
        label = ("(From the uploaded source material.) "
                 if section.get("source") == "source" else
                 "(Supplementary template guidance - personalise with your "
                 "own examples.) ")
        script.append({
            "heading": section["heading"],
            "script": label + section["body"],
            "question_for_students": (
                f"In your own words, what is the main idea of "
                f"'{section['heading']}'?"),
            "activity": ("Ask learners to write one key point from this "
                         "section, then compare with a partner."),
        })
    script.append({
        "heading": "Conclusion",
        "script": (f"To conclude {title}: revisit each learning objective, "
                   "check which ones learners can now explain, and direct "
                   "them to the quiz and exercises for practice."),
        "question_for_students": "Which objective still feels unclear, and why?",
        "activity": "Exit ticket: one thing learned, one question remaining.",
    })
    return script
