"""Build presentation slides (title, bullets, speaker notes) from sections."""


def build_slides(title: str, objectives: list[str], sections: list[dict],
                 mode: str = "Student") -> list[dict]:
    """Title slide, objectives slide, one slide per section, conclusion."""
    slides = [{
        "title": title,
        "bullets": ["LectureLab learning package",
                    "From learning material to a complete learning experience."],
        "speaker_notes": f"Welcome learners and introduce {title}. "
                         "Explain what they will be able to do by the end.",
    }, {
        "title": "Learning Objectives",
        "bullets": objectives,
        "speaker_notes": "Read the objectives aloud; learners should keep "
                         "them in mind as a checklist for the session.",
    }]
    for section in sections:
        bullets = section.get("key_points") or [section["body"][:140]]
        slides.append({
            "title": section["heading"],
            "bullets": bullets[:5],
            "speaker_notes": (
                f"Teach '{section['heading']}' using the notes section. "
                + ("This content comes from the uploaded source material."
                   if section.get("source") == "source" else
                   "This is supplementary template guidance - add your own "
                   "examples before presenting as fact.")),
        })
    slides.append({
        "title": "Conclusion and Revision",
        "bullets": [f"Revisit the objectives for {title}.",
                    "Attempt the quiz without looking at the notes.",
                    "Complete one application exercise and check the guidance."],
        "speaker_notes": "Summarise, answer questions, and set the quiz and "
                         "exercises as follow-up work.",
    })
    return slides
