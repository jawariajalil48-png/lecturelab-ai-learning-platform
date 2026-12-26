"""Conceptual, application and scenario exercises with marking guidance.

Exercises are anchored to the package's actual section headings/objectives.
Guidance tells the learner what a good answer contains without inventing
subject facts beyond the supplied material.
"""


def build_exercises(title: str, objectives: list[str],
                    sections: list[dict],
                    difficulty: str = "Intermediate") -> list[dict]:
    """Return exercises: each {type, question, guidance, source, difficulty}.

    Difficulty changes the demand: Beginner adds a guided recall task,
    Advanced adds a critical-evaluation challenge.
    """
    exercises = []
    for section in sections[:4]:
        exercises.append({
            "type": "Conceptual",
            "question": (f"Explain the main idea of '{section['heading']}' "
                         f"in your own words, without copying the notes."),
            "guidance": ("A good answer covers: "
                         + "; ".join(section.get("key_points", [])[:3])
                         + ". Award credit for accurate own-word explanation."),
            "source": section.get("source", "supplementary"),
        })
    if sections:
        exercises.append({
            "type": "Application",
            "question": (f"Apply one idea from '{sections[0]['heading']}' to a "
                         f"real situation related to {title}. Describe the "
                         "situation, what you did, and the outcome."),
            "guidance": ("Look for a concrete situation, correct use of the "
                         "concept, and a reflection on whether it worked."),
            "source": "supplementary",
        })
        exercises.append({
            "type": "Scenario",
            "question": (f"A classmate says they understand {title} but cannot "
                         f"explain '{sections[-1]['heading']}'. Write the "
                         "explanation you would give them, with one example."),
            "guidance": ("A good answer is accurate, ordered logically, uses "
                         "an example, and checks understanding with a question."),
            "source": "supplementary",
        })
    if objectives:
        exercises.append({
            "type": "Conceptual",
            "question": (f"Choose one learning objective for {title} and write "
                         "how you would prove to a teacher that you have met it."),
            "guidance": ("Credit a specific objective plus observable evidence "
                         "(an answer, a worked example, or a demonstration)."),
            "source": "supplementary",
        })
    if difficulty == "Beginner" and sections:
        exercises.insert(0, {
            "type": "Guided recall",
            "question": (f"List the key terms from '{sections[0]['heading']}' "
                         "and write a one-line meaning for each, using the "
                         "notes if you need to."),
            "guidance": ("Credit accurate one-line meanings; looking back at "
                         "the notes is expected at Beginner level."),
            "source": "supplementary",
        })
    if difficulty == "Advanced" and sections:
        exercises.append({
            "type": "Challenge",
            "question": (f"Critically evaluate one limitation or edge case of "
                         f"{title} using '{sections[-1]['heading']}'. State "
                         "when the idea works, when it breaks down, and what "
                         "evidence would settle the question."),
            "guidance": ("Credit a specific limitation, a concrete edge "
                         "case, and a testable way to check it - not general "
                         "opinion."),
            "source": "supplementary",
        })
    for exercise in exercises:
        exercise["difficulty"] = difficulty
    return exercises
