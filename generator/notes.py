"""Build the study-notes part of a learning package.

Input sections are dicts with heading/body/key_points/source, prepared by
content_generator. Notes keep that structure and add a revision summary.
"""


def build_notes(title: str, objectives: list[str], sections: list[dict],
                mode: str = "Student") -> dict:
    """Return {"title", "objectives", "sections", "revision_summary"}."""
    revision = []
    for section in sections:
        for point in section.get("key_points", [])[:2]:
            revision.append(f"{section['heading']}: {point}")
    return {
        "title": f"Study Notes - {title}",
        "objectives": objectives,
        "sections": sections,
        "revision_summary": revision[:10],
        "mode_note": ("Teacher view: use the objectives and key points as "
                      "lesson checkpoints." if mode == "Teacher" else
                      "Student view: revise from the key points, then test "
                      "yourself with the quiz."),
    }
