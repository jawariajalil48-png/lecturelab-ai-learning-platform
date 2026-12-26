"""Generate MCQs with correct answers and explanations.

For uploaded material, questions are cloze-style and derived from actual
source sentences: a key term is blanked out, distractors come from other
key terms in the same source, and the explanation quotes the source
sentence. If the source yields too few questions (or for topic-only
packages), clearly-labelled supplementary template questions are added -
they test study strategy/objectives, never invented subject facts.
"""

import random
import re

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "were", "has", "have", "will", "can", "its", "into", "than", "then",
    "also", "each", "such", "when", "which", "their", "there", "these",
    "those", "about", "would", "could", "should", "because", "between",
}


def key_terms(text: str, limit: int = 30) -> list[str]:
    """Frequent meaningful words (length >= 6, not stopwords), most common first."""
    counts: dict[str, int] = {}
    for word in re.findall(r"[A-Za-z][A-Za-z-]{5,}", text or ""):
        lowered = word.lower()
        if lowered not in STOPWORDS:
            counts[lowered] = counts.get(lowered, 0) + 1
    ranked = sorted(counts, key=lambda w: (-counts[w], w))
    return ranked[:limit]


def _sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned)
            if 40 <= len(s.strip()) <= 220]


def _cloze_questions(source_text: str, wanted: int) -> list[dict]:
    terms = key_terms(source_text)
    if len(terms) < 4:
        return []
    rng = random.Random(42)  # deterministic: same source, same quiz
    questions, used_terms = [], set()
    for sentence in _sentences(source_text):
        if len(questions) >= wanted:
            break
        present = [t for t in terms
                   if t not in used_terms
                   and re.search(rf"\b{re.escape(t)}\b", sentence, re.I)]
        if not present:
            continue
        answer = present[0]
        distractors = [t for t in terms if t != answer]
        rng.shuffle(distractors)
        options = distractors[:3] + [answer]
        rng.shuffle(options)
        blanked = re.sub(rf"\b{re.escape(answer)}\b", "_____", sentence,
                         count=1, flags=re.I)
        questions.append({
            "question": f"Complete the sentence from the source material: "
                        f"\"{blanked}\"",
            "options": options,
            "correct_answer": answer,
            "explanation": f"The source states: \"{sentence}\"",
            "source": "source",
            "difficulty": "Medium",
        })
        used_terms.add(answer)
    return questions


def _template_questions(title: str, objectives: list[str],
                        sections: list[dict], wanted: int) -> list[dict]:
    """Supplementary questions about objectives/structure - no invented facts."""
    pool = []
    if objectives:
        pool.append({
            "question": "What should you do after studying the notes?",
            "options": ["Attempt the quiz without looking at the notes",
                        "Delete the notes", "Skip the exercises",
                        "Only read the title"],
            "correct_answer": "Attempt the quiz without looking at the notes",
            "explanation": "Retrieval practice - testing yourself - is how "
                           "you check the learning objectives are met.",
            "source": "supplementary",
            "difficulty": "Easy",
        })
    pool.append({
        "question": f"What is the best first step when revising {title}?",
        "options": ["Re-read the learning objectives and key points",
                    "Memorise the page numbers", "Skip the summary",
                    "Ignore the diagram"],
        "correct_answer": "Re-read the learning objectives and key points",
        "explanation": "Objectives and key points show what must be "
                       "understood before detail is revised.",
        "source": "supplementary",
        "difficulty": "Easy",
    })
    # Section-order questions let Beginner/Intermediate/Advanced quiz
    # lengths (3/5/8) be honoured even for topic-only packages.
    headings = [s["heading"] for s in sections]
    for index, heading in enumerate(headings):
        distractors = [h for h in headings if h != heading][:3]
        while len(distractors) < 3:
            distractors.append(f"Unrelated topic {len(distractors) + 1}")
        pool.append({
            "question": (f"Which section of the {title} package comes "
                         f"{'first' if index == 0 else f'at position {index + 1}'}?"),
            "options": [heading] + distractors,
            "correct_answer": heading,
            "explanation": f"'{heading}' is section {index + 1} of the package.",
            "source": "supplementary",
            "difficulty": "Easy",
        })
    if objectives:
        pool.append({
            "question": "How do you know a learning objective is met?",
            "options": ["You can explain and apply it without the notes",
                        "You have opened the file once",
                        "The title sounds familiar",
                        "You copied the objectives into a notebook"],
            "correct_answer": "You can explain and apply it without the notes",
            "explanation": "Objectives are met when you can demonstrate the "
                           "skill, not merely recognise the wording.",
            "source": "supplementary",
            "difficulty": "Medium",
        })
    return pool[:wanted]


def build_quiz(title: str, objectives: list[str], sections: list[dict],
               source_text: str | None = None, count: int = 5) -> list[dict]:
    """Return up to `count` MCQs; source-derived first, then supplementary."""
    questions = _cloze_questions(source_text, count) if source_text else []
    if len(questions) < count:
        questions += _template_questions(
            title, objectives, sections, count - len(questions))
    return questions[:count]


def score_quiz(quiz: list[dict], answers: list[str]) -> dict:
    """Score submitted answers: {"score", "total", "percentage", "results"}."""
    results = []
    for question, answer in zip(quiz, answers):
        correct = answer == question["correct_answer"]
        results.append({"question": question["question"],
                        "your_answer": answer,
                        "correct_answer": question["correct_answer"],
                        "correct": correct,
                        "explanation": question["explanation"]})
    score = sum(1 for r in results if r["correct"])
    total = len(quiz)
    return {"score": score, "total": total,
            "percentage": round(100 * score / total, 1) if total else 0.0,
            "results": results}
