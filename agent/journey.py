"""Connected learning-journey logic with local persistence.

Flow: Lecture Generator quiz -> learning profile -> Learning DNA
recommendations -> Adaptive Agent starting mastery -> Knowledge Graph
concept recommendation. This module is pure logic (no Streamlit) so it is
unit-testable; pages store the small results dict in ``st.session_state``
and mirror it to a local JSON file (``data/journey_profile.json``) so the
profile survives app restarts. The file stays on the student's machine,
contains only concept scores/attempts, and can be cleared with the
Reset journey button.
"""

import json
from pathlib import Path

PROFILE_PATH = Path(__file__).resolve().parent.parent / "data" / "journey_profile.json"


def save_journey_results(results: dict | None, path: Path = PROFILE_PATH) -> None:
    """Persist {concept: (score, attempts)} to a local JSON file."""
    data = {concept: {"score": _as_pair(value)[0], "attempts": _as_pair(value)[1]}
            for concept, value in (results or {}).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_journey_results(path: Path = PROFILE_PATH) -> dict:
    """Load the saved profile; {} when missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    results = {}
    for concept, value in data.items():
        try:
            score, attempts = _as_pair(value)
        except (TypeError, ValueError, KeyError):
            continue
        results[str(concept)] = (round(min(1.0, max(0.0, score)), 3), max(0, attempts))
    return results


def clear_journey_results(path: Path = PROFILE_PATH) -> None:
    """Delete the saved profile (Reset journey button)."""
    try:
        path.unlink()
    except OSError:
        pass

from agent.learning_agent import CONCEPT_ORDER
from agent.learning_dna import build_profile, recommend

# Keyword -> agent/graph concept. Order matters: check specific phrases first.
_CONCEPT_KEYWORDS = [
    ("Linear Regression", ("linear regression", "regression", "mae", "r-squared",
                           "r squared", "least squares")),
    ("Classification", ("classification", "classifier", "random forest",
                        "logistic regression", "confusion matrix", "dropout")),
    ("Graph Databases", ("graph database", "neo4j", "cypher", "knowledge graph",
                         "nodes and relationships")),
    ("Intelligent Agents", ("intelligent agent", "adaptive agent", "agent",
                            "percept", "search algorithm", "state space")),
]

GRAPH_CONCEPTS = [
    "Python Basics", "Basic Statistics", "Data Preprocessing",
    "Linear Regression", "Classification", "Search Algorithms",
    "Intelligent Agents", "Graph Databases",
]


def infer_concept(text: str) -> str:
    """Map a lecture title/topic to a known concept, else keep the title."""
    lowered = (text or "").strip().lower()
    for concept, keywords in _CONCEPT_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return concept
    cleaned = " ".join((text or "").strip().split())
    return cleaned[:60] if cleaned else "General Study"


def results_from_quiz(title: str, quiz_result: dict) -> dict:
    """{concept: (score_0_to_1, attempts)} from a scored Lecture Generator quiz."""
    total = int(quiz_result.get("total", 0))
    if total <= 0:
        return {}
    score = float(quiz_result.get("score", 0)) / total
    return {infer_concept(title): (round(score, 3), 1)}


def _as_pair(value) -> tuple[float, int]:
    if isinstance(value, (tuple, list)):
        return float(value[0]), int(value[1]) if len(value) > 1 else 1
    if isinstance(value, dict):
        return float(value["score"]), int(value.get("attempts", 1))
    return float(value), 1


def merge_results(existing: dict | None, new: dict | None) -> dict:
    """Merge concept results; repeated concepts use an attempt-weighted mean."""
    merged = {concept: _as_pair(value) for concept, value in (existing or {}).items()}
    for concept, value in (new or {}).items():
        score, attempts = _as_pair(value)
        if concept in merged:
            old_score, old_attempts = merged[concept]
            total = old_attempts + attempts
            if total <= 0:
                merged[concept] = (round(score, 3), 0)
            else:
                merged[concept] = (
                    round((old_score * old_attempts + score * attempts) / total, 3),
                    total,
                )
        else:
            merged[concept] = (round(score, 3), attempts)
    return merged


def results_from_agent_state(state: dict) -> dict:
    """Concept mastery/attempts from an Adaptive Agent state snapshot."""
    attempts = state.get("concept_attempts") or {}
    # snapshot() does not carry concept_attempts; history is the fallback.
    if not attempts:
        for record in state.get("history", []):
            attempts[record["concept"]] = attempts.get(record["concept"], 0) + 1
    return {
        concept: (round(float(mastery), 3), int(attempts.get(concept, 0)))
        for concept, mastery in (state.get("mastery") or {}).items()
        if int(attempts.get(concept, 0)) > 0
    }


def profile_from_results(results: dict | None, name: str = "Your learning profile"):
    return build_profile(name, results or {})


def weakest_concept(results: dict | None) -> str | None:
    if not results:
        return None
    return min(results, key=lambda concept: _as_pair(results[concept])[0])


def recommended_graph_concept(results: dict | None) -> str:
    """Weakest known graph concept to revise first (default: Linear Regression)."""
    if results:
        known = {c: v for c, v in results.items() if c in GRAPH_CONCEPTS}
        if known:
            return weakest_concept(known)
    return "Linear Regression"


def agent_mastery_from_results(results: dict | None) -> dict:
    """Starting mastery per agent concept, derived from the journey profile."""
    if not results:
        return {concept: 0.20 for concept in CONCEPT_ORDER}
    scores = [_as_pair(value)[0] for value in results.values()]
    overall = sum(scores) / len(scores)
    mastery = {}
    for concept in CONCEPT_ORDER:
        if concept in results:
            mastery[concept] = min(0.95, max(0.05, _as_pair(results[concept])[0]))
        else:
            # Untested concepts start near the learner's overall level,
            # slightly discounted because there is no direct evidence.
            mastery[concept] = min(0.90, max(0.10, overall * 0.85))
    return mastery


def journey_summary(results: dict | None, quiz_result: dict | None = None,
                    agent_state: dict | None = None) -> dict:
    """Small dashboard-ready summary of the connected flow so far."""
    profile = profile_from_results(results)
    summary = {
        "has_profile": bool(results),
        "concepts": len(results or {}),
        "progress": round(profile.progress, 3),
        "recommended_difficulty": profile.recommended_difficulty,
        "weakest_concept": weakest_concept(results),
        "graph_concept": recommended_graph_concept(results),
        "recommendations": recommend(profile) if results else [],
        "quiz_percentage": (quiz_result or {}).get("percentage"),
        "agent_attempts": (agent_state or {}).get("attempts"),
        "agent_score": (agent_state or {}).get("score"),
        "agent_progress": (agent_state or {}).get("progress"),
    }
    return summary
