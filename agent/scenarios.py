"""Two playable scenarios for the Adaptive Learning Agent.

Scenario A - Struggling student: low starting mastery, so the agent
    explains/simplifies, serves easy practice and revises after repeated
    mistakes. As answers improve, mastery rises and difficulty follows.
Scenario B - High-performing student: high starting mastery, so the agent
    immediately serves advanced questions and advances to the next concept
    after correct answers.

Same agent, same rules - only the starting state differs. That is the
demonstration that decisions are state-dependent, not scripted.
"""

from agent.learning_agent import LearningSession

SCENARIOS = {
    "struggling": {
        "title": "Scenario A - Struggling Student",
        "description": (
            "Starts with low mastery (20%) and weak quiz performance. Watch the "
            "agent explain and simplify, give easier practice, and revise after "
            "repeated mistakes - then raise difficulty as mastery improves."
        ),
        "initial_mastery": 0.20,
    },
    "high_performing": {
        "title": "Scenario B - High-Performing Student",
        "description": (
            "Starts with strong mastery (80%). Watch the agent skip the basics, "
            "serve advanced questions, and advance to the next concept once "
            "mastery is confirmed by correct answers."
        ),
        "initial_mastery": 0.80,
    },
}


def start_scenario(name: str, mastery_by_concept: dict | None = None,
                   initial_mastery: float | None = None) -> LearningSession:
    """Create a fresh playable session.

    ``name`` is 'struggling' (Scenario A), 'high_performing' (Scenario B),
    or 'personalised' (starting mastery supplied from the learner's
    Lecture Generator / Learning DNA journey profile).
    """
    if name == "personalised":
        mastery = mastery_by_concept or {}
        start = (sum(mastery.values()) / len(mastery)) if mastery else 0.40
        return LearningSession(
            scenario_name=name,
            initial_mastery=initial_mastery if initial_mastery is not None else start,
            mastery_by_concept=mastery or None,
        )
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}; choose from "
                         f"{list(SCENARIOS) + ['personalised']}")
    config = SCENARIOS[name]
    return LearningSession(
        scenario_name=name,
        initial_mastery=(initial_mastery if initial_mastery is not None
                         else config["initial_mastery"]),
        mastery_by_concept=mastery_by_concept,
    )


def scenario_descriptions() -> dict:
    """Titles/descriptions for the UI scenario picker."""
    return {name: {"title": c["title"], "description": c["description"]}
            for name, c in SCENARIOS.items()}
