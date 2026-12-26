"""Learning DNA - personalised learning profile (original extension, 5 marks).

Idea: every student leaves a different "learning fingerprint" - which
concepts they have mastered, where they struggle, how many attempts they
needed. Learning DNA turns quiz/agent results into a profile and then into
recommendations that genuinely change with the data:

* Weak profile   -> simpler explanations, revision, beginner exercises
                    targeting the weak concepts first.
* Strong profile -> advanced problems, fewer basic repetitions, and
                    progression to the next concept.

It connects the other modules: quiz results and the Adaptive Learning
Agent's session history feed the profile; recommendations can point at
lectures/concepts that also live in the Neo4j knowledge graph.
"""

from dataclasses import dataclass, field

MASTERED_THRESHOLD = 0.80
WEAK_THRESHOLD = 0.50


@dataclass
class ConceptResult:
    """Quiz outcome for one concept: score 0..1 and attempts taken."""

    score: float
    attempts: int = 1

    def __post_init__(self):
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be 0..1, got {self.score}")
        if self.attempts < 0:
            raise ValueError(f"attempts must be >= 0, got {self.attempts}")


@dataclass
class LearningDNAProfile:
    """A student's personalised learning profile."""

    student_name: str
    results: dict = field(default_factory=dict)  # concept -> ConceptResult

    @property
    def mastered_concepts(self) -> list:
        return [c for c, r in self.results.items() if r.score >= MASTERED_THRESHOLD]

    @property
    def weak_concepts(self) -> list:
        # Weakest first, so recommendations can prioritise them.
        weak = [(c, r.score) for c, r in self.results.items()
                if r.score < WEAK_THRESHOLD]
        return [c for c, _ in sorted(weak, key=lambda item: item[1])]

    @property
    def developing_concepts(self) -> list:
        return [c for c, r in self.results.items()
                if WEAK_THRESHOLD <= r.score < MASTERED_THRESHOLD]

    @property
    def total_attempts(self) -> int:
        return sum(r.attempts for r in self.results.values())

    @property
    def progress(self) -> float:
        """Overall progress: mean concept score (0..1)."""
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results.values()) / len(self.results)

    @property
    def recommended_difficulty(self) -> str:
        if self.progress < 0.50:
            return "beginner"
        if self.progress < 0.75:
            return "intermediate"
        return "advanced"

    def to_dict(self) -> dict:
        """Plain-dict view for the UI / report."""
        return {
            "student_name": self.student_name,
            "results": {c: {"score": r.score, "attempts": r.attempts}
                        for c, r in self.results.items()},
            "mastered_concepts": self.mastered_concepts,
            "weak_concepts": self.weak_concepts,
            "developing_concepts": self.developing_concepts,
            "total_attempts": self.total_attempts,
            "progress": round(self.progress, 3),
            "recommended_difficulty": self.recommended_difficulty,
        }


def build_profile(student_name: str, results: dict) -> LearningDNAProfile:
    """Build a profile from {concept: (score, attempts)} or {concept: score}."""
    parsed = {}
    for concept, value in results.items():
        if isinstance(value, ConceptResult):
            parsed[concept] = value
        elif isinstance(value, (tuple, list)):
            parsed[concept] = ConceptResult(score=float(value[0]),
                                            attempts=int(value[1]))
        elif isinstance(value, dict):
            parsed[concept] = ConceptResult(score=float(value["score"]),
                                            attempts=int(value.get("attempts", 1)))
        else:
            parsed[concept] = ConceptResult(score=float(value))
    return LearningDNAProfile(student_name=student_name, results=parsed)


def recommend(profile: LearningDNAProfile) -> list:
    """Personalised recommendations, weakest concepts first.

    Each recommendation: {concept, priority, difficulty, action, reason}.
    Weak concepts get simplify/revise/beginner work; mastered concepts get
    advanced extension and progression - so two different profiles produce
    visibly different recommendation lists.
    """
    recommendations = []

    for concept in profile.weak_concepts:
        result = profile.results[concept]
        recommendations.append({
            "concept": concept,
            "priority": "high",
            "difficulty": "beginner",
            "action": "revise_with_simple_explanation",
            "reason": (f"Score {result.score:.0%} over {result.attempts} attempt(s) "
                       f"is below the {WEAK_THRESHOLD:.0%} weak threshold, so start "
                       "with a simpler explanation, revision and beginner exercises."),
        })

    for concept in profile.developing_concepts:
        result = profile.results[concept]
        recommendations.append({
            "concept": concept,
            "priority": "medium",
            "difficulty": "intermediate",
            "action": "normal_practice",
            "reason": (f"Score {result.score:.0%} shows partial understanding; "
                       "normal-difficulty practice should consolidate it."),
        })

    for concept in profile.mastered_concepts:
        result = profile.results[concept]
        recommendations.append({
            "concept": concept,
            "priority": "low",
            "difficulty": "advanced",
            "action": "advanced_problems_and_advance",
            "reason": (f"Score {result.score:.0%} meets the {MASTERED_THRESHOLD:.0%} "
                       "mastery threshold, so skip basic repetition: advanced "
                       "problems and progress to the next concept."),
        })

    if not recommendations:
        recommendations.append({
            "concept": None,
            "priority": "medium",
            "difficulty": "beginner",
            "action": "take_diagnostic_quiz",
            "reason": "No quiz results yet, so start with a short diagnostic quiz "
                      "to build the Learning DNA profile.",
        })
    return recommendations


def profile_from_agent_session(session, student_name: str) -> LearningDNAProfile:
    """Build a profile from an Adaptive Learning Agent session.

    Uses the session state's mastery per concept as the score and the
    per-concept attempt counts - connecting the agent (Req 3) to
    Learning DNA (Req 5).
    """
    state = session.state
    results = {
        concept: ConceptResult(score=float(mastery),
                               attempts=int(state.concept_attempts.get(concept, 0)))
        for concept, mastery in state.mastery.items()
    }
    return LearningDNAProfile(student_name=student_name, results=results)


def compare_profiles(profile_a: LearningDNAProfile,
                     profile_b: LearningDNAProfile) -> dict:
    """Side-by-side comparison with each student's recommendations."""
    return {
        "student_a": {"profile": profile_a.to_dict(),
                      "recommendations": recommend(profile_a)},
        "student_b": {"profile": profile_b.to_dict(),
                      "recommendations": recommend(profile_b)},
    }


def before_after_demo() -> dict:
    """Demonstration data: two contrasting students + one improving student.

    Student A (weak) vs Student B (strong) shows recommendations differing
    between students; 'improving_student' before/after shows the same
    student's recommendations changing as their scores rise. All numbers
    here are illustrative demo inputs, clearly labelled as such - real
    profiles come from quiz/agent results via the functions above.
    """
    student_a = build_profile("Student A (weak demo profile)", {
        "Linear Regression": (0.30, 6),
        "Classification": (0.40, 5),
        "Graph Databases": (0.65, 3),
        "Intelligent Agents": (0.45, 4),
    })
    student_b = build_profile("Student B (strong demo profile)", {
        "Linear Regression": (0.92, 2),
        "Classification": (0.88, 2),
        "Graph Databases": (0.85, 3),
        "Intelligent Agents": (0.90, 2),
    })
    before = build_profile("Improving student - before", {
        "Linear Regression": (0.35, 5),
        "Classification": (0.45, 4),
        "Graph Databases": (0.50, 3),
        "Intelligent Agents": (0.40, 4),
    })
    after = build_profile("Improving student - after", {
        "Linear Regression": (0.85, 8),
        "Classification": (0.80, 7),
        "Graph Databases": (0.82, 6),
        "Intelligent Agents": (0.78, 7),
    })
    return {
        "note": "Illustrative demo profiles; real profiles are built from "
                "actual quiz/agent results.",
        "two_students": compare_profiles(student_a, student_b),
        "improving_student": {
            "before": {"profile": before.to_dict(),
                       "recommendations": recommend(before)},
            "after": {"profile": after.to_dict(),
                      "recommendations": recommend(after)},
        },
    }
