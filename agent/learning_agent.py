"""Adaptive Learning Agent - playable intelligent-agent simulation (10 marks).

How this maps to the classic agent model taught in CSC262:

* **Environment** - a simulated learning session (`LearningSession`).
* **Agent** - the adaptive tutor (`AdaptiveLearningAgent`).
* **State** - everything the agent knows right now (`AgentState`): current
  concept, mastery per concept, score, attempts, streaks and history.
* **Percepts** - what the agent observes: the student's answers and whether
  each answer was correct.
* **Actions** - simplify, explain, easier practice, revise, normal question,
  advanced question, or advance to the next concept.
* **Goal** - raise the student's mastery of every concept.

The agent is a transparent rule-based agent: `decide()` reads the current
state and applies readable thresholds. It does NOT follow a fixed script -
the same student answering differently gets a different next action, and
the two scenarios (struggling vs high-performing) diverge immediately.
"""

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    """Actions the tutor agent can choose."""

    SIMPLIFY = "simplify"
    EXPLAIN = "explain"
    EASIER_PRACTICE = "easier_practice"
    REVISE = "revise"
    NORMAL_QUESTION = "normal_question"
    ADVANCED_QUESTION = "advanced_question"
    ADVANCE = "advance"


# Which question difficulty each action serves next.
ACTION_DIFFICULTY = {
    Action.SIMPLIFY: "easy",
    Action.EXPLAIN: "easy",
    Action.EASIER_PRACTICE: "easy",
    Action.REVISE: "easy",
    Action.NORMAL_QUESTION: "normal",
    Action.ADVANCED_QUESTION: "advanced",
    Action.ADVANCE: "normal",  # first question on the new concept
}

POINTS = {"easy": 10, "normal": 20, "advanced": 30}
MASTERY_GAIN = {"easy": 0.10, "normal": 0.15, "advanced": 0.20}
MASTERY_LOSS = {"easy": 0.05, "normal": 0.08, "advanced": 0.10}


@dataclass(frozen=True)
class Question:
    concept: str
    difficulty: str  # "easy" | "normal" | "advanced"
    text: str
    options: tuple
    correct_index: int
    explanation: str


@dataclass(frozen=True)
class Concept:
    name: str
    description: str
    simple_explanation: str
    explanation: str
    questions: dict  # difficulty -> tuple[Question, ...]


def _q(concept, difficulty, text, options, correct, explanation):
    return Question(concept, difficulty, text, tuple(options), correct, explanation)


CONCEPTS = [
    Concept(
        name="Linear Regression",
        description="Predicting a numerical value with a straight-line model.",
        simple_explanation=(
            "Think of drawing the best straight line through dots on a graph. "
            "Once you have the line, you can read off a predicted value for a "
            "new input."
        ),
        explanation=(
            "Linear regression fits y = w*x + b (or several weighted inputs) by "
            "minimising squared errors. Quality is reported with MAE (average "
            "absolute error, in target units) and R-squared (share of variance "
            "explained)."
        ),
        questions={
            "easy": (
                _q("Linear Regression", "easy",
                   "What does linear regression predict?",
                   ["A category label", "A numerical value", "A graph database", "A cluster"],
                   1, "Regression predicts numbers; classification predicts categories."),
                _q("Linear Regression", "easy",
                   "In y = w*x + b, what is b?",
                   ["The slope", "The error", "The intercept", "The target"],
                   2, "b is where the line crosses the y-axis: the intercept."),
            ),
            "normal": (
                _q("Linear Regression", "normal",
                   "MAE measures...",
                   ["Average absolute prediction error", "Percentage accuracy",
                    "Number of features", "Training speed"],
                   0, "MAE is the mean of |actual - predicted|, in target units."),
                _q("Linear Regression", "normal",
                   "An R-squared of 0.85 means roughly...",
                   ["85% of predictions are exact", "85% of variance is explained",
                    "The model is 85% fast", "85 features were used"],
                   1, "R-squared is the share of target variance the model explains."),
            ),
            "advanced": (
                _q("Linear Regression", "advanced",
                   "Why can MAE values from two models with different target scales not be compared directly?",
                   ["MAE is always a percentage", "MAE is in each target's own units",
                    "MAE ignores errors", "MAE needs classification"],
                   1, "0.7 grade points (0-20) and 0.45 marks (55-101) are different units."),
                _q("Linear Regression", "advanced",
                   "Using G1/G2 to predict final grade G3 is best described as...",
                   ["Data leakage always", "A prediction made after G2 exists",
                    "Unsupervised learning", "A first-day prediction"],
                   1, "Earlier-period grades are legitimate inputs once they exist; "
                      "the prediction point must be stated honestly."),
            ),
        },
    ),
    Concept(
        name="Classification",
        description="Predicting which category something belongs to.",
        simple_explanation=(
            "Classification is sorting things into labelled boxes - for example "
            "predicting whether a student will Drop out, stay Enrolled, or Graduate."
        ),
        explanation=(
            "A classifier learns from labelled examples. With imbalanced classes, "
            "accuracy alone is misleading, so macro precision/recall/F1 and a "
            "confusion matrix are reported. Features must only use information "
            "available at the prediction point, otherwise it is data leakage."
        ),
        questions={
            "easy": (
                _q("Classification", "easy",
                   "Which of these is a classification target?",
                   ["Exam score 0-100", "Dropout / Enrolled / Graduate",
                    "Final grade 0-20", "Hours studied"],
                   1, "Those are categories, so it is classification."),
                _q("Classification", "easy",
                   "A confusion matrix shows...",
                   ["Actual vs predicted classes", "Training time",
                    "Feature names", "Database tables"],
                   0, "Rows are actual classes, columns are predicted classes."),
            ),
            "normal": (
                _q("Classification", "normal",
                   "Why use macro F1 with imbalanced classes?",
                   ["It is faster", "Each class counts equally",
                    "It ignores small classes", "It replaces the test set"],
                   1, "Macro averaging gives small classes the same weight as large ones."),
                _q("Classification", "normal",
                   "A stratified train/test split keeps...",
                   ["Only large classes", "Class proportions similar in both sets",
                    "All data in training", "Features sorted"],
                   1, "Stratification preserves class proportions in train and test."),
            ),
            "advanced": (
                _q("Classification", "advanced",
                   "Using semester-2 grades to claim an enrolment-time dropout prediction is...",
                   ["Good feature engineering", "Data leakage",
                    "Cross-validation", "Regularisation"],
                   1, "Semester-2 results do not exist at enrolment, so it leaks the future."),
                _q("Classification", "advanced",
                   "High accuracy but very low F1 for a small class usually means...",
                   ["The model rarely predicts that class correctly",
                    "The test set is too big", "The model is perfect",
                    "Labels are numeric"],
                   0, "Accuracy can hide failure on minority classes; per-class F1 reveals it."),
            ),
        },
    ),
    Concept(
        name="Graph Databases",
        description="Storing connected data as nodes and relationships (Neo4j).",
        simple_explanation=(
            "Imagine circles for things (students, concepts, lectures) and arrows "
            "for how they connect (ENROLLED_IN, COVERS, REQUIRES). A graph "
            "database stores exactly that picture."
        ),
        explanation=(
            "Neo4j stores nodes with labels and properties, connected by typed, "
            "directed relationships. Cypher queries match patterns, and a "
            "multi-hop query follows several relationships - for example from a "
            "student, to a concept they struggle with, to its prerequisites, to "
            "lectures covering those prerequisites."
        ),
        questions={
            "easy": (
                _q("Graph Databases", "easy",
                   "In Neo4j, a Student or Concept is stored as a...",
                   ["Row", "Node", "Column", "Index only"],
                   1, "Entities are nodes; connections are relationships."),
                _q("Graph Databases", "easy",
                   "ENROLLED_IN between a student and a course is a...",
                   ["Property", "Label", "Relationship", "Constraint"],
                   2, "It connects two nodes, so it is a relationship."),
            ),
            "normal": (
                _q("Graph Databases", "normal",
                   "Cypher is...",
                   ["A Python library", "Neo4j's query language",
                    "A chart type", "A file format"],
                   1, "Cypher matches node/relationship patterns declaratively."),
                _q("Graph Databases", "normal",
                   "A property on a Concept node could be...",
                   ["difficulty = 'beginner'", "A whole table",
                    "Another database", "A password"],
                   0, "Properties are key-value data stored on nodes/relationships."),
            ),
            "advanced": (
                _q("Graph Databases", "advanced",
                   "A genuine multi-hop query...",
                   ["Reads one node only", "Follows several relationships in one pattern",
                    "Uses no relationships", "Sorts a table"],
                   1, "Multi-hop means traversing multiple relationships, e.g. "
                      "Student->Concept->prerequisite->Lecture."),
                _q("Graph Databases", "advanced",
                   "Why parameterise Cypher queries ($concept) instead of string formatting?",
                   ["It looks nicer", "Safety and reuse; values are passed separately",
                    "It deletes data", "It avoids indexes"],
                   1, "Parameters prevent injection-style bugs and let plans be reused."),
            ),
        },
    ),
    Concept(
        name="Intelligent Agents",
        description="Agents that perceive state and choose actions to reach a goal.",
        simple_explanation=(
            "An agent looks at the situation, decides what to do, acts, then looks "
            "again. A tutor agent that gives easier questions after mistakes and "
            "harder ones after success is doing exactly that."
        ),
        explanation=(
            "An agent maps percepts to actions using its internal state. A "
            "rule-based tutor agent applies transparent thresholds on mastery and "
            "recent performance; because decisions depend on state, different "
            "students (or the same student answering differently) get different "
            "actions - unlike a fixed script."
        ),
        questions={
            "easy": (
                _q("Intelligent Agents", "easy",
                   "For a tutor agent, a student's answer is a...",
                   ["Goal", "Percept", "Database", "Label"],
                   1, "Percepts are what the agent observes from the environment."),
                _q("Intelligent Agents", "easy",
                   "Giving an easier question after mistakes is an agent...",
                   ["State", "Action", "Percept", "Property"],
                   1, "Actions are what the agent does in response to state/percepts."),
            ),
            "normal": (
                _q("Intelligent Agents", "normal",
                   "A state-based agent differs from a fixed script because...",
                   ["It is always random", "Its next action depends on current state",
                    "It has no goal", "It never repeats questions"],
                   1, "Decisions are a function of state, so behaviour adapts."),
                _q("Intelligent Agents", "normal",
                   "Mastery, attempts and streaks together form the agent's...",
                   ["Environment", "State", "Action space", "Reward only"],
                   1, "State summarises what the agent knows for deciding."),
            ),
            "advanced": (
                _q("Intelligent Agents", "advanced",
                   "Two students get different next actions from the same tutor agent mainly because...",
                   ["The code changed", "Their states (mastery/performance) differ",
                    "Questions are random", "The goal differs"],
                   1, "Same rules, different state, different action - that is adaptivity."),
                _q("Intelligent Agents", "advanced",
                   "A transparent rule-based agent is defensible in a viva because...",
                   ["Rules are secret", "Every decision can be explained from state + thresholds",
                    "It uses the most data", "It never makes mistakes"],
                   1, "Explainability: action and reason can be shown for every step."),
            ),
        },
    ),
]

CONCEPT_BANK = {concept.name: concept for concept in CONCEPTS}
CONCEPT_ORDER = [concept.name for concept in CONCEPTS]


@dataclass
class AgentState:
    """Everything the agent knows about the student right now."""

    current_concept_index: int = 0
    mastery: dict = field(default_factory=dict)          # concept -> 0.0..1.0
    concept_attempts: dict = field(default_factory=dict)  # concept -> int
    score: int = 0
    attempts: int = 0
    correct: int = 0
    difficulty: str = "easy"
    consecutive_correct: int = 0
    consecutive_wrong: int = 0
    last_answer_correct: object = None  # True / False / None (not answered yet)
    current_action: Action = Action.EXPLAIN
    current_reason: str = ""
    history: list = field(default_factory=list)

    @property
    def current_concept(self) -> str:
        return CONCEPT_ORDER[self.current_concept_index]

    @property
    def current_mastery(self) -> float:
        return self.mastery.get(self.current_concept, 0.0)

    @property
    def progress(self) -> float:
        """Overall progress: mean mastery across all concepts (0..1)."""
        if not self.mastery:
            return 0.0
        return sum(self.mastery.values()) / len(CONCEPT_ORDER)

    @property
    def accuracy(self) -> float:
        return self.correct / self.attempts if self.attempts else 0.0

    def snapshot(self) -> dict:
        """Plain-dict view of the state, ready for the UI to display."""
        return {
            "current_concept": self.current_concept,
            "mastery": dict(self.mastery),
            "concept_attempts": dict(self.concept_attempts),
            "current_mastery": round(self.current_mastery, 3),
            "score": self.score,
            "attempts": self.attempts,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 3),
            "progress": round(self.progress, 3),
            "difficulty": self.difficulty,
            "consecutive_correct": self.consecutive_correct,
            "consecutive_wrong": self.consecutive_wrong,
            "action": self.current_action.value,
            "reason": self.current_reason,
            "history": list(self.history),
        }


class AdaptiveLearningAgent:
    """Transparent rule-based tutor agent.

    Thresholds (on current-concept mastery, 0..1):
      mastery >= 0.85 and a correct streak  -> advance to next concept
      mastery >= 0.75                       -> advanced question
      mastery >= 0.55                       -> normal question
      mastery >= 0.35                       -> easier practice
      mastery <  0.35, repeated mistakes    -> revise
      mastery <  0.35, first steps          -> simplify / explain
    """

    def decide(self, state: AgentState):
        """Return (action, reason) chosen purely from the current state."""
        mastery = state.current_mastery
        concept = state.current_concept
        is_last = state.current_concept_index >= len(CONCEPT_ORDER) - 1

        if mastery >= 0.85 and state.consecutive_correct >= 1:
            if is_last:
                return (Action.ADVANCED_QUESTION,
                        f"Mastery of {concept} is {mastery:.0%} and it is the final "
                        "concept, so the agent offers an advanced challenge.")
            return (Action.ADVANCE,
                    f"Mastery of {concept} reached {mastery:.0%} with correct "
                    "answers, so the agent advances to the next concept.")
        if mastery >= 0.75:
            return (Action.ADVANCED_QUESTION,
                    f"Mastery of {concept} is {mastery:.0%}, so the agent raises "
                    "the difficulty with an advanced question.")
        if mastery >= 0.55:
            return (Action.NORMAL_QUESTION,
                    f"Mastery of {concept} is {mastery:.0%}, so a normal-difficulty "
                    "question is the right next step.")
        if mastery >= 0.35:
            return (Action.EASIER_PRACTICE,
                    f"Mastery of {concept} is only {mastery:.0%}, so the agent "
                    "drops to easier practice to build confidence.")
        # Low mastery from here.
        if state.consecutive_wrong >= 2:
            return (Action.REVISE,
                    f"{state.consecutive_wrong} wrong answers in a row on {concept} "
                    f"(mastery {mastery:.0%}), so the agent switches to revision "
                    "before more questions.")
        if state.concept_attempts.get(concept, 0) == 0:
            return (Action.EXPLAIN,
                    f"Starting {concept} at {mastery:.0%} mastery, so the agent "
                    "explains the concept first, then asks an easy question.")
        return (Action.SIMPLIFY,
                f"Mastery of {concept} is {mastery:.0%}, so the agent simplifies "
                "the explanation and asks an easy question.")


class LearningSession:
    """The environment: one playable learning session with the agent.

    Typical UI flow:
        session = LearningSession("struggling", initial_mastery=0.2)
        question = session.get_current_question()
        result = session.submit_answer(choice_index)
        # result has feedback, explanation, next action + reason, state
    """

    def __init__(self, scenario_name="custom", initial_mastery=0.2,
                 mastery_by_concept=None, start_concept_index=0):
        self.scenario_name = scenario_name
        self.agent = AdaptiveLearningAgent()
        self._initial_mastery = initial_mastery
        self._mastery_by_concept = mastery_by_concept
        self._start_concept_index = start_concept_index
        self.reset()

    def reset(self):
        """Restart the session from its initial state."""
        if self._mastery_by_concept:
            mastery = {name: float(self._mastery_by_concept.get(name, self._initial_mastery))
                       for name in CONCEPT_ORDER}
        else:
            mastery = {name: float(self._initial_mastery) for name in CONCEPT_ORDER}
        self.state = AgentState(
            current_concept_index=self._start_concept_index,
            mastery=mastery,
            concept_attempts={name: 0 for name in CONCEPT_ORDER},
        )
        self._apply_decision()
        return self.state.snapshot()

    def _apply_decision(self):
        action, reason = self.agent.decide(self.state)
        # Advancing actually moves to the next concept before serving a question.
        if action is Action.ADVANCE:
            self.state.current_concept_index = min(
                self.state.current_concept_index + 1, len(CONCEPT_ORDER) - 1)
        self.state.current_action = action
        self.state.current_reason = reason
        self.state.difficulty = ACTION_DIFFICULTY[action]
        return action, reason

    def get_current_question(self) -> Question:
        """The question matching the agent's current action/difficulty.

        Selection rotates deterministically through the bank for the concept
        and difficulty, so demos are reproducible.
        """
        concept = CONCEPT_BANK[self.state.current_concept]
        bank = concept.questions[self.state.difficulty]
        index = self.state.concept_attempts[self.state.current_concept] % len(bank)
        return bank[index]

    def get_explanation_text(self) -> str:
        """Explanation matching the current action (simple vs full)."""
        concept = CONCEPT_BANK[self.state.current_concept]
        if self.state.current_action in (Action.SIMPLIFY, Action.REVISE,
                                         Action.EASIER_PRACTICE, Action.EXPLAIN):
            return concept.simple_explanation
        return concept.explanation

    def submit_answer(self, choice_index: int) -> dict:
        """Percept in, state updated, next action decided. Returns feedback."""
        question = self.get_current_question()
        if not 0 <= choice_index < len(question.options):
            raise ValueError(
                f"choice_index must be 0..{len(question.options) - 1}, got {choice_index}")
        state = self.state
        concept = state.current_concept
        was_correct = choice_index == question.correct_index
        action_taken = state.current_action

        # --- update state from the percept ---
        state.attempts += 1
        state.concept_attempts[concept] += 1
        state.last_answer_correct = was_correct
        if was_correct:
            state.correct += 1
            state.score += POINTS[question.difficulty]
            state.consecutive_correct += 1
            state.consecutive_wrong = 0
            state.mastery[concept] = min(
                1.0, state.mastery[concept] + MASTERY_GAIN[question.difficulty])
        else:
            state.consecutive_wrong += 1
            state.consecutive_correct = 0
            state.mastery[concept] = max(
                0.0, state.mastery[concept] - MASTERY_LOSS[question.difficulty])

        # --- agent decides what happens next, from the new state ---
        next_action, next_reason = self._apply_decision()

        record = {
            "concept": concept,
            "difficulty": question.difficulty,
            "question": question.text,
            "chosen_index": choice_index,
            "correct_index": question.correct_index,
            "was_correct": was_correct,
            "action_before": action_taken.value,
            "next_action": next_action.value,
            "next_reason": next_reason,
            "mastery_after": round(state.mastery[concept], 3),
            "score_after": state.score,
            "attempts_after": state.attempts,
            "correct_after": state.correct,
            "accuracy_after": round(state.accuracy, 3),
            "progress_after": round(state.progress, 3),
            "current_concept_after": state.current_concept,
            "difficulty_after": state.difficulty,
        }
        state.history.append(record)
        return {
            "was_correct": was_correct,
            "correct_index": question.correct_index,
            "correct_option": question.options[question.correct_index],
            "explanation": question.explanation,
            "feedback": ("Correct. " if was_correct else "Not quite. ")
                        + question.explanation,
            "action_taken": action_taken.value,
            "next_action": next_action.value,
            "next_reason": next_reason,
            "next_difficulty": state.difficulty,
            "explanation_text": self.get_explanation_text(),
            "state": state.snapshot(),
        }
