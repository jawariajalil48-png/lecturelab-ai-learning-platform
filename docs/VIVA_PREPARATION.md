# Viva Preparation — LectureLab (CSC262)

Plain-language answers. Say these in your own words; do not memorise robotically.

## The models
**What does the classification model do?** It predicts which of three
outcomes a student is most likely to have — Dropout, Enrolled or Graduate —
using only information known at enrolment: course, admission grade, age,
previous qualification, parents' education, scholarship, fees status, etc.

**Why Random Forest?** It builds many decision trees on random subsets of
data/features and votes. It handles mixed categorical/numeric data and
non-linear patterns well, and needs little tuning. We compared it with
Logistic Regression as a baseline.

**What is data leakage?** Using information at prediction time that would
not actually be available then. Our dataset contains semester 1 and 2
results; using them to claim "early prediction at enrolment" would be
leakage, so we excluded all 12 semester columns. That is why accuracy is
0.64 and not suspiciously high.

**Training vs testing?** The model learns patterns from the training set
(80%). The test set (20%) is held back and used once to measure performance
on students the model has never seen — like an unseen exam.

**Accuracy, precision, recall, F1?** Accuracy = overall fraction correct.
Precision = when the model predicts a class, how often it is right.
Recall = of the students truly in a class, how many the model finds.
F1 balances precision and recall. Macro F1 averages F1 across classes
equally, which matters because Graduate (2,209) is much bigger than
Enrolled (794). Our Random Forest macro F1 is 0.51; Enrolled is hardest
(F1 0.16) because "still enrolled" is an in-between state.

**Why did Logistic Regression beat Random Forest on macro F1?** It predicts
the small Enrolled class more often, so its per-class balance is better,
even though its overall accuracy is lower (0.57 vs 0.64). We report both
honestly and did not tune on the test set.

**What is Linear Regression?** It fits a straight-line equation:
target = intercept + coefficient₁×feature₁ + … Each coefficient says how
much the target changes when that feature increases by one unit, other
things equal.

**MAE and R²?** MAE is the average absolute error in the target's own
units: 0.75 grade points for G3, 0.45 marks for Exam_Score. R² is the
share of variance explained: 0.86 and 0.77. MAE cannot be compared across
the two models because the scales differ (0–20 vs ~55–101); R² can.

**Why Portuguese-only?** 382 students appear in both Maths and Portuguese
files. Combining them could put the same student in train and test,
inflating the score. Portuguese alone (649) is clean.

**G1/G2 — is that leakage?** No, because our stated prediction point is
after the second-period grade. It would only be leakage if we claimed to
predict on day one. G2's coefficient is +0.87, which makes sense.

**Exam_Score 101?** Exactly one record out of 6,607 has 101; the README
documents it. We kept it unchanged and documented it instead of silently
deleting it. One row cannot materially change MAE/R².

**Missing values?** Only three categorical columns, real counts 78/90/67
(the README's 78/78/78 is wrong). We treat missing as its own "Missing"
category inside the pipeline, fitted on training data only.

## The agent
**State, percepts, actions?** State = what the agent knows: current
concept, mastery, score, attempts, progress, difficulty. Percepts = what
it observes: the student's answers and performance. Actions = simplify,
explain, easier practice, revise, normal question, advanced question,
advance. Goal = raise mastery.

**How does it decide?** Transparent rules on current mastery: below 0.35
explain/simplify (revise after repeated mistakes), 0.35–0.55 easier
practice, 0.55–0.75 normal questions, 0.75–0.85 advanced, 0.85+ with a
correct streak advance to the next concept. Same state → same decision;
different state → different action. It is not a fixed sequence: answer
wrongly in the high-performing scenario and it steps back down.

## Neo4j graph database
**Why a graph database?** Our data is mostly relationships: students
struggle with concepts, concepts require prerequisites, lectures cover
concepts. In a relational database that needs many joins; in Neo4j the
relationships are stored directly and traversed.

**Nodes and relationships?** Nodes are entities (Student, Concept,
Lecture…) with properties (id, name, difficulty, score). Relationships
are typed, directed connections (STRUGgLES_WITH, REQUIRES, COVERS…),
also with properties like score and attempts.

**Multi-hop query?** It follows several relationships in one query:
Student → STRUGGLES_WITH → Concept → REQUIRES → prerequisite Concept
← COVERS ← Lecture, recommending lectures for prerequisites the student
has not mastered. Four relationship types in one traversal.

**Are results hardcoded?** No. The app connects to Neo4j, runs
parameterised Cypher, and displays whatever rows come back. If Neo4j is
off, it shows setup instructions instead of fake results.

## Learning DNA (original extension)
**What is original?** The required components predict outcomes and adapt
questions. Learning DNA builds a persistent per-student profile —
mastered/weak concepts, attempts, progress, recommended difficulty — and
turns it into personalised recommendations. Weak student: simple
explanations, beginner revision of the weakest concept first. Strong
student: advanced problems and advance. Change the scores and the
recommendations genuinely change; the before/after demo proves it.

## Lecture Generator
**How does it work without an LLM?** For uploads, it extracts real text
and headings with pypdf/python-pptx and builds notes/slides/script/quiz
from that material, labelling source content vs supplementary template
content. For a topic alone, a structured template generates the package.
It never claims template text came from your uploaded lecture, and a
scanned PDF with no text layer is reported as needing OCR.

## Likely questions
- *Why is classification accuracy only 64%?* Enrolment-time information
  only; no semester results. Honest early prediction is hard, and Enrolled
  is ambiguous. A leaky model would score higher and prove nothing.
- *Which regression is better?* By R², Regression 1 (0.86 vs 0.77). MAE
  values are in different units and cannot be compared directly.
- *What if Neo4j is not running in the demo?* The page explains setup and
  shows the Cypher; start Neo4j Desktop first (see demonstration guide).
- *Is the agent really intelligent?* It is a transparent rule-based agent:
  it perceives answers, maintains state, and selects actions by that state
  toward a goal. That is the textbook agent model, and every decision
  shows its reason.
- *Where do datasets come from / licences?* UCI 697 and 320 (CC BY 4.0),
  Zenodo 18338186 (CC BY 4.0). Citations are in the README. The Zenodo
  dataset's provenance is limited and we state that openly.
