# LectureLab — Architecture (Milestone 1)

**Course:** CSC262 Artificial Intelligence, COMSATS University Islamabad,
Department of Software Engineering. **Instructor:** Waqas Ali. **Total:** 50 marks.
**Tagline:** From learning material to a complete learning experience.

## How the 50 marks map to modules (nothing decorative)

| Requirement | Marks | Module(s) | Live demo |
|---|---|---|---|
| Basic prediction model | 10 | `ai_models/classification.py` | Train/test metrics + predict a new student |
| Two Linear Regression models, two datasets | 15 | `ai_models/regression_score.py`, `ai_models/regression_exam.py` | MAE/R² + actual-vs-predicted + new prediction, comparison page |
| Playable game/simulation, state-based agent | 10 | `agent/learning_agent.py`, `agent/environment.py`, `agent/scenarios.py` | Two playable scenarios, state + action + reason shown |
| Graph database, 3 queries, one multi-hop | 10 | `graph_db/` (`connection.py`, `graph_setup.py`, `queries.py`, `schema.cypher`) | Setup script + 3 parameterised Cypher queries run live |
| One original feature, effect demonstrated | 5 | Learning DNA (`pages/learning_dna.py`, fed by agent + graph + quiz results) | Two students, visibly different recommendations |

Lecture generation (notes, slides, script, diagrams, quizzes, exercises) is the
product shell that makes all five components one coherent education system;
it is not itself a marks component, so it must never crowd out the five above.

## Design decisions recorded at Milestone 1

1. **Local-first, desktop IDE.** Python `.py` files only, run with
   `streamlit run app.py` from VS Code/PyCharm. No Colab, no notebooks.
2. **No mandatory LLM / paid API.** Lecture generation starts as a modular
   template + extractive engine (`generator/content_generator.py`) behind a
   clean interface, so a cloud LLM can be plugged in later only if course
   rules and access permit. Uploaded material is never padded with invented
   facts; source-derived vs supplementary content is labelled.
3. **Honest prediction timing (leakage).**
   - Classification: primary model uses only enrolment-time features
     (excludes 1st/2nd-semester curricular-unit results) so "early warning"
     is a true claim. A clearly-labelled comparison may show what semester
     data adds — it must not be presented as an early prediction.
   - Regression 1: G1/G2 are earlier-period grades; the model predicts the
     final grade *after* G2 exists. Stated everywhere it is shown.
4. **Reproducibility.** Fixed random seed (42) everywhere, stratified split
   for classification, preprocessing fitted on training data only
   (sklearn `Pipeline` + `ColumnTransformer`), trained models saved with
   joblib to `models/`.
5. **Neo4j is real or it is reported broken.** Parameterised Cypher, setup
   script, graceful connection error. No hardcoded query results, ever.
   Credentials come from environment variables / `.env` (git-ignored),
   never from source code, never shared in chat.
6. **Auth is demo-only.** Role selection (Student/Teacher) with local SQLite
   profiles; documented as not secure authentication.
7. **Metrics are computed, never typed.** Every number in the UI/report is
   produced by running the code on the test set.

## Data flow

Topic/PDF/PPTX → `generator/` extraction → structured lecture package →
SQLite (`database/`) + exports (DOCX/PPTX/PDF) → quiz results + agent state →
Learning DNA profile → Neo4j knowledge graph (concepts, prerequisites,
struggles/mastery) → personalised recommendations back into the agent.
Prediction models are independent modules surfaced in their own dashboards
and referenced (not faked) from the student dashboard.

## Folder layout

Simplified per final instructions (2026-12-19): six sections only
(Dashboard, Lecture Generator, AI Prediction, Learning Agent, Knowledge
Graph, Learning DNA), student/teacher mode selector, no complicated
authentication or admin dashboards. Structure: `app.py`, `pages/` (6),
`ai_models/`, `agent/`, `graph_db/`, `generator/`, `data/`, `tests/`,
`exports/`, `assets/`, plus `docs/` for reports. Phases 1-8 replace the
earlier 10-milestone plan; see PHASE1_REPORT.md.
