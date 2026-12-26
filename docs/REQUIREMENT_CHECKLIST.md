# Requirement Checklist — CSC262 AI Lab Terminal Project (50 marks)

Instructor: Waqas Ali · Deadline: to be announced · Desktop IDE only
(VS Code / PyCharm), no Google Colab or browser notebooks. Same education
domain across prediction, agent simulation and graph database. Datasets are
different from lab demonstrations and are cited in the README.

| Rubric line | Marks | Where it is demonstrated | Viva evidence to show |
|---|---:|---|---|
| Basic prediction: inputs + target explained, suitable test metric, prediction for a new input | 10 | AI Prediction → Classification tab; `ai_models/classification.py` | Inputs/target box, accuracy + macro precision/recall/F1, confusion matrix, preset or edited student → class + probability chart |
| Linear regression on TWO distinct datasets: MAE + R² each, compared | 15 | AI Prediction → Regression A, Regression B, Comparison tabs; `ai_models/regression_score.py`, `ai_models/regression_exam.py` | MAE/RMSE/R² cards, actual-vs-predicted plots, comparison table with scale warning, live predictions |
| Playable game/simulation: agent decides from current state, two situations | 10 | Learning Agent; `agent/learning_agent.py`, `agent/scenarios.py` | Scenario A struggling (20%) vs Scenario B high-performing (80%); state table, action + reason, decision-history chart/trace |
| Graph database: nodes, relationships, properties; 3 meaningful queries incl. multi-hop | 10 | Knowledge Graph; `graph_db/setup.py`, `graph_db/queries.py`, `graph_db/*.cypher` | Schema tables, live connection, initialise (28 nodes / 48 relationships), run Q1 prerequisites, Q2 struggling students, Q3 multi-hop lecture recommendation |
| Original extension: added feature + demonstrated effect | 5 | Learning DNA; `agent/learning_dna.py`, `agent/journey.py` | Your quiz/agent profile, Student A vs B, before/after recommendations changing with performance |
| Submission package | — | Project root | Runnable `.py` source, included datasets + source links/citations, assets, graph setup/query scripts, README setup/run instructions, `run.bat` |

## Suggested viva demo order (about 10 minutes)

1. **Dashboard (30s)** — six sections, marks badges, connected journey.
2. **Lecture Generator (1.5 min)** — topic "Linear Regression", generate,
   show notes/slides/quiz, submit the quiz.
3. **Learning DNA (1 min)** — profile created from that quiz; weak vs
   strong recommendations; before/after.
4. **AI Prediction (3 min)** — classification metrics + leakage exclusion,
   predict with a preset; Regression A and B MAE/R²; comparison warning.
5. **Learning Agent (2 min)** — Scenario A answer wrongly (agent revises),
   Scenario B answer correctly (agent advances); show history trace.
   Optional: Personalised scenario from your quiz profile.
6. **Knowledge Graph (2 min)** — schema, check connection, initialise,
   run Q1/Q2/Q3 live in Neo4j. If Neo4j is unavailable, show the offline
   schema/prerequisite preview and Cypher, and state honestly that live
   rows require the local DBMS.

## Honest limits to state if asked

- Classification enrolment-time task is hard; Logistic Regression baseline
  macro F1 (0.5481) exceeds Random Forest macro F1 (0.5100).
- Lecture generation: 24 built-in multi-subject topics offline with real
  content; any other subject via uploaded slides/PDF (source-labelled).
  Arbitrary-topic generation without upload needs an AI API (future work).
  No OCR for scanned PDFs.
- Zenodo Regression B dataset provenance is limited; one Exam_Score of 101
  is retained and documented.
- Learning-journey profile persists locally in data/journey_profile.json (resettable from the sidebar).
- Student/Teacher mode is a view selector, not authentication.
- Neo4j live execution must be done on the demo laptop with the student's
  own DBMS password in `.env`; results are never faked.
