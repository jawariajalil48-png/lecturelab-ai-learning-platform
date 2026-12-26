# LectureLab — Final Completion Report

Date: 2026-12-26 (ML-evidence edition).

## Implemented
- Six-section Streamlit app (Dashboard, Lecture Generator, AI Prediction,
  Learning Agent, Knowledge Graph, Learning DNA), Student/Teacher mode.
- Classification: Random Forest, enrolment-time features, leakage excluded,
  baseline comparison, confusion matrix, live prediction form.
- Regression A (Portuguese G3) and Regression B (Zenodo Exam_Score):
  Linear Regression, MAE/R², actual-vs-predicted, comparison, live forms.
- Adaptive Learning Agent: state/percepts/actions, two playable scenarios,
  reset, decision reasons.
- Neo4j graph: connection handling, parameterised setup (28 nodes,
  48 relationships), schema/setup/queries Cypher, three queries incl.
  genuine multi-hop. Live execution requires local Neo4j (not available
  in the build environment; no results faked).
- Learning DNA: profiles, differing recommendations, before/after demo.
- Lecture Generator: topic/PDF/PPTX, notes/slides/script/diagram/quiz/
  exercises, DOCX/PDF/PPTX downloads, source vs supplementary labelling.
- Docs: README, project report, requirement mapping, viva preparation,
  demonstration guide, screenshots checklist, phase reports.

## Tests performed
- Full suite: 91 tests, all passing, 77.572 s on 26 Dec 2026
  (`python -m unittest discover -s tests`).
- All six app sections rendered via Streamlit AppTest with no exceptions;
  AI Prediction displayed the real metrics.
- App started headless and served HTTP 200 at localhost:8765.

## Actual model metrics (seed 42, 80/20)
- Classification: 5 models compared by stratified 5-fold CV on training
  data, top 3 tuned; deployed tuned Random Forest (max_depth 14,
  max_features 0.3, min_samples_leaf 2) by the one-standard-error rule:
  CV macro F1 0.5834, test accuracy 0.6000, macro F1 0.5510
  (untuned RF accuracy 0.6407 / macro F1 0.5100; Logistic baseline
  macro F1 0.5481). Full evidence: ML_EXPERIMENTS.md / metrics.json.
- Regression A (deployed Linear): MAE 0.7484, RMSE 1.1798, R² 0.8573.
- Regression B (deployed Linear): MAE 0.4499, RMSE 1.8034, R² 0.7699.

## Neo4j execution status
Code, Cypher and graceful failure verified by tests. Live execution not
performed in the build environment (no Neo4j server/password there).
Remaining action for the student: install Neo4j Desktop, create/start a DBMS with
her own password, put it in `.env`, then Knowledge Graph → Check
connection → Initialise graph → run the three queries.

## Run the finished project
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Tests: `python -m unittest discover -s tests -v`
Retrain models/charts: `python -m ai_models.train_all`

## Live demonstration
Follow `docs/DEMONSTRATION_GUIDE.md` (~10 minutes, all five requirements).

## Unresolved limitations
Enrolled-class weakness; 24-topic offline library (other subjects via upload); Zenodo
provenance; Neo4j local install required; mode selector is not auth.
The student's laptop OS/IDE/Python, Neo4j status and deadline still to confirm.


## Improved build (GUI + connected flow)

- Academic theme, hero dashboard, marks badges, section cards and journey panel.
- Prediction forms use labelled dropdowns, data-derived numeric ranges, presets,
  probability chart and Random Forest impurity feature importance.
- Lecture quiz -> session learning profile -> Learning DNA / personalised agent
  start / Knowledge Graph recommended concept.
- Agent history chart/table and decision-reason trace; graph offline schema and
  prerequisite preview with honest not-connected state (no fake Neo4j results).
- Lecture Generator difficulty selector (Beginner/Intermediate/Advanced;
  3/5/8 quiz questions) and upload page/slide metadata.
- Pinned requirements, `run.bat`/`run.ps1`, requirement checklist and updated
  demonstration/screenshot guides.
- Verification: Python 3.12 venv, pinned install succeeded, 66 unit tests OK,
  Streamlit AppTest rendered all six sections with no exceptions (including
  generator quiz, agent answer, presets and all three predictions), headless
  Streamlit server returned HTTP 200.
- Still not done here: live Neo4j execution (needs the student's own Neo4j
  Desktop + password in `.env`) and screenshots from the student's laptop.
- Identity: partners confirmed by Jawaria — Jawaria Jalil (SP25-BSE-023)
  and Gul-I-Hina (SP25-BSE-015), equal partners, named in README, project
  report and the LectureLab report cover.
