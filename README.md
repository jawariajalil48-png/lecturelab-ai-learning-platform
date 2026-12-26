# LectureLab — AI-Powered Lecture Generation and Personalized Learning System

*From learning material to a complete learning experience.*

COMSATS University Islamabad · Department of Software Engineering ·
CSC262 Artificial Intelligence · AI Lab Terminal Project, Fall 2026 ·
Instructor: Waqas Ali · Total marks: 50 · Deadline: to be announced

Submitted by (equal partners): Gul-I-Hina (SP25-BSE-015) · Jawaria Jalil (SP25-BSE-023)

LectureLab turns a topic or uploaded lecture material (PDF/PowerPoint) into a
complete learning package, predicts academic outcomes with real trained
models, adapts practice to each student with an intelligent agent, organises
educational knowledge in a Neo4j graph, and personalises recommendations
through Learning DNA. It runs locally in Python/Streamlit from a desktop IDE
(VS Code/PyCharm). No Google Colab, no notebooks, no paid API.

**Connected flow:** Lecture Generator quiz → Learning DNA profile →
Adaptive Agent starting mastery → Knowledge Graph recommendation.
(The profile is saved locally in data/journey_profile.json and restored on restart; use Reset journey in the sidebar to clear it.)

## Six sections
1. **Dashboard** — hero, metric cards, requirement map, learning journey.
2. **Lecture Generator** — built-in multi-subject offline lecture library
   (24 topics: AI/CS, Biology, Chemistry, Physics, Mathematics) or
   PDF/PPTX upload for any subject. Student mode: complete study notes
   first. Teacher mode: full lecture plan, timed script and slides first.
   Real content per topic: definition, intuition, key terms, steps,
   formula, worked example, labelled diagram, quiz with answers,
   exercises with model answers; themed navy/teal/gold PPTX ready to present. Teacher mode adds a Quiz Generator (MCQ/Objective/Subjective, CLO + Bloom tags, marks, quiz paper + answer key downloads); Student mode has Practice Quiz only. No internet
   or API key needed.
3. **AI Prediction** — classification + two Linear Regressions in tabs,
   with labelled dropdown forms, presets, metrics and charts, plus a
   **Model Evidence** tab (model comparison, cross-validation, tuning,
   per-class/residual/error analysis from `metrics.json`).
4. **Learning Agent** — playable Adaptive Learning Agent: Scenario A
   struggling, Scenario B high-performing, plus a Personalised scenario
   from your quiz profile; state table and decision-history trace.
5. **Knowledge Graph** — offline schema/prerequisite preview plus live
   Neo4j setup and three Cypher queries.
6. **Learning DNA** — your session profile first, then weak-vs-strong and
   before/after demonstrations.

## Instructor requirements (50 marks)
| Requirement | Marks | Implementation |
|---|---:|---|
| Basic prediction model | 10 | Classification comparison (Dummy/Logistic/Decision Tree/Random Forest/HistGradientBoosting), UCI 697, enrolment-time features only, CV-selected deployed model, new-student probabilities |
| Two Linear Regression models | 15 | UCI 320 Portuguese G3 + Zenodo Exam_Score; MAE + R² each, compared with scale warning |
| Playable agent simulation | 10 | Adaptive Learning Agent, state-based decisions, 2 scenarios + personalised |
| Neo4j graph database | 10 | 28 nodes, 48 relationships, properties, 3 parameterised queries (1 multi-hop) |
| Original extension | 5 | Learning DNA personalised recommendations with before/after effect |

Full mapping: `docs/REQUIREMENT_CHECKLIST.md` and
`docs/REQUIREMENT_MAPPING.md`. Changes in this version:
`docs/CHANGES_IMPROVED.md`.

## Datasets, licences, preprocessing, results
Datasets are included in `data/` and are different from lab demonstrations.
1. **Classification** — Realinho et al. (2021), *Predict Students' Dropout
   and Academic Success*, UCI 697, DOI 10.24432/C5MC89, CC BY 4.0.
   Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
   4,424 rows, semicolon CSV with BOM, column names stripped. 24
   enrolment-time features; 12 semester-performance columns excluded to
   prevent leakage. Stratified 80/20 split, one-hot + scaling inside the
   pipeline. Models compared by stratified 5-fold CV on the training set
   (these are cross-sectional student records, not a time series, so a
   chronological split would be wrong), top 3 tuned on training data only,
   deployed by the one-standard-error rule on CV macro F1. Untuned:
   Dummy macro F1 0.2221, Logistic Regression 0.5481 (accuracy 0.5718),
   Decision Tree 0.4585, Random Forest 0.5100 (accuracy 0.6407),
   HistGradientBoosting 0.5339. Tuned CV macro F1: Logistic 0.5695,
   HistGradientBoosting 0.5721, **Random Forest 0.5834 (deployed;
   max_depth 14, max_features 0.3, min_samples_leaf 2) — test accuracy
   0.6000, macro F1 0.5510, per-class F1 Dropout 0.6125 / Enrolled
   0.3456 / Graduate 0.6949.** Full tables: `ML_EXPERIMENTS.md`.
2. **Regression A** — Cortez & Silva (2008), *Student Performance*, UCI 320,
   CC BY 4.0. Source: https://archive.ics.uci.edu/dataset/320/student+performance
   Portuguese file only (649 rows; 382 students overlap with Maths, so
   files are not combined). Target G3 (0–20), prediction after G2.
   **Deployed Linear Regression: MAE 0.7484 grade points, RMSE 1.1798,
   R² 0.8573** (CV MAE 0.8502). Dummy mean/median, Ridge, Decision Tree, Random Forest
   and HistGradientBoosting are compared in `ML_EXPERIMENTS.md`; G1/G2 are
   prior-period grades, legitimate for the after-G2 prediction point, and
   a no-G1/G2 sensitivity model (test MAE 2.0826, R² 0.2134) quantifies
   predicting earlier.
3. **Regression B** — Yu (2026), *Student Performance Factors*, Zenodo
   18338186, DOI 10.5281/zenodo.18338186, CC BY 4.0.
   Source: https://zenodo.org/records/18338186
   6,607 rows, target Exam_Score. Missing categoricals (real counts
   78/90/67) handled as an explicit Missing category. One Exam_Score of
   101 is kept unchanged and documented. Provenance is limited; see
   `docs/PHASE2_REPORT.md`. **Deployed Linear Regression: MAE 0.4499
   marks, RMSE 1.8034, R² 0.7699** (CV MAE 0.5081), essentially tied with tuned Ridge
   (CV MAE 0.508) and ahead of tree/boosting comparisons; no input is
   derived from Exam_Score. MAE units differ between regressions because
   target scales differ.

All metrics are computed from held-out test predictions (seed 42) by
`python -m ai_models.train_all`, which writes `metrics.json`,
`ML_EXPERIMENTS.md`, plots in `assets/plots/` and trained artifacts in
`ai_models/saved/` (deployed classification + both Linear Regressions;
the untuned comparison Random Forest artifact is regenerated on retrain
and is not shipped, as nothing loads it).
Comparison/tuning use 5-fold CV on the training set only; the test set is
evaluated once. XGBoost is not installed and was not added as a
dependency; HistGradientBoosting covers boosted trees.

## Adaptive agent
State: concept, mastery, score, attempts, progress, difficulty.
Percepts: student answers/performance. Actions: simplify, explain, easier
practice, revise, normal/advanced question, advance. Transparent mastery
thresholds choose the action and display the reason. Scenarios: struggling
student (20% mastery), high-performing student (80%), personalised from
your quiz profile, with reset and a decision-history trace.

## Neo4j knowledge graph
Nodes: Student, Teacher, Course, Lecture, Concept, Quiz, Question.
Relationships: ENROLLED_IN, TEACHES, CONTAINS, COVERS, REQUIRES, HAS_QUIZ,
CONTAINS_QUESTION, STRUGGLES_WITH, MASTERED — with IDs, difficulty, scores
and dates. Queries (`graph_db/queries.cypher`): (1) prerequisites for a
concept, (2) students struggling with a concept, (3) multi-hop lecture
recommendation: Student → STRUGGLES_WITH → Concept → REQUIRES →
prerequisite ← COVERS ← Lecture.

## Learning DNA
Profile from quiz scores, mastered/weak concepts, attempts and progress;
recommended difficulty and prioritised recommendations. Weak students get
beginner revision of their weakest concept; strong students get advanced
problems and progression. Before/after demo included in the app.

## Project structure
```
LectureLab/
  app.py  config.py  requirements.txt  README.md  .env.example
  run.bat  run.ps1  .streamlit/config.toml
  pages/       dashboard, lecture_generator, ai_prediction,
               learning_agent, knowledge_graph, learning_dna, ui
  ai_models/   classification, regression_score, regression_exam,
               evaluation, experiments, form_options, train_all, saved/
  metrics.json  ML_EXPERIMENTS.md   (generated model evidence)
  assets/plots/                     (generated experiment plots)
  agent/       learning_agent, scenarios, learning_dna, journey
  graph_db/    connection, setup, queries, schema_info,
               schema/setup/queries .cypher
  generator/   pdf/ppt processors, content generator, exports
  data/        classification/, regression_score/, regression_exam/,
               download_datasets.py, inspect_datasets.py
  assets/  exports/  tests/  docs/  screenshots/
```

## Installation and running

Requires **Python 3.12** (pinned packages are verified on 3.12; avoid beta
Pythons) and VS Code or PyCharm.

### Easiest on Windows
Extract the ZIP, open the **LectureLab** folder (the one containing
`app.py` — if you see `LectureLab/LectureLab`, open the inner one), then
double-click **`run.bat`**. It creates `.venv` with `py -3.12`, installs
the pinned requirements, and starts the app at http://localhost:8501.
If Streamlit asks for an email in the terminal, press Enter (leave blank).

### Manual VS Code steps (Windows PowerShell)
Open the LectureLab folder in VS Code, then **Terminal → New Terminal**
and paste one by one:
```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```
The execution-policy command applies only to that terminal window.
Command Prompt alternative: `.venv\Scripts\activate.bat`.
macOS/Linux: `python3.12 -m venv .venv`, `source .venv/bin/activate`,
then the same pip/streamlit commands.
Datasets are included; `python data/download_datasets.py` re-downloads
them from the official sources if ever needed.

## Neo4j configuration (live graph queries)
1. Install **Neo4j Desktop** (free) from neo4j.com.
2. Create a local DBMS and set its password yourself — never share it.
3. Start the DBMS (default `bolt://localhost:7687`, user `neo4j`).
4. Copy `.env.example` to `.env` in the project root and set
   `NEO4J_PASSWORD` to your password. Never commit `.env`.
5. Restart LectureLab, then Knowledge Graph → **Check connection** →
   **Initialise graph** → run Queries 1, 2 and 3.
Without Neo4j, the page shows the schema, an offline prerequisite
preview and the Cypher — never fake results.

## Tests
```powershell
python -m unittest discover -s tests -v
```
The suite covers models, leakage safeguards, ML experiments/deployed
artifacts, agent scenarios, graph queries/schema, generator
extraction/exports/difficulty, Learning DNA, journey flow and
prediction-form metadata. Latest run (26 Dec 2026): **91 tests, all
passing** (77.572 s).

## Demonstrating each requirement
Follow `docs/REQUIREMENT_CHECKLIST.md` (viva order) and
`docs/DEMONSTRATION_GUIDE.md`. Viva answers: `docs/VIVA_PREPARATION.md`.
Report: `docs/LectureLab_Report.pdf` (52 pages, 77 figures, 19 tables;
also `docs/PROJECT_REPORT.md`). Screenshots: `screenshots/` (report
figures, incl. Model Evidence) and `docs/SCREENSHOTS_CHECKLIST.md`.

## Known limitations
- Enrolled class is hard to predict at enrolment time (deployed per-class
  F1 0.3456); untuned Logistic macro F1 exceeded untuned Random Forest,
  and tuning/CV selection reversed that ranking (all reported in
  `ML_EXPERIMENTS.md`).
- Topic generation covers the 24 built-in library topics offline; any
  other subject/topic works by uploading slides/PDF (extraction-based).
  Arbitrary-topic generation without an upload would need an AI API
  (internet) and is future work. Scanned PDFs need OCR, not implemented.
- Zenodo dataset provenance is limited; one Exam_Score of 101 is retained.
- Neo4j live queries require a locally running Neo4j DBMS.
- Learning-journey profile is saved locally (data/journey_profile.json, concept scores only, resettable); Student/Teacher mode is a
  view selector, not authentication.
