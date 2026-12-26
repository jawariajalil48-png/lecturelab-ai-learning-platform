# LectureLab — AI-Powered Lecture Generation and Personalized Learning System

**Course:** CSC262 Artificial Intelligence
**University:** COMSATS University Islamabad, Department of Software Engineering
**Instructor:** Waqas Ali
**Submitted by (equal partners):** Jawaria Jalil (SP25-BSE-023) · Gul-I-Hina (SP25-BSE-015)
**Date:** [Submission date]

## 1. Introduction
LectureLab transforms learning material into a complete learning
experience. From a topic or an uploaded PDF/PowerPoint lecture it generates
study notes, presentation slides with speaker notes, a teaching script, a
concept diagram, a scored quiz and exercises. Around that core it
demonstrates the five CSC262 AI requirements in one coherent education
system: outcome prediction, two regression models, an adaptive agent, a
Neo4j knowledge graph, and an original personalisation extension.

## 2. Problem statement
Students receive lecture material in forms that are hard to revise from,
teachers repeat preparation work, and neither side gets early, honest
signals about who may struggle or what to study next. Existing tools treat
content, prediction and practice as separate problems.

## 3. Objectives
Generate complete learning packages from topics and documents; predict
student outcomes without data leakage; estimate scores with two distinct
regression datasets; adapt practice through a state-based agent; organise
concepts, prerequisites and struggles in a graph database; personalise
recommendations per student. Everything runs locally in Python.

## 4. Proposed solution and architecture
Six Streamlit sections — Dashboard, Lecture Generator, AI Prediction,
Learning Agent, Knowledge Graph, Learning DNA — with a Student/Teacher
mode selector. Modular Python packages: `ai_models/` (scikit-learn
pipelines), `agent/` (agent, scenarios, Learning DNA), `graph_db/`
(Neo4j connection, setup, queries, Cypher scripts), `generator/`
(pypdf/python-pptx extraction, 24-topic multi-subject offline knowledge-pack library, DOCX/PDF/PPTX
exports), `pages/` (UI), `data/`, `tests/`, `docs/`. Preprocessing lives
inside sklearn pipelines fitted on training data only. Secrets come from
environment variables/`.env`, never source code.

## 5. Technologies
Python, Streamlit, pandas, NumPy, scikit-learn, Matplotlib, joblib, pypdf,
python-pptx, python-docx, Neo4j Python driver. Local desktop IDE; no
Colab, notebooks, paid APIs or cloud services.

## 6. Datasets
- UCI 697 Predict Students' Dropout and Academic Success (Realinho et al.
  2021, DOI 10.24432/C5MC89, CC BY 4.0): 4,424 rows, 36 features, target
  Target (Dropout/Enrolled/Graduate), semicolon CSV with BOM.
- UCI 320 Student Performance (Cortez & Silva 2008, CC BY 4.0): Portuguese
  file only, 649 rows, target G3 (0–20). Maths not combined because 382
  students appear in both files.
- Zenodo 18338186 Student Performance Factors (Yu 2026, DOI
  10.5281/zenodo.18338186, CC BY 4.0): 6,607 rows, 20 columns, target
  Exam_Score. Provenance is limited and stated openly; one Exam_Score of
  101 is retained and documented; real missing counts are 78/90/67.

## 7. Classification model (10 marks)
Dummy, Logistic Regression, Decision Tree, Random Forest and
HistGradientBoosting compared on 24 enrolment-time features; 12
semester-performance columns excluded to prevent leakage. Stratified
80/20 split (train 3,539, test 885); comparison and tuning by stratified
5-fold CV on the training set only (cross-sectional data, not a time
series, so no chronological split). Untuned test macro F1: Dummy 0.2221,
Logistic 0.5481, Decision Tree 0.4585, Random Forest 0.5100 (accuracy
0.6407), HistGradientBoosting 0.5339. Tuned CV macro F1: Logistic 0.5695,
HistGradientBoosting 0.5721, Random Forest 0.5834. Deployed by the
one-standard-error rule: tuned Random Forest (max_depth 14,
max_features 0.3, min_samples_leaf 2), test accuracy 0.6000, macro F1
0.5510, per-class F1 Dropout 0.6125 / Enrolled 0.3456 / Graduate 0.6949.
Full evidence: `ML_EXPERIMENTS.md`, `metrics.json`, Model Evidence tab.
User-entered students receive a predicted class, probabilities and a
plain-language explanation.

## 8. Regression models (15 marks)
Both deployed models are explicitly Multiple Linear Regression with
one-hot encoding and 80/20 splits; Dummy mean/median, Ridge, Decision
Tree, Random Forest and HistGradientBoosting are compared by 5-fold CV
on the training set (see `ML_EXPERIMENTS.md`).
Regression A (G3, after G2 exists): MAE 0.748 grade points, RMSE 1.180,
R² 0.857, CV MAE 0.850; strongest coefficient G2 (+0.866); without
G1/G2 test MAE rises to 2.083 (R² 0.213). Regression B (Exam_Score,
Missing-category handling): MAE 0.450 marks, RMSE 1.803, R² 0.770,
CV MAE 0.508, essentially tied with tuned Ridge. Residual plots,
permutation importance and error analysis are in the app Model Evidence
tab and `assets/plots/`; MAE units differ because target scales differ,
so R² is the cross-model comparison.

## 9. Adaptive Learning Agent (10 marks)
Environment: learning session over four concepts with easy/normal/advanced
question banks. State: concept, mastery, score, attempts, progress,
difficulty. Percepts: answers and performance. Actions: simplify, explain,
easier practice, revise, normal/advanced question, advance — chosen by
transparent mastery thresholds with the reason displayed. Struggling
(20% mastery) and high-performing (80%) scenarios are playable with reset,
and decisions demonstrably depend on current state.

## 10. Neo4j knowledge graph (10 marks)
28 nodes (Student, Teacher, Course, Lecture, Concept, Quiz, Question) and
48 relationships (ENROLLED_IN, TEACHES, CONTAINS, COVERS, REQUIRES,
HAS_QUIZ, CONTAINS_QUESTION, STRUGGLES_WITH, MASTERED) with meaningful
properties and unique-id constraints. Parameterised Cypher queries:
prerequisites for a concept; students struggling with a concept; and a
multi-hop recommendation traversing STRUGGLES_WITH → REQUIRES → COVERS
(plus CONTAINS) to lectures covering unmastered prerequisites. Live
execution requires a local Neo4j DBMS; the app handles connection failure
gracefully and never fabricates results.

## 11. Learning DNA original extension (5 marks)
A per-student profile (mastered/weak concepts, attempts, progress,
recommended difficulty) generates prioritised recommendations. Weak
students receive beginner revision of their weakest concept; strong
students receive advanced problems and progression. The before/after
demonstration shows recommendations changing as the same student improves
— personalisation beyond the required models, agent and graph.

## 12. Lecture generator
PDF text/headings via pypdf, PowerPoint text/structure via python-pptx.
Upload-based packages are built from extracted material with source and
supplementary content labelled separately; quiz questions are derived from
source sentences where possible. Topic-only generation is an honestly
built-in knowledge pack with real content. Exports: notes DOCX/PDF, slides PPTX with
speaker notes, script DOCX, quiz+exercises DOCX with answer key. Scanned
PDFs are reported as needing OCR.

## 13. Testing
55 unit tests pass, covering dataset loading, leakage safeguards, metrics,
predictions and invalid input; both agent scenarios, state-dependent
actions and reset; graph query parameterisation, multi-hop structure and
graceful connection failure; generator topic/PDF/PPTX paths, invalid
uploads and re-openable exports; Learning DNA recommendation differences.
All six app sections were rendered and verified, and the app starts
locally with `streamlit run app.py`.

## 14. Limitations
Enrolled-class prediction at enrolment time is weak; template generation
covers 24 built-in topics; other subjects need an upload (arbitrary-topic
generation would need an AI API, future work); Zenodo provenance is limited;
Neo4j requires local installation; mode selection is not authentication.

## 15. Conclusion
LectureLab satisfies all five CSC262 requirements with genuine, tested,
locally runnable implementations, honest metrics and documented
limitations, integrated into one educational product ready for live
demonstration.

## References
- Realinho, V. et al. (2021). Predict Students' Dropout and Academic
  Success. UCI Machine Learning Repository. DOI: 10.24432/C5MC89.
- Cortez, P. & Silva, A. M. G. (2008). Using data mining to predict
  secondary school student performance. UCI Machine Learning Repository.
- Yu, C. (2026). Student Performance Factors. Zenodo.
  DOI: 10.5281/zenodo.18338186.
