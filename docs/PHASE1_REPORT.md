# LectureLab — Phase 1 report (setup, datasets, architecture)

Date: 2026-12-19. Status: Phase 1 complete except one dataset file (see
Problem 1). **No models, agent, graph or UI built yet — waiting for approval
before Phase 2**, as instructed.

## Instructor requirements confirmed
CSC262 Artificial Intelligence, COMSATS University Islamabad, instructor
Waqas Ali, 50 marks: basic prediction 10, two Linear Regressions 15, playable
agent simulation 10, Neo4j graph database 10, original extension 5. Local
desktop IDE, Python `.py` files, no Colab/notebooks, live demonstration,
submit source + datasets/source links + graph scripts + README.

Application simplified per final instructions to **six sections only**:
Dashboard, Lecture Generator, AI Prediction, Learning Agent, Knowledge
Graph, Learning DNA, with a student/teacher mode selector. No complicated
authentication, no admin dashboards, no cloud services.

## Environment inspected
- Build machine: Python 3.12.3, pip 24.0.
- Initially missing: scikit-learn, Streamlit, pypdf, python-pptx, neo4j
  driver, joblib. All pinned in `requirements.txt` and now installed into
  the project `.venv`; import check passed 2026-12-19: streamlit 1.68.0,
  pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2,
  plotly 7.2.0, joblib 1.6.0, pypdf 7.4.2, python-pptx 1.0.2,
  python-docx 1.2.0, neo4j 6.4.1.
- Gul's laptop OS/IDE/Python version and Neo4j Desktop availability: still
  to confirm. Neo4j itself is free (Desktop/Community); no paid service,
  API or account is needed for any phase. GitHub optional, nothing created
  or published.

## Datasets — downloaded and inspected

### 1. Classification — UCI 697 (Dropout / Enrolled / Graduate)
- Official page verified: 4,424 instances, 36 features, target `Target`,
  no missing values, CC BY 4.0, `data.csv` 520.7 KB.
- Page confirms enrolment-time data is mixed with end-of-semester-1/2
  performance → primary model will use enrolment-time features only, so
  "early prediction" is a true claim; semester features only as a labelled
  comparison.
- **File not yet downloaded in this environment** (Problem 1 below).
  Column-level inspection happens as soon as the file lands; the download
  script already points at the official archive.

### 2. Regression 1 — UCI 320 Student Performance — DOWNLOADED ✔
- Downloaded from the official dataset page (39.8 KB archive, CC BY 4.0).
- Contents verified by running `data/inspect_datasets.py`:
  - `student-por.csv`: **649 rows × 33 columns**, 0 missing, 0 duplicates,
    target `G3` mean 11.91, range 0–19 (15 students with G3 = 0).
  - `student-mat.csv`: **395 rows × 33 columns**, 0 missing, 0 duplicates,
    `G3` mean 10.42, range 0–20 (38 students with G3 = 0).
  - 17 categorical + 16 numeric columns; semicolon-separated.
  - `student.txt` confirms **382 students belong to both files** — so
    combining them (1,044 rows) risks the same student in train and test.
    Recommendation stands: Portuguese-only (649) for Regression 1.
  - G1/G2 are earlier-period grades; prediction point is after G2.

### 3. Regression 2 — Zenodo 18338186 Student Performance Factors — DOWNLOADED ✔
- CSV + README downloaded from the official record; **MD5 checksums match
  the record exactly** (CSV `b4a4c6ce…`, README `30136621…`).
- Licence on the record: **CC BY 4.0**, Copyright (C) 2026 Yu Chao — so the
  CSV may be submitted with attribution. (The README file itself contains
  no licence/provenance section and ends mid-quick-start.)
- Verified by inspection: **6,607 rows × 20 columns**, 0 duplicates,
  7 numeric (incl. target) + 13 categorical, target `Exam_Score`
  mean 67.24, range **55–101**.
- **Exam_Score = 101 investigated:** exactly **1 row** (index 1525) has 101;
  1 row has 100; the rest are ≤ 99. The README documents the 101 maximum
  but gives no explanation. Decision for Phase 2, to be documented with its
  effect: keep the row as-is (one row in 6,607 cannot materially move MAE/R²)
  and state this in the report — no silent edit or deletion.
- **README discrepancy found:** README claims 78 missing in each of
  Teacher_Quality / Parental_Education_Level / Distance_from_Home. Actual
  file: **78 / 90 / 67** (235 total). We report the file's real counts and
  will handle missing as an explicit "Missing" category (README Option A).

## Files created
Six-section scaffold exactly as specified (`app.py`, `pages/` ×6,
`ai_models/`, `agent/`, `graph_db/` incl. `queries.cypher`, `generator/`,
`data/`, `tests/`, `exports/`, `assets/`), `requirements.txt`, `README.md`,
`config.py`, `.env.example`, `.gitignore`, plus working Phase 1 tools
`data/download_datasets.py` (official sources, fails loudly) and
`data/inspect_datasets.py` (ran successfully; output above). Page/module
files are docstring scaffolds that claim no functionality yet.

## Problems / decisions needed before Phase 2
1. **Classification CSV not downloaded here:** the download attempt in this
   environment failed to return the archive, so `data/classification/` is
   still empty. Fix options: Gul downloads `data.csv` from the UCI 697 page
   and drops it in, or runs `python data/download_datasets.py` locally.
   Phase 2 classification cannot start until the real file is inspected.
2. Regression 1 file choice: Portuguese-only (recommended) vs combined.
3. Gul's laptop details + Neo4j Desktop installed or not + deadline date.
4. Zenodo README provenance is thin (dataset resembles a CC0 Kaggle dataset
   of the same name/size); licence is CC BY 4.0 on the record, and we cite
   the Zenodo DOI as instructed.

## Addendum 2026-12-19 (later same day) — Problem 1 resolved
Classification archive downloaded from the official UCI 697 source via
`data/download_datasets.py` (533,344 bytes) and extracted to
`data/classification/data.csv`. Inspected: **4,424 rows x 37 columns**
(36 features + Target), 0 missing, 0 duplicates. Target counts:
Graduate 2,209 / Dropout 1,421 / Enrolled 794.
Catch found and fixed: `data.csv` is **semicolon-separated** (with a BOM),
not comma-separated — `data/inspect_datasets.py` corrected (separator `;`,
encoding `utf-8-sig`) and re-run successfully on all datasets. One column
name carries a trailing tab (`Daytime/evening attendance\t`); Phase 2
preprocessing must strip column names. All three datasets are now present;
Phase 1 has no remaining dataset blocker. Still awaiting: Phase 2 approval,
Regression 1 Portuguese-only vs combined, laptop/IDE/Python details,
Neo4j Desktop status, deadline.
