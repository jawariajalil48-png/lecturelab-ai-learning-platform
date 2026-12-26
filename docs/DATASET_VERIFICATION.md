# Dataset verification — Milestone 1 (checked 2026-12-19)

All three official source pages were opened and read directly. Files
themselves are downloaded in Milestone 2 and inspected before any modelling;
nothing below is a modelling result.

## 1. Classification — UCI Predict Students' Dropout and Academic Success
- Source: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Citation: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L.
  (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI
  Machine Learning Repository. DOI: 10.24432/C5MC89.
- Licence: CC BY 4.0 (shown on the dataset page) — redistribution with
  attribution is permitted.
- Verified on page: 4,424 instances, 36 features, 3-class target
  (Dropout / Enrolled / Graduate), no missing values, `data.csv` 520.7 KB,
  recommended 80/20 split, strong class imbalance noted by the creators.
- **Leakage flag:** page confirms the data mixes enrolment-time information
  with performance at the end of semesters 1 and 2. Primary model =
  enrolment-time features only (see ARCHITECTURE.md decision 3).

## 2. Regression 1 — UCI Student Performance
- Source: https://archive.ics.uci.edu/dataset/320/student-performance
- Citation: Cortez, P. & Silva, A. M. G. (2008). *Using data mining to
  predict secondary school student performance.*
- Verified on page: two subject files, `student-mat.csv` (Maths) and
  `student-por.csv` (Portuguese), same 33 attributes, target `G3` (0–20),
  predictors include `G1`, `G2`, `studytime`, `failures`, `absences`.
- **Correction to the brief:** "649 records across two subject datasets" is
  not right — 649 is the Portuguese file alone (Maths is 395; combined
  1,044, and some students appear in both files). Decision needed before
  Milestone 4: Portuguese-only (clean, 649) vs combined with a subject
  feature (more rows, overlapping students = leakage risk to explain).
  Recommendation: Portuguese-only, stated plainly.
- **Timing flag:** G1/G2 strongly predict G3 because they are earlier grades
  in the same course. Prediction point = after G2, not day one.

## 3. Regression 2 — Zenodo Student Performance Factors
- Source: https://zenodo.org/records/18338186 — DOI: 10.5281/zenodo.18338186
- Verified on page: published 22 Jan 2026, version v1, author Chao Yu (UKM),
  6,607 records, 20 variables, target `Exam_Score`, files
  `Student Performance Factors.csv` (641.9 kB) and `README.md` (3.6 kB),
  missing values only in `Teacher_Quality`, `Parental_Education_Level`,
  `Distance_from_Home`.
- **Exam_Score = 101:** the README documents a maximum of 101 on what looks
  like a 0–100 scale. Per instructions this is investigated and documented
  in Milestone 2 (count affected rows, check the README's own explanation),
  never silently edited or dropped. Any handling decision is written down
  with its effect on MAE/R².
- **Provenance/licence flag:** the record page extract did not show a
  licence, and this dataset closely resembles a widely circulated Kaggle
  dataset of the same name/size. Before submission: read the README's
  provenance/licence section in full; if redistribution rights are unclear,
  submit the source link + citation instead of the CSV (the brief allows
  "datasets or dataset source links") and say so in the README.

## Download route (Milestone 2)
A `data/download_datasets.py` script will fetch each file from its official
source into `data/<component>/`, record file sizes/checksums, and fail loudly
if a source is unreachable — so the instructor can re-run it, and no dataset
is ever silently substituted.
