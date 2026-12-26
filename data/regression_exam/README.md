# Student Performance Factors (Tabular Dataset)

This repository provides the tabular dataset used in our education-analytics experiments (prediction + uncertainty + budgeted Top-K screening / governance routing). It is released to support reproducibility and downstream benchmarking.

## 1) Files

- `Student Performance Factors.csv` — main dataset (comma-separated values)

## 2) Dataset at a glance

- Rows: **6,607**
- Columns: **20**
  - Numeric: **7** (including the outcome `Exam_Score`)
  - Categorical: **13**
- Missing values: **Yes** (only in 3 categorical fields; see Section 4)

## 3) Schema (columns)

### Numeric fields (ranges in this file)

| Column | Type | Range (min–max) | Notes |
|---|---:|---:|---|
| `Hours_Studied` | numeric | 1 – 44 | Study time indicator |
| `Attendance` | numeric | 60 – 100 | Attendance indicator |
| `Sleep_Hours` | numeric | 4 – 10 | Sleep duration indicator |
| `Previous_Scores` | numeric | 50 – 100 | Prior performance indicator |
| `Tutoring_Sessions` | numeric | 0 – 8 | Tutoring frequency indicator |
| `Physical_Activity` | numeric | 0 – 6 | Physical activity indicator |
| `Exam_Score` | numeric | 55 – 101 | **Outcome / target** (note: max is 101 in this file) |

### Categorical fields (levels observed in this file)

| Column | Levels (as stored) |
|---|---|
| `Parental_Involvement` | `High`, `Low`, `Medium` |
| `Access_to_Resources` | `High`, `Low`, `Medium` |
| `Extracurricular_Activities` | `No`, `Yes` |
| `Motivation_Level` | `High`, `Low`, `Medium` |
| `Internet_Access` | `No`, `Yes` |
| `Family_Income` | `High`, `Low`, `Medium` |
| `Teacher_Quality` | `High`, `Low`, `Medium` *(has missing)* |
| `School_Type` | `Private`, `Public` |
| `Peer_Influence` | `Negative`, `Neutral`, `Positive` |
| `Learning_Disabilities` | `No`, `Yes` |
| `Parental_Education_Level` | `College`, `High School`, `Postgraduate` *(has missing)* |
| `Distance_from_Home` | `Far`, `Moderate`, `Near` *(has missing)* |
| `Gender` | `Female`, `Male` |

## 4) Missing data

Missing values appear only in **three categorical** columns:

- `Teacher_Quality`: **78** missing (≈ **1.18%**)
- `Parental_Education_Level`: **78** missing (≈ **1.18%**)
- `Distance_from_Home`: **78** missing (≈ **1.18%**)

All numeric columns have **no missing values** in this file.

### Recommended handling (two common options)

- **Option A (auditable):** treat missing as its own category, e.g., `"Missing"`.
- **Option B (simple):** impute missing with the mode (most frequent category) per column.

If you publish results, please state which option you used.

## 5) Intended use

Typical tasks supported by this dataset:

- **Regression:** predict `Exam_Score` from the remaining features.
- **Decision support under limited capacity:** select a Top-K shortlist under a budget `K` (or `b%` of the cohort), optionally using uncertainty intervals, and track governance decisions in an audit log.
- **Robustness checks:** evaluate alternative operational “at-risk” definitions (e.g., threshold or bottom-q% rules) without changing the trained predictor.

## 6) Quick start (Python)

```python
import pandas as pd

df = pd.read_csv("Student Performance Factors.csv")

y = df["Exam_Score"]
X = df.drop(columns=["Exam_Score"])

num_cols = X.select_dtypes(include="number").columns
cat_cols = [c for c in X.columns if c not in num_cols]

# Option A: explicit Missing category (recommended for auditability)
for c in cat_cols:
    X[c] = X[c].astype("object").fillna("Missing")
