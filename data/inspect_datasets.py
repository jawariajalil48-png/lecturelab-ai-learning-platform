"""Inspect the LectureLab datasets: shape, columns, missing values, targets.

Run from the project root:  python data/inspect_datasets.py
Reports only what is actually in the files; missing files are reported as
missing, never replaced with invented data.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

DATASETS = [
    # UCI 697 data.csv is semicolon-separated (verified 2026-12-19), not comma.
    ("Classification (UCI 697)", DATA_DIR / "classification" / "data.csv", ";", "Target"),
    ("Regression 1 Portuguese (UCI 320)", DATA_DIR / "regression_score" / "student-por.csv", ";", "G3"),
    ("Regression 1 Maths (UCI 320)", DATA_DIR / "regression_score" / "student-mat.csv", ";", "G3"),
    ("Regression 2 (Zenodo 18338186)", DATA_DIR / "regression_exam" / "Student_Performance_Factors.csv", ",", "Exam_Score"),
]


def inspect(name: str, path: Path, separator: str, target: str) -> None:
    print(f"\n=== {name} ===")
    if not path.exists():
        print(f"MISSING FILE: {path}  (run data/download_datasets.py)")
        return
    frame = pd.read_csv(path, sep=separator, encoding="utf-8-sig")
    print(f"Shape: {frame.shape[0]} rows x {frame.shape[1]} columns")
    print(f"Columns: {list(frame.columns)}")
    missing = frame.isna().sum()
    missing = missing[missing > 0]
    print(f"Missing values: {int(frame.isna().sum().sum())} total"
          + (f" -> {missing.to_dict()}" if len(missing) else ""))
    print(f"Duplicate rows: {int(frame.duplicated().sum())}")
    if target in frame.columns:
        print(f"Target '{target}': dtype={frame[target].dtype}, "
              f"unique={frame[target].nunique()}")
        if pd.api.types.is_numeric_dtype(frame[target]):
            print(frame[target].describe().round(3).to_string())
        else:
            print(frame[target].value_counts().to_string())


if __name__ == "__main__":
    for dataset in DATASETS:
        inspect(*dataset)
