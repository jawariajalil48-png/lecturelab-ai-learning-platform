"""Download the three LectureLab datasets from their official sources.

Run from the project root:  python data/download_datasets.py
Use --check-only to list sources without downloading anything.

Datasets are never silently substituted: if a download fails, this script
stops with an error naming the source that failed.
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

SOURCES = [
    {
        "name": "Classification - UCI Predict Students' Dropout and Academic Success (697)",
        "url": "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip",
        "folder": DATA_DIR / "classification",
        "archive": "predict_students_dropout.zip",
    },
    {
        "name": "Regression 1 - UCI Student Performance (320)",
        "url": "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
        "folder": DATA_DIR / "regression_score",
        "archive": "student_performance.zip",
    },
    {
        "name": "Regression 2 - Zenodo Student Performance Factors (18338186)",
        "url": "https://zenodo.org/records/18338186/files/Student%20Performance%20Factors.csv?download=1",
        "folder": DATA_DIR / "regression_exam",
        "archive": "Student_Performance_Factors.csv",
    },
]


def download(source: dict) -> None:
    folder: Path = source["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / source["archive"]
    print(f"Downloading {source['name']}\n  from {source['url']}")
    try:
        urllib.request.urlretrieve(source["url"], destination)
    except Exception as error:  # fail loudly, never substitute another dataset
        sys.exit(f"FAILED: {source['name']}: {error}")
    print(f"  saved {destination} ({destination.stat().st_size} bytes)")
    if destination.suffix == ".zip":
        with zipfile.ZipFile(destination) as archive:
            archive.extractall(folder)
            print(f"  extracted: {archive.namelist()}")
        # UCI 320 nests student.zip inside the outer archive.
        nested = folder / "student.zip"
        if nested.exists():
            with zipfile.ZipFile(nested) as archive:
                archive.extractall(folder)
                print(f"  extracted nested student.zip: {archive.namelist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="list official sources without downloading")
    args = parser.parse_args()
    if args.check_only:
        for source in SOURCES:
            print(f"{source['name']}\n  {source['url']}\n  -> {source['folder']}")
        return
    for source in SOURCES:
        download(source)
    print("All datasets downloaded. Next: python data/inspect_datasets.py")


if __name__ == "__main__":
    main()
