"""Course data: CSV loading, the six expression templates, and the training-row checks.

The course CSVs live in data/ (train.csv, validation.csv, test.csv, sample_submission.csv).
Training reads only data/train.csv; validation is used for evaluation and test only for prediction.
"""

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


PATTERNS = ("N + N", "N - N", "N * N", "N + N * N", "(N - N) * N", "N * N - N")


def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def pattern(expression):
    return re.sub(r"\d+", "N", expression)


def training_rows():
    rows = read_rows(DATA_DIR / "train.csv")
    if len(rows) != 1800 or len({r["id"] for r in rows}) != 1800:
        raise ValueError("Expected the 1,800 unique original training rows.")
    if not all(r["id"].startswith("train_") and "answer" in r for r in rows):
        raise ValueError("Training accepts train.csv only.")
    counts = Counter(pattern(r["expression"]) for r in rows)
    if counts != Counter({p: 300 for p in PATTERNS}):
        raise ValueError(f"Unexpected training pattern counts: {counts}")
    return rows
