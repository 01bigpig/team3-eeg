"""Shared paths and diagnostics for the final classifiers."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from train_baseline import diagnostics


def write_csv(path, columns, rows):
    with path.open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(columns)
        w.writerows(rows)
