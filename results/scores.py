"""Recompute public totals from the reported subset points."""
import csv
from decimal import Decimal
from pathlib import Path

with Path(__file__).with_name("public.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))

available = sum(int(row["available"]) for row in rows)
for method in ("flux", "rc10"):
    points = sum(Decimal(row[method]) for row in rows)
    print(f"{method.upper()}: {points}/{available} ({100 * points / available:.2f}%)")
