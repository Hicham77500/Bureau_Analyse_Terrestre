"""Téléchargement, chargement et conversion des données."""

from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bureau.config import COLUMNS, DATA_FILE, DATA_URL, EXPECTED_COLS


def download_data() -> Path:
    """Télécharge le fichier CSV s'il n'existe pas déjà."""
    if DATA_FILE.exists():
        print(f"Données déjà présentes : {DATA_FILE}")
        return DATA_FILE

    print(f"Téléchargement des relevés Klaxo-3 depuis {DATA_URL} ...")
    subprocess.run(
        ["curl", "-L", "-o", str(DATA_FILE), DATA_URL],
        check=True,
    )
    print(f"Téléchargement terminé : {DATA_FILE}")
    return DATA_FILE


def count_raw_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return sum(1 for _ in handle)


def load_transmission(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Charge le CSV en isolant les lignes illisibles."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    good_rows: list[list[str]] = []
    bad_lines: list[str] = []

    reader = csv.reader(raw_lines)
    for row in reader:
        if len(row) == EXPECTED_COLS:
            good_rows.append(row)
        else:
            bad_lines.append(",".join(row))

    df = pd.DataFrame(good_rows, columns=COLUMNS)
    return df, bad_lines


def _failed_mask(series: pd.Series, converted: pd.Series) -> pd.Series:
    original = series.astype(str).str.strip()
    empty = series.isna() | (original == "") | (original.str.lower() == "nan")
    failed = ~empty & converted.isna()
    return failed


def is_blank(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.lower()
    return series.isna() | text.isin({"", "nan", "none", "nat"})


def parse_duration_hours(text: Any) -> float | np.nan:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    s = str(text).strip().lower()
    if not s or s in {"nan", "unknown", "unknown duration"}:
        return np.nan

    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s) * 3600 if float(s) < 100 else float(s)

    total = 0.0
    found = False
    for value, unit in re.findall(
        r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|hr|h|days?|d)",
        s,
    ):
        found = True
        v = float(value)
        if unit.startswith("s"):
            total += v
        elif unit.startswith("m"):
            total += v * 60
        elif unit.startswith("h"):
            total += v * 3600
        elif unit.startswith("d"):
            total += v * 86400

    if found:
        return total

    m = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(seconds?|minutes?|hours?|days?)", s)
    if m:
        a, b, unit = m.groups()
        avg = (float(a) + float(b)) / 2
        if unit.startswith("minute"):
            return avg * 60
        if unit.startswith("hour"):
            return avg * 3600
        if unit.startswith("day"):
            return avg * 86400
        return avg

    m = re.search(r"(\d+)\s*/\s*(\d+)\s*hour", s)
    if m:
        return (float(m.group(1)) / float(m.group(2))) * 3600

    return np.nan


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Conversion des types sans suppression de lignes."""
    out = df.copy()

    dt = pd.to_datetime(out["datetime"], errors="coerce", format="mixed")
    out["datetime"] = dt

    dp = pd.to_datetime(out["date_posted"], errors="coerce", format="mixed")
    out["date_posted"] = dp

    for col in ("duration_seconds", "latitude", "longitude"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out
