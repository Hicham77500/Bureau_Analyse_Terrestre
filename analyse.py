#!/usr/bin/env python3
"""
Bureau d'Analyse Terrestre — OVNI (Klaxo-3)
Script reproductible : téléchargement des données puis exécution des 12 phases.
Auteur : Hicham Guendouz
"""

from __future__ import annotations

import csv
import math
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_URL = (
    "https://raw.githubusercontent.com/planetsig/ufo-reports/master/"
    "csv-data/ufo-complete-geocoded-time-standardized.csv"
)
DATA_FILE = Path("releves_klaxo3.csv")
EXPECTED_COLS = 11

COLUMNS = [
    "datetime",
    "city",
    "state",
    "country",
    "shape",
    "duration_seconds",
    "duration_hours_min",
    "comments",
    "date_posted",
    "latitude",
    "longitude",
]

HOAX_KEYWORDS = re.compile(
    r"\b(?:hoax|fake|joke|prank|test report|identified as|confused with|"
    r"weather balloon|chinese lantern|aircraft|airplane|helicopter|"
    r"satellite|venus|jupiter|mars|meteor|firework|flare|"
    r"not a ufo|no ufo|false report|mistaken)\b",
    re.IGNORECASE,
)

SHAPE_ALIASES = {
    "cigar": "cigar",
    "cylinder": "cylinder",
    "disc": "disk",
    "disk": "disk",
    "round": "disk",
    "saucer": "disk",
    "oval": "oval",
    "egg": "egg",
    "teardrop": "teardrop",
    "chevron": "chevron",
    "diamond": "diamond",
    "triangle": "triangle",
    "fireball": "fireball",
    "flash": "flash",
    "light": "light",
    "sphere": "sphere",
    "circle": "sphere",
    "orb": "sphere",
    "changing": "changing",
    "formation": "formation",
    "other": "other",
    "unknown": "unknown",
    "rectangle": "rectangle",
    "square": "rectangle",
    "cross": "cross",
    "cone": "cone",
}


@dataclass
class PhaseMetrics:
    recall: float | None = None
    precision: float | None = None


@dataclass
class Report:
    """Stocke les chiffres affichés et réutilisés dans RAPPORT.md."""

    phase1: dict[str, Any] = field(default_factory=dict)
    phase2: dict[str, Any] = field(default_factory=dict)
    phase3: dict[str, Any] = field(default_factory=dict)
    phase4: PhaseMetrics = field(default_factory=PhaseMetrics)
    phase5: dict[str, Any] = field(default_factory=dict)
    phase6: dict[str, Any] = field(default_factory=dict)
    phase7: dict[str, Any] = field(default_factory=dict)
    phase8: dict[str, Any] = field(default_factory=dict)
    phase9: dict[str, Any] = field(default_factory=dict)
    phase10: dict[str, Any] = field(default_factory=dict)
    phase11: dict[str, Any] = field(default_factory=dict)
    phase12: dict[str, Any] = field(default_factory=dict)


REPORT = Report()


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


def phase_1(data_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Phase 1 : ouvrir la caisse — chargement du fichier."""
    print("\n=== Phase 1 : ouvrir la caisse ===")
    total_lines = count_raw_lines(data_path)
    df, bad_lines = load_transmission(data_path)
    loaded = len(df)
    set_aside = total_lines - loaded

    example = bad_lines[0] if bad_lines else "(aucune)"
    reason = (
        "Ces lignes n'ont pas exactement 11 champs après parsing CSV "
        "(virgules non échappées dans le commentaire, retours à la ligne internes, "
        "ou colonnes tronquées)."
    )

    print(f"Lignes totales dans le fichier : {total_lines:,}")
    print(f"Lignes chargées : {loaded:,}")
    print(f"Lignes mises de côté : {set_aside:,}")
    print(f"Explication : {reason}")
    print(f"Exemple de ligne problématique : {example[:200]}...")

    REPORT.phase1 = {
        "total_lines": total_lines,
        "loaded": loaded,
        "set_aside": set_aside,
        "reason": reason,
        "example": example[:300],
    }
    return df, bad_lines


def _failed_mask(series: pd.Series, converted: pd.Series) -> pd.Series:
    original = series.astype(str).str.strip()
    empty = series.isna() | (original == "") | (original.str.lower() == "nan")
    failed = ~empty & converted.isna()
    return failed


def _is_blank(series: pd.Series) -> pd.Series:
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
    """Phase 2 : conversion des types sans suppression de lignes."""
    out = df.copy()

    dt = pd.to_datetime(out["datetime"], errors="coerce", format="mixed")
    out["datetime"] = dt

    dp = pd.to_datetime(out["date_posted"], errors="coerce", format="mixed")
    out["date_posted"] = dp

    for col in ("duration_seconds", "latitude", "longitude"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def phase_2(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 2 : conversion des types."""
    print("\n=== Phase 2 : rien n'est du bon type ===")
    typed = convert_types(df)

    parsed_dhm = df["duration_hours_min"].apply(parse_duration_hours)
    dhm_failed = ~_is_blank(df["duration_hours_min"]) & parsed_dhm.isna()

    checks = {
        "datetime": (df["datetime"], typed["datetime"]),
        "date_posted": (df["date_posted"], typed["date_posted"]),
        "duration_seconds": (df["duration_seconds"], typed["duration_seconds"]),
        "duration_hours_min": (df["duration_hours_min"], parsed_dhm),
        "latitude": (df["latitude"], typed["latitude"]),
        "longitude": (df["longitude"], typed["longitude"]),
    }

    anomalies: dict[str, dict[str, Any]] = {}
    for name, (raw, converted) in checks.items():
        if name == "duration_hours_min":
            failed = dhm_failed
        else:
            failed = _failed_mask(raw, converted)
        count = int(failed.sum())
        examples = raw[failed].head(3).tolist()
        anomalies[name] = {"count": count, "examples": examples}
        print(f"- {name} : {count:,} valeurs non converties ; exemples = {examples}")

    REPORT.phase2 = {"anomalies": anomalies, "rows": len(typed)}
    return typed


def create_hoax_label(df: pd.DataFrame) -> pd.Series:
    comments = df["comments"].fillna("").astype(str)
    return comments.str.contains(HOAX_KEYWORDS, regex=True).astype(int)


def phase_3(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 3 : création de l'étiquette canular."""
    print("\n=== Phase 3 : le Conseil veut trier les canulars ===")
    out = df.copy()
    out["hoax"] = create_hoax_label(out)
    n_hoax = int(out["hoax"].sum())
    prop = n_hoax / len(out)

    rule = (
        "Un relevé est marqué canular si son commentaire contient un mot-clé "
        "indiquant une explication ordinaire ou un faux signalement "
        "(hoax, avion, météore, lanterne chinoise, etc.)."
    )
    limitation = (
        "Faux négatif : un canular sans mot-clé explicite dans le commentaire "
        "reste classé comme observation « réelle »."
    )

    print(f"Règle : {rule}")
    print(f"Canulars détectés : {n_hoax:,} ({prop:.2%})")
    print(f"Limite : {limitation}")

    REPORT.phase3 = {
        "rule": rule,
        "count": n_hoax,
        "proportion": prop,
        "limitation": limitation,
    }
    return out
def main() -> int:
    print("Bureau d'Analyse Terrestre — démarrage")
    data_path = download_data()

    df_raw, _ = phase_1(data_path)
    df = phase_2(df_raw)
    df = phase_3(df)
    print("\n=== Phases 1–3 terminées ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
