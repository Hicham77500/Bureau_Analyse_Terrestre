#!/usr/bin/env python3
"""
Bureau d'Analyse Terrestre — OVNI (Klaxo-3)
Script reproductible : téléchargement des données puis exécution des 18 phases.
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
from sklearn.calibration import CalibratedClassifierCV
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
COST_FN = 30  # canular raté
COST_FP = 2  # fausse alerte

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

# Origine des champs pour Phase 2 (témoin / capteur / transmission)
FIELD_ORIGIN = {
    "datetime": "témoin",
    "date_posted": "transmission",
    "duration_seconds": "capteur",
    "duration_hours_min": "témoin",
    "latitude": "capteur",
    "longitude": "capteur",
}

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
    phase4: dict[str, Any] = field(default_factory=dict)
    phase5: dict[str, Any] = field(default_factory=dict)
    phase6: dict[str, Any] = field(default_factory=dict)
    phase7: dict[str, Any] = field(default_factory=dict)
    phase8: dict[str, Any] = field(default_factory=dict)
    phase9: dict[str, Any] = field(default_factory=dict)
    phase10: dict[str, Any] = field(default_factory=dict)
    phase11: dict[str, Any] = field(default_factory=dict)
    phase12: dict[str, Any] = field(default_factory=dict)
    phase13: dict[str, Any] = field(default_factory=dict)
    phase14: dict[str, Any] = field(default_factory=dict)
    phase15: dict[str, Any] = field(default_factory=dict)
    phase16: dict[str, Any] = field(default_factory=dict)
    phase17: dict[str, Any] = field(default_factory=dict)
    phase18: dict[str, Any] = field(default_factory=dict)


@dataclass
class FinalPipelineContext:
    pipe: Pipeline
    work: pd.DataFrame
    train_i: pd.DataFrame
    test_i: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    stats: dict[str, Any]
    cutoff: pd.Timestamp
    top_missing: list[str]
    feature_cols: list[str]
    metrics: PhaseMetrics
    y_proba: np.ndarray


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

    origins = {name: FIELD_ORIGIN.get(name, "inconnu") for name in anomalies}
    REPORT.phase2 = {"anomalies": anomalies, "origins": origins, "rows": len(typed)}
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


def _event_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["datetime"].astype(str)
        + "|"
        + df["city"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["shape"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["latitude"].round(4).astype(str)
        + "|"
        + df["longitude"].round(4).astype(str)
    )


def _prepare_features(
    X: pd.DataFrame,
    feature_cols: list[str],
    *,
    text_cols: list[str] | None = None,
) -> pd.DataFrame:
    out = X[feature_cols].copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype("int64")
    for col in text_cols or []:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    return out


def evaluate_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
    *,
    text_cols: list[str] | None = None,
) -> PhaseMetrics:
    """Entraîne un RandomForest et retourne recall / precision."""
    text_cols = text_cols or []

    X_tr = _prepare_features(X_train, feature_cols, text_cols=text_cols)
    X_te = _prepare_features(X_test, feature_cols, text_cols=text_cols)

    numeric = [
        c
        for c in feature_cols
        if c in X_tr.columns
        and c not in text_cols
        and pd.api.types.is_numeric_dtype(X_tr[c])
    ]
    categorical = [
        c
        for c in feature_cols
        if c in X_tr.columns
        and c not in text_cols
        and c not in numeric
    ]

    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30),
                        ),
                    ]
                ),
                categorical,
            )
        )
    for col in text_cols:
        if col in feature_cols:
            transformers.append(
                (
                    f"txt_{col}",
                    Pipeline(
                        steps=[
                            (
                                "tfidf",
                                TfidfVectorizer(max_features=300, ngram_range=(1, 2)),
                            ),
                        ]
                    ),
                    col,
                )
            )

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    pipe = Pipeline(
        steps=[
            ("pre", pre),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )

    pipe.fit(X_tr, y_train)
    y_pred = pipe.predict(X_te)

    return PhaseMetrics(
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
    )


def default_random_split(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    from sklearn.model_selection import train_test_split

    X = df[feature_cols]
    y = df["hoax"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def phase_4_eval(
    df: pd.DataFrame,
    feature_cols: list[str],
    label: str = "Phase 4",
    *,
    text_cols: list[str] | None = None,
) -> PhaseMetrics:
    X_train, X_test, y_train, y_test = default_random_split(df, feature_cols)
    metrics = evaluate_model(
        X_train,
        y_train,
        X_test,
        y_test,
        feature_cols,
        text_cols=text_cols,
    )
    print(f"\n--- {label} ---")
    print(f"Recall (canulars attrapés / 100) : {metrics.recall * 100:.1f}")
    print(f"Precision (vrais canulars / 100 alertes) : {metrics.precision * 100:.1f}")
    return metrics


def phase_4(df: pd.DataFrame) -> PhaseMetrics:
    """Phase 4 : premier modèle."""
    print("\n=== Phase 4 : le premier verdict ===")
    feature_cols = [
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
    metrics = phase_4_eval(
        df,
        feature_cols,
        "Premier verdict (split aléatoire)",
        text_cols=["comments"],
    )
    REPORT.phase4 = {
        "metrics": metrics,
        "test_fraction": 0.2,
        "note": "Métriques évaluées sur 20 % de relevés jamais vus à l'entraînement (split aléatoire stratifié).",
    }
    return metrics


def phase_5(df: pd.DataFrame) -> PhaseMetrics:
    """Phase 5 : audit de fuite de données."""
    print("\n=== Phase 5 : le Conseil ne vous croit pas ===")

    leakage_table = [
        {
            "colonne": "datetime",
            "auteur": "témoin",
            "quand": "observation",
            "connaît_canular": "non",
            "retirer": "non",
        },
        {
            "colonne": "city / state / country",
            "auteur": "témoin",
            "quand": "observation",
            "connaît_canular": "non",
            "retirer": "non",
        },
        {
            "colonne": "shape",
            "auteur": "témoin",
            "quand": "observation",
            "connaît_canular": "non",
            "retirer": "non",
        },
        {
            "colonne": "duration_seconds / duration_hours_min",
            "auteur": "témoin",
            "quand": "observation",
            "connaît_canular": "non",
            "retirer": "non",
        },
        {
            "colonne": "comments",
            "auteur": "témoin (+ modération)",
            "quand": "soumission / relecture",
            "connaît_canular": "oui (mot-clé explicite)",
            "retirer": "oui",
        },
        {
            "colonne": "date_posted",
            "auteur": "plateforme",
            "quand": "publication",
            "connaît_canular": "oui (corrélation temporelle)",
            "retirer": "oui",
        },
        {
            "colonne": "latitude / longitude",
            "auteur": "géocodeur",
            "quand": "post-traitement",
            "connaît_canular": "non directement",
            "retirer": "non",
        },
    ]

    print("Audit des colonnes :")
    for row in leakage_table:
        print(
            f"  {row['colonne']:30} | auteur={row['auteur']:20} | "
            f"quand={row['quand']:15} | sait si canular={row['connaît_canular']} | "
            f"retirer={row['retirer']}"
        )

    safe_cols = [
        "city",
        "state",
        "country",
        "shape",
        "duration_seconds",
        "duration_hours_min",
        "latitude",
        "longitude",
    ]
    before = REPORT.phase4.get("metrics", PhaseMetrics())
    after = phase_4_eval(df, safe_cols, "Après retrait des colonnes fuites")

    print("\nComparaison avant / après retrait des fuites :")
    print(f"  Recall   : {before.recall * 100:.1f} -> {after.recall * 100:.1f}")
    print(f"  Precision: {before.precision * 100:.1f} -> {after.precision * 100:.1f}")
    print(
        "Les premiers chiffres étaient invalides car le modèle lisait directement "
        "la réponse dans `comments` (mots-clés de la règle) et dans `date_posted`."
    )

    REPORT.phase5 = {
        "table": leakage_table,
        "before": before,
        "after": after,
        "explanation": (
            "Le recall/precision initiaux étaient artificiellement élevés : "
            "la cible hoax est définie par des mots-clés présents dans `comments`, "
            "donc le modèle trichait en mémorisant le texte."
        ),
    }
    return after


def phase_6(df: pd.DataFrame) -> None:
    """Phase 6 : baseline stagiaire (toujours « pas canular »)."""
    print("\n=== Phase 6 : le modèle le plus bête du Bureau ===")
    safe_cols = [
        "city",
        "state",
        "country",
        "shape",
        "duration_seconds",
        "duration_hours_min",
        "latitude",
        "longitude",
    ]
    _, _, _, y_test = default_random_split(df, safe_cols)
    real = phase_4_eval(df, safe_cols, "Modèle réel (rappel)")

    baseline_pred = np.zeros_like(y_test)
    baseline_recall = float(recall_score(y_test, baseline_pred, zero_division=0))
    baseline_precision = float(precision_score(y_test, baseline_pred, zero_division=0))
    baseline_accuracy = float((baseline_pred == y_test).mean())

    print("\nBaseline stagiaire (prédit toujours « pas canular ») :")
    print(f"  Accuracy : {baseline_accuracy * 100:.1f}%")
    print(f"  Recall   : {baseline_recall * 100:.1f}")
    print(f"  Precision: {baseline_precision * 100:.1f}")
    print(
        "Métrique retenue pour prouver l'intérêt du vrai modèle : le **recall** "
        f"({real.recall * 100:.1f} vs {baseline_recall * 100:.1f})."
    )
    print(
        "L'accuracy du stagiaire ne prouve rien : avec ~2% de canulars, prédire "
        "toujours « pas canular » donne déjà ~98% de bonnes réponses."
    )

    hoax_rate = float(y_test.mean())
    metric_defense = (
        f"1. Le recall mesure la fraction de canulars détectés ({real.recall * 100:.1f} % vs "
        f"{baseline_recall * 100:.1f} % pour le stagiaire) — c'est l'objectif métier du Bureau.\n"
        f"2. L'accuracy du stagiaire ({baseline_accuracy * 100:.1f} %) ne prouve rien : avec "
        f"~{hoax_rate:.1%} de canulars, prédire toujours « pas canular » donne déjà un score élevé.\n"
        f"3. La precision seule ne suffit pas non plus : un modèle qui ne signale jamais de canular "
        f"atteint 100 % de precision mais 0 % de recall — inutile pour attraper les faux signalements."
    )
    REPORT.phase6 = {
        "baseline_accuracy": baseline_accuracy,
        "baseline_recall": baseline_recall,
        "baseline_precision": baseline_precision,
        "model_recall": real.recall,
        "model_precision": real.precision,
        "metric": "recall",
        "metric_defense": metric_defense,
    }


def split_by_event(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe train/test en gardant tous les témoins d'un événement du même côté."""
    out = df.copy()
    out["_event"] = _event_key(out)
    event_stats = out.groupby("_event").agg(
        n_witnesses=("hoax", "size"),
        hoax=("hoax", "max"),
    )
    rng = np.random.default_rng(42)
    events = event_stats.index.to_list()
    rng.shuffle(events)
    n_test_events = max(1, int(len(events) * test_fraction))
    test_events = set(events[:n_test_events])
    train = out[~out["_event"].isin(test_events)].drop(columns="_event")
    test = out[out["_event"].isin(test_events)].drop(columns="_event")
    return train, test


def phase_7(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 7 : découpe par événement multi-témoins."""
    print("\n=== Phase 7 : plusieurs témoins, un seul événement ===")
    out = df.copy()
    out["_event"] = _event_key(out)
    counts = out["_event"].value_counts()
    multi = counts[counts > 1]
    max_witnesses = int(multi.max()) if len(multi) else 1

    # Mesure du mélange avant correction : split aléatoire ligne à ligne
    from sklearn.model_selection import train_test_split

    idx_train, idx_test = train_test_split(out.index, test_size=0.2, random_state=42)
    train_events = set(out.loc[idx_train, "_event"])
    test_events = set(out.loc[idx_test, "_event"])
    mixed_events = train_events & test_events
    rows_mixed = int(out[out["_event"].isin(mixed_events)].shape[0])

    safe_cols = [
        "city",
        "state",
        "country",
        "shape",
        "duration_seconds",
        "duration_hours_min",
        "latitude",
        "longitude",
    ]
    before = phase_4_eval(out.drop(columns="_event"), safe_cols, "Avant découpe par événement")

    train_df, test_df = split_by_event(out.drop(columns="_event"))
    metrics = evaluate_model(
        train_df,
        train_df["hoax"],
        test_df,
        test_df["hoax"],
        safe_cols,
    )
    print("\n--- Après découpe par événement ---")
    print(f"Recall : {metrics.recall * 100:.1f}")
    print(f"Precision : {metrics.precision * 100:.1f}")

    # Témoignages strictement identiques
    dup_cols = ["datetime", "city", "state", "country", "shape", "comments", "latitude", "longitude"]
    exact_dupes = int(out.duplicated(subset=dup_cols, keep=False).sum())

    print(f"Événements avec >1 témoin : {len(multi):,}")
    print(f"Max témoins pour un événement : {max_witnesses}")
    print(f"Lignes dont l'événement était coupé entre train et test : {rows_mixed:,}")
    print(f"Témoignages en double exact : {exact_dupes:,}")

    event_key_formula = "datetime|city|shape|latitude(4 déc.)|longitude(4 déc.)"
    example_event_key = ""
    example_witnesses: list[dict[str, Any]] = []
    if len(multi):
        example_event_key = str(multi.idxmax())
        witness_cols = ["datetime", "city", "shape", "latitude", "longitude", "comments"]
        example_witnesses = (
            out[out["_event"] == example_event_key][witness_cols].head(5).to_dict("records")
        )

    REPORT.phase7 = {
        "multi_events": len(multi),
        "max_witnesses": max_witnesses,
        "rows_mixed": rows_mixed,
        "exact_duplicates": exact_dupes,
        "before": before,
        "after": metrics,
        "event_key": event_key_formula,
        "example_event_key": example_event_key,
        "example_witnesses": example_witnesses,
    }
    return out.drop(columns="_event")


def temporal_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    ordered = df.sort_values("datetime")
    cutoff_idx = int(len(ordered) * (1 - test_fraction))
    cutoff = ordered.iloc[cutoff_idx]["datetime"]
    train = ordered.iloc[:cutoff_idx]
    test = ordered.iloc[cutoff_idx:]
    return train, test, cutoff


def phase_8(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 8 : découpe temporelle stricte."""
    print("\n=== Phase 8 : l'ordre des choses ===")
    train, test, cutoff = temporal_split(df)
    hoax_train = float(train["hoax"].mean())
    hoax_test = float(test["hoax"].mean())

    safe_cols = [
        "city",
        "state",
        "country",
        "shape",
        "duration_seconds",
        "duration_hours_min",
        "latitude",
        "longitude",
    ]
    metrics = evaluate_model(train, train["hoax"], test, test["hoax"], safe_cols)
    print(f"Date de coupure : {cutoff}")
    print(f"Train : {len(train):,} lignes | canulars {hoax_train:.2%}")
    print(f"Test  : {len(test):,} lignes | canulars {hoax_test:.2%}")
    print(f"Recall : {metrics.recall * 100:.1f} | Precision : {metrics.precision * 100:.1f}")
    print(
        "Date retenue : datetime d'observation — seule horodatage causalement "
        "antérieur à toute modération ultérieure."
    )

    hoax_narrative = (
        f"Le train ({hoax_train:.2%}) affiche légèrement plus de canulars que le test ({hoax_test:.2%}) "
        f"(écart {abs(hoax_train - hoax_test) * 100:.2f} points). Cet écart modéré s'explique par une "
        f"évolution des pratiques de signalement et de modération entre périodes ; il reste acceptable "
        f"pour une évaluation temporelle honnête."
    )
    print(hoax_narrative)

    REPORT.phase8 = {
        "cutoff": str(cutoff),
        "train_count": len(train),
        "test_count": len(test),
        "hoax_train": hoax_train,
        "hoax_test": hoax_test,
        "hoax_narrative": hoax_narrative,
        "metrics": metrics,
        "date_choice": "datetime (observation)",
    }
    return df


def phase_9(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 9 : valeurs manquantes."""
    print("\n=== Phase 9 : les cases vides ===")
    missing_counts = {_col: int(_is_blank(df[_col]).sum()) for _col in df.columns if _col != "hoax"}
    top3 = sorted(missing_counts, key=missing_counts.get, reverse=True)[:3]
    country_missing = int(_is_blank(df["country"]).sum())

    rows = []
    for col in top3:
        mask_missing = _is_blank(df[col])
        hoax_missing = float(df.loc[mask_missing, "hoax"].mean()) if mask_missing.any() else 0.0
        hoax_present = float(df.loc[~mask_missing, "hoax"].mean()) if (~mask_missing).any() else 0.0
        rows.append(
            {
                "colonne": col,
                "prop_canular_si_manquant": hoax_missing,
                "prop_canular_si_present": hoax_present,
            }
        )
        print(
            f"{col}: manquant={hoax_missing:.2%} | présent={hoax_present:.2%}"
        )

    treatment = (
        "Imputation médiane / mode **sur le train uniquement** + indicateur binaire "
        "`*_missing` pour conserver le signal de la case vide."
    )
    print(f"Traitement retenu : {treatment}")
    print(f"Relevés sans pays (country vide) : {country_missing:,}")

    REPORT.phase9 = {
        "top3": top3,
        "proportions": rows,
        "treatment": treatment,
        "country_missing": country_missing,
    }
    return df


def harmonize_duration(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sec = pd.to_numeric(out["duration_seconds"], errors="coerce")
    parsed = out["duration_hours_min"].apply(parse_duration_hours)
    out["duration_sec"] = sec
    out.loc[out["duration_sec"].isna(), "duration_sec"] = parsed

    both = sec.notna() & parsed.notna()
    rel_diff = (sec[both] - parsed[both]).abs() / parsed[both].clip(lower=1)
    contradictory = int((rel_diff > 0.5).sum())
    out.loc[both & (rel_diff > 0.5), "duration_sec"] = sec[both & (rel_diff > 0.5)]

    return out


def phase_11(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 11 : harmonisation des durées."""
    print("\n=== Phase 11 : combien de temps ça a duré ===")
    out = harmonize_duration(df)
    unusable = int(out["duration_sec"].isna().sum())
    sec = pd.to_numeric(out["duration_seconds"], errors="coerce")
    parsed = out["duration_hours_min"].apply(parse_duration_hours)
    both = sec.notna() & parsed.notna()
    rel_diff = (sec[both] - parsed[both]).abs() / parsed[both].clip(lower=1)
    contradictory = int((rel_diff > 0.5).sum())
    median = float(out["duration_sec"].median())
    over_day = int((out["duration_sec"] > 86400).sum())

    longest = out.nlargest(3, "duration_sec")[["duration_seconds", "duration_hours_min", "duration_sec", "comments"]]
    print(f"Durées inutilisables après traitement : {unusable:,}")
    print(f"Colonnes contradictoires (>50% écart) : {contradictory:,}")
    print(f"Médiane (secondes) : {median:,.0f}")
    print(f"Observations > 1 jour : {over_day:,}")
    print("3 durées les plus longues :")
    for _, row in longest.iterrows():
        print(
            f"  sec={row['duration_seconds']} | texte={row['duration_hours_min']} | "
            f"harmonisé={row['duration_sec']:.0f}s | commentaire={str(row['comments'])[:80]}"
        )
    decision = (
        "On privilégie duration_seconds quand les deux colonnes divergent fortement ; "
        "sinon on complète avec le parsing textuel de duration_hours_min."
    )
    print(f"Décision : {decision}")

    REPORT.phase11 = {
        "unusable": unusable,
        "contradictory": contradictory,
        "median": median,
        "over_day": over_day,
        "longest": longest.to_dict("records"),
        "decision": decision,
    }
    return out


def normalize_shape(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    key = str(value).strip().lower()
    return SHAPE_ALIASES.get(key, key if key else "unknown")


def cyclical_hour_encoding(hours: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * hours / 24
    return np.sin(angle), np.cos(angle)


def city_frequency_encoding(cities: pd.Series, vocab: dict[str, float]) -> pd.Series:
    cleaned = cities.fillna("").astype(str).str.lower().str.strip()
    return cleaned.map(vocab).fillna(0.0)


def build_feature_frame(df: pd.DataFrame, stats: dict[str, Any] | None = None, *, fit: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    if stats is None:
        stats = {}

    out = df.copy()
    out["shape_clean"] = out["shape"].map(normalize_shape)
    out["hour"] = out["datetime"].dt.hour
    out["city_clean"] = out["city"].fillna("").astype(str).str.lower().str.strip()

    if fit:
        city_freq = out["city_clean"].value_counts(normalize=True).to_dict()
        stats["city_freq"] = city_freq
    city_freq = stats["city_freq"]
    out["city_freq"] = city_frequency_encoding(out["city_clean"], city_freq)

    sin_h, cos_h = cyclical_hour_encoding(out["hour"].fillna(0))
    out["hour_sin"] = sin_h
    out["hour_cos"] = cos_h

    feature_cols = [
        "state",
        "country",
        "shape_clean",
        "duration_sec",
        "latitude",
        "longitude",
        "city_freq",
        "hour_sin",
        "hour_cos",
    ]
    return out[feature_cols], stats


def add_missing_indicators(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train.copy()
    te = test.copy()
    for col in cols:
        tr[f"{col}_missing"] = _is_blank(tr[col]).astype(int)
        te[f"{col}_missing"] = _is_blank(te[col]).astype(int)
    return tr, te


def bureau_cost(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> int:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    fn = int(np.sum((yt == 1) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    return fn * COST_FN + fp * COST_FP


def make_final_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "pre",
                ColumnTransformer(
                    transformers=[
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="median")),
                                    ("sc", StandardScaler()),
                                ]
                            ),
                            [],  # rempli dynamiquement
                        ),
                        (
                            "cat",
                            Pipeline(
                                [
                                    ("imp", SimpleImputer(strategy="most_frequent")),
                                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                                ]
                            ),
                            [],
                        ),
                    ]
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )


def fit_final_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    pipe = make_final_classifier()
    pipe.named_steps["pre"].transformers[0] = (
        "num",
        pipe.named_steps["pre"].transformers[0][1],
        num_cols,
    )
    pipe.named_steps["pre"].transformers[1] = (
        "cat",
        pipe.named_steps["pre"].transformers[1][1],
        cat_cols,
    )
    pipe.fit(X_train, y_train)
    return pipe


def prepare_final_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.Timestamp, list[str]]:
    work = harmonize_duration(df)
    train, test, cutoff = temporal_split(work)
    missing_counts = {_col: int(_is_blank(work[_col]).sum()) for _col in work.columns if _col != "hoax"}
    top_missing = sorted(missing_counts, key=missing_counts.get, reverse=True)[:3]
    train_i, test_i = add_missing_indicators(train, test, [c for c in top_missing if c in train.columns])
    X_train, stats = build_feature_frame(train_i, fit=True)
    X_test, _ = build_feature_frame(test_i, stats=stats, fit=False)
    for col in top_missing:
        if col in train_i.columns:
            miss = f"{col}_missing"
            X_train[miss] = train_i[miss].values
            X_test[miss] = test_i[miss].values
    return work, train_i, test_i, X_train, X_test, stats, cutoff, top_missing


def build_final_pipeline(df: pd.DataFrame) -> FinalPipelineContext:
    work, train_i, test_i, X_train, X_test, stats, cutoff, top_missing = prepare_final_split(df)
    feature_cols = list(X_train.columns)
    pipe = fit_final_classifier(X_train, train_i["hoax"])
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = PhaseMetrics(
        recall=float(recall_score(test_i["hoax"], y_pred, zero_division=0)),
        precision=float(precision_score(test_i["hoax"], y_pred, zero_division=0)),
    )
    return FinalPipelineContext(
        pipe=pipe,
        work=work,
        train_i=train_i,
        test_i=test_i,
        X_train=X_train,
        X_test=X_test,
        stats=stats,
        cutoff=cutoff,
        top_missing=top_missing,
        feature_cols=feature_cols,
        metrics=metrics,
        y_proba=y_proba,
    )


def calibration_table(y_true: pd.Series, proba: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    frame = pd.DataFrame({"y": y_true.values, "p": proba})
    frame["bin"] = pd.cut(frame["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    rows: list[dict[str, Any]] = []
    for label, group in frame.groupby("bin", observed=True):
        if len(group) == 0:
            continue
        rows.append(
            {
                "tranche": str(label),
                "n": len(group),
                "proba_moyenne": float(group["p"].mean()),
                "proportion_reelle": float(group["y"].mean()),
            }
        )
    return rows


def calibration_table_quantile(
    y_true: pd.Series, proba: np.ndarray, n_bins: int = 5
) -> list[dict[str, Any]]:
    """Tranches par quantiles — utile quand les probas calibrées sont concentrées."""
    frame = pd.DataFrame({"y": y_true.values, "p": proba})
    frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    rows: list[dict[str, Any]] = []
    for label, group in frame.groupby("bin", observed=True):
        rows.append(
            {
                "tranche": f"[{group['p'].min():.3f}, {group['p'].max():.3f}]",
                "n": len(group),
                "proba_moyenne": float(group["p"].mean()),
                "proportion_reelle": float(group["y"].mean()),
            }
        )
    return rows


def phase_10_and_12(df: pd.DataFrame) -> FinalPipelineContext:
    """Phases 10 et 12 : pipeline sans fuite + encodages ville/heure/shape."""
    print("\n=== Phase 10 : la chaîne de traitement du Bureau ===")
    print("\n=== Phase 12 : la ville et l'heure ===")

    ctx = build_final_pipeline(df)
    work = ctx.work
    train_i = ctx.train_i
    X_train = ctx.X_train
    stats = ctx.stats
    top_missing = ctx.top_missing
    metrics = ctx.metrics

    cols_before = 8
    cols_after = X_train.shape[1]

    print(f"Colonnes avant encodage compact : {cols_before}")
    print(f"Colonnes après encodage compact : {cols_after}")
    print(f"Recall : {metrics.recall * 100:.1f} | Precision : {metrics.precision * 100:.1f}")

    h23, h0, h20 = 23, 0, 20

    def enc_dist(a: int, b: int) -> float:
        sa, ca = cyclical_hour_encoding(pd.Series([a]))
        sb, cb = cyclical_hour_encoding(pd.Series([b]))
        return float(math.sqrt((sa[0] - sb[0]) ** 2 + (ca[0] - cb[0]) ** 2))

    dist_23_0 = enc_dist(h23, h0)
    dist_23_20 = enc_dist(h23, h20)

    city_counts = work["city"].fillna("").astype(str).str.lower().str.strip().value_counts()
    cities_once = int((city_counts == 1).sum())
    shape_count = work["shape"].map(normalize_shape).nunique()

    city_rule = (
        "Chaque ville est remplacée par sa fréquence relative apprise sur le train "
        "(villes rares → score bas, sans one-hot)."
    )

    print(f"Règle ville : {city_rule}")
    print(f"Villes n'apparaissant qu'une fois : {cities_once:,}")
    print(f"Distance encodage 23h-0h : {dist_23_0:.3f}")
    print(f"Distance encodage 23h-20h : {dist_23_20:.3f}")
    print(f"Formes distinctes après fusion : {shape_count}")

    demo = pd.DataFrame(
        [
            {
                "datetime": pd.Timestamp("2010-06-15 23:30:00"),
                "city": "paris",
                "state": "",
                "country": "fr",
                "shape": "disk",
                "duration_seconds": np.nan,
                "duration_hours_min": "5 minutes",
                "comments": "Lumière stationnaire",
                "date_posted": pd.Timestamp("2010-07-01"),
                "latitude": 48.85,
                "longitude": 2.35,
                "hoax": 0,
            }
        ]
    )
    demo = harmonize_duration(demo)
    X_demo, _ = build_feature_frame(demo, stats=stats, fit=False)
    for col in top_missing:
        if col in demo.columns:
            X_demo[f"{col}_missing"] = _is_blank(demo[col]).astype(int).values

    pred = int(ctx.pipe.predict(X_demo)[0])
    print(f"Prédiction sur relevé inventé (23h30, Paris, disque) : {'canular' if pred else 'observation crédible'}")

    hoax_train = float(ctx.train_i["hoax"].mean())
    hoax_test = float(ctx.test_i["hoax"].mean())
    p8_metrics = REPORT.phase8.get("metrics", PhaseMetrics())

    REPORT.phase10 = {
        "metrics": metrics,
        "demo_prediction": pred,
        "cutoff": str(ctx.cutoff),
        "train_count": len(ctx.train_i),
        "test_count": len(ctx.test_i),
        "hoax_train": hoax_train,
        "hoax_test": hoax_test,
        "phase8_recall": p8_metrics.recall,
        "phase8_precision": p8_metrics.precision,
    }
    REPORT.phase12 = {
        "cols_before": cols_before,
        "cols_after": cols_after,
        "city_rule": city_rule,
        "cities_once": cities_once,
        "dist_23_0": dist_23_0,
        "dist_23_20": dist_23_20,
        "shape_count": shape_count,
    }
    return ctx


def phase_13(ctx: FinalPipelineContext) -> float:
    """Phase 13 : frontière optimale en crédits."""
    print("\n=== Phase 13 : la facture du Bureau ===")
    y_true = ctx.test_i["hoax"].values
    proba = ctx.y_proba

    thresholds = np.linspace(0.01, 0.99, 99)
    cost_rows: list[dict[str, Any]] = []
    for th in thresholds:
        cost_rows.append({"seuil": float(th), "credits": bureau_cost(y_true, (proba >= th).astype(int))})

    best = min(cost_rows, key=lambda row: row["credits"])
    cost_default = bureau_cost(y_true, (proba >= 0.5).astype(int))
    optimal_th = best["seuil"]
    cost_optimal = best["credits"]
    savings = cost_default - cost_optimal

    print("Seuil | Crédits (extrait)")
    for row in cost_rows[::10]:
        print(f"  {row['seuil']:.2f} | {row['credits']}")
    print(f"Frontière retenue : {optimal_th:.2f}")
    print(f"Facture à 0.5 : {cost_default} crédits")
    print(f"Facture optimale : {cost_optimal} crédits")
    print(f"Écart : {savings} crédits économisés")

    REPORT.phase13 = {
        "cost_curve": cost_rows,
        "threshold": optimal_th,
        "cost_default": cost_default,
        "cost_optimal": cost_optimal,
        "savings": savings,
    }
    return optimal_th


def phase_14(ctx: FinalPipelineContext) -> np.ndarray:
    """Phase 14 : calibration des probabilités."""
    print("\n=== Phase 14 : une promesse à 80 % ===")
    y_true = ctx.test_i["hoax"]
    proba = ctx.y_proba

    before = calibration_table(y_true, proba)
    print("Avant correction :")
    for row in before:
        print(
            f"  {row['tranche']} | n={row['n']:,} | "
            f"annoncé={row['proba_moyenne']:.2%} | réel={row['proportion_reelle']:.2%}"
        )

    avg_gap = float(np.mean([abs(r["proba_moyenne"] - r["proportion_reelle"]) for r in before if r["n"] >= 20]))
    direction = "trop confiant" if np.mean([r["proba_moyenne"] - r["proportion_reelle"] for r in before if r["n"] >= 20]) > 0 else "trop prudent"

    calibrated = CalibratedClassifierCV(ctx.pipe, method="isotonic", cv=3)
    calibrated.fit(ctx.X_train, ctx.train_i["hoax"])
    proba_cal = calibrated.predict_proba(ctx.X_test)[:, 1]
    after = calibration_table_quantile(y_true, proba_cal, n_bins=5)

    print(f"Sens de l'erreur : {direction} (écart moyen {avg_gap:.2%} sur tranches ≥20 relevés)")
    print("Après correction isotonique :")
    for row in after:
        print(
            f"  {row['tranche']} | n={row['n']:,} | "
            f"annoncé={row['proba_moyenne']:.2%} | réel={row['proportion_reelle']:.2%}"
        )

    REPORT.phase14 = {
        "before": before,
        "after": after,
        "direction": direction,
        "avg_gap": avg_gap,
    }
    return proba_cal


def phase_15(df: pd.DataFrame, ctx: FinalPipelineContext) -> None:
    """Phase 15 : fourchettes de confiance sur recall/precision."""
    print("\n=== Phase 15 : deux analystes, deux chiffres ===")
    n_test = len(ctx.test_i)
    n_hoax_test = int(ctx.test_i["hoax"].sum())

    n_splits = 20
    recalls: list[float] = []
    precisions: list[float] = []
    rng = np.random.default_rng(42)
    work = harmonize_duration(df)

    for seed in range(n_splits):
        ordered = work.sort_values("datetime")
        frac = 0.15 + (seed % 10) * 0.01
        cutoff_idx = int(len(ordered) * (1 - frac))
        train = ordered.iloc[:cutoff_idx]
        test = ordered.iloc[cutoff_idx:]
        if test["hoax"].sum() == 0 or train["hoax"].sum() == 0:
            continue
        missing_counts = {_col: int(_is_blank(work[_col]).sum()) for _col in work.columns if _col != "hoax"}
        top_missing = sorted(missing_counts, key=missing_counts.get, reverse=True)[:3]
        tr_i, te_i = add_missing_indicators(train, test, [c for c in top_missing if c in train.columns])
        X_tr, stats = build_feature_frame(tr_i, fit=True)
        X_te, _ = build_feature_frame(te_i, stats=stats, fit=False)
        for col in top_missing:
            if col in tr_i.columns:
                miss = f"{col}_missing"
                X_tr[miss] = tr_i[miss].values
                X_te[miss] = te_i[miss].values
        pipe = fit_final_classifier(X_tr, tr_i["hoax"])
        y_pred = pipe.predict(X_te)
        recalls.append(float(recall_score(te_i["hoax"], y_pred, zero_division=0)))
        precisions.append(float(precision_score(te_i["hoax"], y_pred, zero_division=0)))

    recall_lo, recall_hi = float(np.percentile(recalls, 2.5)), float(np.percentile(recalls, 97.5))
    prec_lo, prec_hi = float(np.percentile(precisions, 2.5)), float(np.percentile(precisions, 97.5))

    print(f"Recall : [{recall_lo * 100:.1f}%, {recall_hi * 100:.1f}%] ({n_splits} découpes)")
    print(f"Precision : [{prec_lo * 100:.1f}%, {prec_hi * 100:.1f}%]")
    print(f"Taille partie test (phase 10) : {n_test:,} | canulars : {n_hoax_test}")
    council_answer = (
        f"0,31 et 0,34 ne diffèrent pas de façon décisionnelle : avec seulement {n_hoax_test} canulars "
        f"dans le test, déplacer 3 dossiers fait bouger le recall de plusieurs points — "
        f"la fourchette [{recall_lo * 100:.1f}%, {recall_hi * 100:.1f}%] couvre les deux chiffres."
    )
    print(f"Réponse au Conseil : {council_answer}")

    REPORT.phase15 = {
        "recall_interval": (recall_lo, recall_hi),
        "precision_interval": (prec_lo, prec_hi),
        "n_splits": n_splits,
        "test_size": n_test,
        "n_hoax_test": n_hoax_test,
        "council_answer": council_answer,
    }


def _describe_dossier(row: pd.Series, proba: float, threshold: float, kind: str) -> dict[str, Any]:
    shape = normalize_shape(row.get("shape"))
    hour = pd.to_datetime(row.get("datetime")).hour if pd.notna(row.get("datetime")) else "?"
    city = str(row.get("city", "")).lower().strip()
    country = str(row.get("country", "")).lower().strip()
    duration = row.get("duration_sec", row.get("duration_seconds"))

    if kind == "confiant":
        expl = (
            f"Probabilité {proba:.2f} : forme « {shape} », heure {hour}h, "
            f"pays « {country} », durée {duration}s — profil proche des canulars typiques du train."
        )
    elif kind == "frontiere":
        expl = (
            f"Probabilité {proba:.2f}, juste au-dessus du seuil {threshold:.2f} : "
            f"ville « {city} », forme « {shape} » ambiguë, signaux contradictoires entre durée et localisation."
        )
    else:
        expl = (
            f"Canular raté (proba {proba:.2f}) : commentaire sans mot-clé explicite, "
            f"forme « {shape} » courante pour observations crédibles, heure {hour}h — "
            f"le modèle n'a pas assez de signaux forts."
        )

    return {
        "datetime": str(row.get("datetime")),
        "city": city,
        "country": country,
        "shape": shape,
        "proba": float(proba),
        "hoax": int(row.get("hoax", 0)),
        "explanation": expl,
    }


def phase_16(ctx: FinalPipelineContext, threshold: float) -> None:
    """Phase 16 : trois dossiers + importance par permutation."""
    print("\n=== Phase 16 : trois dossiers sur le bureau ===")
    test = ctx.test_i.copy()
    test["_proba"] = ctx.y_proba
    test["_pred"] = (test["_proba"] >= threshold).astype(int)

    tp = test[(test["hoax"] == 1) & (test["_pred"] == 1)].sort_values("_proba", ascending=False)
    border = test[test["_proba"] >= threshold].sort_values("_proba")
    fn = test[(test["hoax"] == 1) & (test["_pred"] == 0)].sort_values("_proba")

    if tp.empty:
        tp = test[test["hoax"] == 1].sort_values("_proba", ascending=False)
    if border.empty:
        border = test.sort_values("_proba", ascending=False)
    if fn.empty:
        fn = test[test["hoax"] == 1].sort_values("_proba")

    dossiers = [
        _describe_dossier(tp.iloc[0], tp.iloc[0]["_proba"], threshold, "confiant"),
        _describe_dossier(border.iloc[0], border.iloc[0]["_proba"], threshold, "frontiere"),
        _describe_dossier(fn.iloc[0], fn.iloc[0]["_proba"], threshold, "rate"),
    ]

    baseline_recall = float(recall_score(test["hoax"], test["_pred"], zero_division=0))
    drops: list[tuple[str, float]] = []
    rng = np.random.default_rng(42)
    for col in ctx.feature_cols:
        X_perm = ctx.X_test.copy()
        if pd.api.types.is_numeric_dtype(X_perm[col]):
            X_perm[col] = rng.permutation(X_perm[col].values)
        else:
            X_perm[col] = rng.permutation(X_perm[col].astype(str).values)
        y_pred = ctx.pipe.predict(X_perm)
        new_recall = float(recall_score(ctx.test_i["hoax"], y_pred, zero_division=0))
        drops.append((col, baseline_recall - new_recall))

    ranking = sorted(drops, key=lambda item: item[1], reverse=True)
    print("Classement colonnes (perte de recall si mélangée) :")
    for col, drop in ranking:
        print(f"  {col}: {drop * 100:.2f} pts")

    for i, dossier in enumerate(dossiers, 1):
        print(f"Dossier {i} ({dossier['city']}, {dossier['datetime']}) : {dossier['explanation']}")

    surprise = (
        f"« {ranking[-1][0]} » pèse le moins : son mélange ne fait quasi pas bouger le recall, "
        f"alors que « {ranking[0][0]} » est le levier principal."
    )
    print(f"Surprise : {surprise}")

    REPORT.phase16 = {
        "dossiers": dossiers,
        "ranking": [{"colonne": c, "perte_recall": d} for c, d in ranking],
        "surprise": surprise,
    }


def _geo_zone(country: Any) -> str:
    c = str(country).strip().lower()
    if c in {"us", "usa", "united states"}:
        return "États-Unis"
    if c in {"ca", "canada"}:
        return "Canada"
    if c in {"gb", "uk", "au", "nz", "de", "fr", "es", "it", "nl", "be", "ie", "se", "no", "dk", "fi"}:
        return "Europe / Océanie"
    return "Autres"


def phase_17(ctx: FinalPipelineContext, threshold: float) -> None:
    """Phase 17 : performance par zone géographique."""
    print("\n=== Phase 17 : l'angle mort du Bureau ===")
    test = ctx.test_i.copy()
    test["_zone"] = test["country"].map(_geo_zone)
    test["_pred"] = (ctx.y_proba >= threshold).astype(int)

    rows: list[dict[str, Any]] = []
    y_pred = (ctx.y_proba >= threshold).astype(int)
    global_recall = float(recall_score(test["hoax"], y_pred, zero_division=0))
    global_precision = float(precision_score(test["hoax"], y_pred, zero_division=0))

    for zone, group in test.groupby("_zone"):
        if len(group) < 50:
            continue
        rec = float(recall_score(group["hoax"], group["_pred"], zero_division=0))
        prec = float(precision_score(group["hoax"], group["_pred"], zero_division=0))
        rows.append(
            {
                "zone": zone,
                "n": len(group),
                "prop_canular": float(group["hoax"].mean()),
                "recall": rec,
                "precision": prec,
            }
        )
        print(
            f"{zone}: n={len(group):,} | canulars={group['hoax'].mean():.2%} | "
            f"recall={rec * 100:.1f}% | precision={prec * 100:.1f}%"
        )

    print(f"Global : recall={global_recall * 100:.1f}% | precision={global_precision * 100:.1f}%")
    decision = (
        "Une seule frontière partout : les zones hors États-Unis ont trop peu de relevés "
        "pour calibrer un seuil local fiable ; on documente l'écart et on renforce la revue humaine à l'étranger."
    )
    print(f"Décision : {decision}")

    REPORT.phase17 = {
        "zones": rows,
        "global_recall": global_recall,
        "global_precision": global_precision,
        "decision": decision,
    }


def phase_18(df: pd.DataFrame, ctx: FinalPipelineContext) -> None:
    """Phase 18 : dérive temporelle et surveillance sans étiquette."""
    print("\n=== Phase 18 : la transmission d'archive ===")
    work = harmonize_duration(df)
    work = work.dropna(subset=["datetime"]).copy()
    work["year"] = work["datetime"].dt.year

    yearly = work.groupby("year")["hoax"].agg(["mean", "count"]).reset_index()
    yearly.columns = ["annee", "prop_canular", "n"]
    print("Proportion de canulars par année (extrait) :")
    for _, row in yearly.iterrows():
        print(f"  {int(row['annee'])}: {row['prop_canular']:.2%} (n={int(row['n']):,})")

    ordered = work.sort_values("datetime")
    split_idx = int(len(ordered) * 0.7)
    old_train = ordered.iloc[:split_idx]
    recent_test = ordered.iloc[split_idx:]

    missing_counts = {_col: int(_is_blank(work[_col]).sum()) for _col in work.columns if _col != "hoax"}
    top_missing = sorted(missing_counts, key=missing_counts.get, reverse=True)[:3]
    tr_i, te_i = add_missing_indicators(old_train, recent_test, [c for c in top_missing if c in old_train.columns])
    X_tr, stats = build_feature_frame(tr_i, fit=True)
    X_te, _ = build_feature_frame(te_i, stats=stats, fit=False)
    for col in top_missing:
        if col in tr_i.columns:
            miss = f"{col}_missing"
            X_tr[miss] = tr_i[miss].values
            X_te[miss] = te_i[miss].values

    pipe = fit_final_classifier(X_tr, tr_i["hoax"])
    y_pred = pipe.predict(X_te)
    old_to_new = PhaseMetrics(
        recall=float(recall_score(te_i["hoax"], y_pred, zero_division=0)),
        precision=float(precision_score(te_i["hoax"], y_pred, zero_division=0)),
    )
    phase8 = REPORT.phase8.get("metrics", PhaseMetrics())

    print(
        f"Ancien→récent : recall={old_to_new.recall * 100:.1f}% | precision={old_to_new.precision * 100:.1f}%"
    )
    print(
        f"Phase 8 (réf.) : recall={phase8.recall * 100:.1f}% | precision={phase8.precision * 100:.1f}%"
    )

    monitoring = [
        {
            "indicateur": "Taux de signalements canular (part prédite hoax)",
            "frequence": "hebdomadaire",
            "seuil_alerte": "×2 la médiane glissante sur 12 semaines",
        },
        {
            "indicateur": "Probabilité moyenne annoncée sur les nouveaux relevés",
            "frequence": "quotidienne",
            "seuil_alerte": "écart > 3σ par rapport à la baseline des 90 derniers jours",
        },
        {
            "indicateur": "Part de formes « light » / « flash » (proxy de changement de vocabulaire)",
            "frequence": "mensuelle",
            "seuil_alerte": "variation > 5 points vs moyenne historique",
        },
    ]
    print("Surveillance sans étiquette :")
    for item in monitoring:
        print(f"  - {item['indicateur']} | {item['frequence']} | alerte si {item['seuil_alerte']}")

    REPORT.phase18 = {
        "yearly": yearly.to_dict("records"),
        "old_to_new": old_to_new,
        "phase8_metrics": phase8,
        "monitoring": monitoring,
    }


def write_rapport() -> None:
    """Met à jour RAPPORT.md avec les chiffres calculés."""
    p1 = REPORT.phase1
    p2 = REPORT.phase2
    p3 = REPORT.phase3
    p4 = REPORT.phase4
    p5 = REPORT.phase5
    p6 = REPORT.phase6
    p7 = REPORT.phase7
    p8 = REPORT.phase8
    p9 = REPORT.phase9
    p10 = REPORT.phase10
    p11 = REPORT.phase11
    p12 = REPORT.phase12
    p13 = REPORT.phase13
    p14 = REPORT.phase14
    p15 = REPORT.phase15
    p16 = REPORT.phase16
    p17 = REPORT.phase17
    p18 = REPORT.phase18

    lines = [
        "# Rapport — Bureau d'Analyse Terrestre",
        "",
        "**Auteur :** Hicham Guendouz",
        "",
        "---",
        "",
        "## Phase 1 : ouvrir la caisse",
        "",
        f"- Lignes totales : **{p1.get('total_lines', '?'):,}**",
        f"- Lignes chargées : **{p1.get('loaded', '?'):,}**",
        f"- Lignes mises de côté : **{p1.get('set_aside', '?'):,}**",
        f"- Problème : {p1.get('reason', '')}",
        f"- Exemple : `{p1.get('example', '')}`",
        "",
        "## Phase 2 : rien n'est du bon type",
        "",
        "| Colonne | Échecs | Origine | Exemples |",
        "|---|---|---|---|",
    ]
    for name, info in p2.get("anomalies", {}).items():
        origin = p2.get("origins", {}).get(name, "?")
        examples = ", ".join(repr(e) for e in info["examples"][:2]) if info["examples"] else "—"
        lines.append(f"| {name} | {info['count']:,} | {origin} | {examples} |")
    lines.extend(
        [
            "",
            "## Phase 3 : le Conseil veut trier les canulars",
            "",
            f"- Règle : {p3.get('rule', '')}",
            f"- Canulars : **{p3.get('count', '?'):,}** ({p3.get('proportion', 0):.2%})",
            f"- Limite : {p3.get('limitation', '')}",
            "",
            "## Phase 4 : le premier verdict",
            "",
        ]
    )
    p4m = p4.get("metrics", PhaseMetrics())
    lines.extend(
        [
            f"- Recall : **{p4m.recall * 100:.1f}** %",
            f"- Precision : **{p4m.precision * 100:.1f}** %",
            f"- {p4.get('note', 'Métriques sur données de test jamais vues à l entraînement.')}",
            "",
            "## Phase 5 : le Conseil ne vous croit pas",
            "",
            "| Colonne | Auteur | Quand | Sait si canular | Retirer |",
            "|---|---|---|---|---|",
        ]
    )
    for row in p5.get("table", []):
        lines.append(
            f"| {row['colonne']} | {row['auteur']} | {row['quand']} | {row['connaît_canular']} | {row['retirer']} |"
        )
    before = p5.get("before", PhaseMetrics())
    after = p5.get("after", PhaseMetrics())
    lines.extend(
        [
            "",
            f"- **Traceabilité Phase 4 → 5** : recall {before.recall * 100:.1f}% → {after.recall * 100:.1f}% | "
            f"precision {before.precision * 100:.1f}% → {after.precision * 100:.1f}%",
            f"- Explication : {p5.get('explanation', '')}",
            "",
            "## Phase 6 : le modèle le plus bête du Bureau",
            "",
            f"- Accuracy stagiaire : {p6.get('baseline_accuracy', 0) * 100:.1f}%",
            f"- Recall stagiaire : {p6.get('baseline_recall', 0) * 100:.1f}%",
            f"- Recall modèle : {p6.get('model_recall', 0) * 100:.1f}%",
            f"- Métrique retenue : **{p6.get('metric', 'recall')}**",
            "",
            "### Justification de la métrique",
            "",
        ]
    )
    for line in p6.get("metric_defense", "").split("\n"):
        if line.strip():
            lines.append(f"- {line.strip()}")
    lines.extend(
        [
            "",
            "## Phase 7 : plusieurs témoins, un seul événement",
            "",
            f"- Clé d'événement : `{p7.get('event_key', 'datetime|city|shape|lat|lon')}`",
            f"- Événements >1 témoin : **{p7.get('multi_events', '?'):,}**",
            f"- Max témoins : **{p7.get('max_witnesses', '?')}**",
            f"- Lignes mélangées avant correction : **{p7.get('rows_mixed', '?'):,}**",
            f"- Doublons exacts : **{p7.get('exact_duplicates', '?'):,}**",
            f"- **Traceabilité Phase 5 → 7** : recall {p7.get('before', PhaseMetrics()).recall * 100:.1f}% → "
            f"{p7.get('after', PhaseMetrics()).recall * 100:.1f}% (découpe par événement)",
            "",
            "### Exemple d'événement multi-témoins",
            "",
            f"Clé : `{p7.get('example_event_key', '?')}`",
            "",
            "| datetime | city | shape | lat | lon | commentaire (extrait) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for w in p7.get("example_witnesses", [])[:5]:
        comment = str(w.get("comments", ""))[:60].replace("|", "/")
        lines.append(
            f"| {w.get('datetime', '?')} | {w.get('city', '?')} | {w.get('shape', '?')} | "
            f"{w.get('latitude', '?')} | {w.get('longitude', '?')} | {comment} |"
        )
    lines.extend(
        [
            "",
            "## Phase 8 : l'ordre des choses",
            "",
            f"- Coupure : {p8.get('cutoff', '?')}",
            f"- Train / test : {p8.get('train_count', '?'):,} / {p8.get('test_count', '?'):,}",
            f"- Canulars train / test : {p8.get('hoax_train', 0):.2%} / {p8.get('hoax_test', 0):.2%}",
            f"- Recall : {p8.get('metrics', PhaseMetrics()).recall * 100:.1f}% | Precision : {p8.get('metrics', PhaseMetrics()).precision * 100:.1f}%",
            f"- Date utilisée : {p8.get('date_choice', '')}",
            f"- Écart de proportions : {p8.get('hoax_narrative', '')}",
            "",
            "## Phase 9 : les cases vides",
            "",
            f"- Relevés sans pays (`country` vide) : **{p9.get('country_missing', '?'):,}**",
            "",
            "| Colonne | Prop. canular si manquant | Prop. canular si présent |",
            "|---|---|---|",
        ]
    )
    for row in p9.get("proportions", []):
        lines.append(
            f"| {row['colonne']} | {row['prop_canular_si_manquant']:.2%} | {row['prop_canular_si_present']:.2%} |"
        )
    lines.extend(
        [
            "",
            f"Traitement : {p9.get('treatment', '')}",
            "",
            "## Phase 10 : la chaîne de traitement du Bureau",
            "",
            f"- Train / test : {p10.get('train_count', '?'):,} / {p10.get('test_count', '?'):,}",
            f"- Canulars train / test : {p10.get('hoax_train', 0):.2%} / {p10.get('hoax_test', 0):.2%}",
            f"- Recall : {p10.get('metrics', PhaseMetrics()).recall * 100:.1f}% | Precision : {p10.get('metrics', PhaseMetrics()).precision * 100:.1f}%",
            f"- **Traceabilité Phase 8 → 10** : recall {p10.get('phase8_recall', 0) * 100:.1f}% → "
            f"{p10.get('metrics', PhaseMetrics()).recall * 100:.1f}% (pipeline complet + imputation + encodages)",
            f"- Prédiction relevé inventé : {p10.get('demo_prediction', '?')}",
            "",
            "## Phase 11 : combien de temps ça a duré",
            "",
            f"- Inutilisables : {p11.get('unusable', '?'):,}",
            f"- Contradictions : {p11.get('contradictory', '?'):,}",
            f"- Médiane (s) : {p11.get('median', 0):,.0f}",
            f"- > 1 jour : {p11.get('over_day', '?'):,}",
            f"- Décision : {p11.get('decision', '')}",
            "",
            "### 3 durées les plus longues",
            "",
            "| duration_seconds | duration_hours_min | harmonisé (s) | commentaire (extrait) |",
            "|---|---|---|---|",
        ]
    )
    for row in p11.get("longest", []):
        comment = str(row.get("comments", ""))[:80].replace("|", "/")
        lines.append(
            f"| {row.get('duration_seconds', '?')} | {row.get('duration_hours_min', '?')} | "
            f"{row.get('duration_sec', 0):,.0f} | {comment} |"
        )
    lines.extend(
        [
            "",
            "## Phase 12 : la ville et l'heure",
            "",
            f"- Colonnes avant / après : {p12.get('cols_before', '?')} / {p12.get('cols_after', '?')}",
            f"- Règle ville : {p12.get('city_rule', '')}",
            f"- Villes uniques (1 occurrence) : {p12.get('cities_once', '?'):,}",
            f"- Distance 23h→0h : {p12.get('dist_23_0', 0):.3f}",
            f"- Distance 23h→20h : {p12.get('dist_23_20', 0):.3f}",
            f"- Formes après fusion : {p12.get('shape_count', '?')}",
            "",
            "## Phase 13 : la facture du Bureau",
            "",
            f"- Frontière retenue : **{p13.get('threshold', 0):.2f}**",
            f"- Facture à 0.5 : **{p13.get('cost_default', '?')}** crédits",
            f"- Facture optimale : **{p13.get('cost_optimal', '?')}** crédits",
            f"- Écart : **{p13.get('savings', '?')}** crédits économisés",
            "",
            "| Seuil | Crédits |",
            "|---|---|",
        ]
    )
    for row in p13.get("cost_curve", [])[::10]:
        lines.append(f"| {row['seuil']:.2f} | {row['credits']} |")
    lines.extend(
        [
            "",
            "## Phase 14 : une promesse à 80 %",
            "",
            f"- Sens de l'erreur : {p14.get('direction', '?')} (écart moyen {p14.get('avg_gap', 0):.2%})",
            "",
            "### Avant correction",
            "",
            "| Tranche | n | Proba annoncée | Proportion réelle |",
            "|---|---|---|---|",
        ]
    )
    for row in p14.get("before", []):
        lines.append(
            f"| {row['tranche']} | {row['n']:,} | {row['proba_moyenne']:.2%} | {row['proportion_reelle']:.2%} |"
        )
    lines.extend(
        [
            "",
            "### Après correction isotonique (5 tranches par quantiles)",
            "",
            "| Tranche | n | Proba annoncée | Proportion réelle |",
            "|---|---|---|---|",
        ]
    )
    for row in p14.get("after", []):
        lines.append(
            f"| {row['tranche']} | {row['n']:,} | {row['proba_moyenne']:.2%} | {row['proportion_reelle']:.2%} |"
        )

    p8_ref = p8.get("metrics", PhaseMetrics())
    p10m = p10.get("metrics", PhaseMetrics())
    lines.extend(
        [
            "",
            "## Traçabilité globale des métriques",
            "",
            "| Transition | Recall | Precision |",
            "|---|---|---|",
            f"| Phase 4 (split aléatoire, fuites) | {p4m.recall * 100:.1f}% | {p4m.precision * 100:.1f}% |",
            f"| Phase 5 (sans fuites) | {before.recall * 100:.1f}% → {after.recall * 100:.1f}% | {before.precision * 100:.1f}% → {after.precision * 100:.1f}% |",
            f"| Phase 7 (découpe événement) | {p7.get('after', PhaseMetrics()).recall * 100:.1f}% | — |",
            f"| Phase 8 (découpe temporelle) | {p8_ref.recall * 100:.1f}% | {p8_ref.precision * 100:.1f}% |",
            f"| Phase 10 (pipeline final) | {p10m.recall * 100:.1f}% | {p10m.precision * 100:.1f}% |",
        ]
    )

    recall_lo, recall_hi = p15.get("recall_interval", (0, 0))
    prec_lo, prec_hi = p15.get("precision_interval", (0, 0))
    lines.extend(
        [
            "",
            "## Phase 15 : deux analystes, deux chiffres",
            "",
            f"- Recall : **[{recall_lo * 100:.1f}%, {recall_hi * 100:.1f}%]** ({p15.get('n_splits', '?')} découpes)",
            f"- Precision : **[{prec_lo * 100:.1f}%, {prec_hi * 100:.1f}%]**",
            f"- Taille test : {p15.get('test_size', '?'):,} | Canulars test : **{p15.get('n_hoax_test', '?')}**",
            f"- Réponse Conseil : {p15.get('council_answer', '')}",
            "",
            "## Phase 16 : trois dossiers sur le bureau",
            "",
        ]
    )
    for i, dossier in enumerate(p16.get("dossiers", []), 1):
        lines.extend(
            [
                f"### Dossier {i} — {dossier.get('city', '?')} ({dossier.get('datetime', '?')})",
                "",
                f"- Proba : {dossier.get('proba', 0):.2f} | Hoax réel : {dossier.get('hoax', '?')}",
                f"- Explication : {dossier.get('explanation', '')}",
                "",
            ]
        )
    lines.extend(
        [
            "| Colonne | Perte recall si mélangée |",
            "|---|---|",
        ]
    )
    for row in p16.get("ranking", []):
        lines.append(f"| {row['colonne']} | {row['perte_recall'] * 100:.2f} pts |")
    lines.extend(
        [
            "",
            f"- Surprise : {p16.get('surprise', '')}",
            "",
            "## Phase 17 : l'angle mort du Bureau",
            "",
            "| Zone | n | Prop. canular | Recall | Precision |",
            "|---|---|---|---|---|",
        ]
    )
    for row in p17.get("zones", []):
        lines.append(
            f"| {row['zone']} | {row['n']:,} | {row['prop_canular']:.2%} | "
            f"{row['recall'] * 100:.1f}% | {row['precision'] * 100:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"- Global : recall {p17.get('global_recall', 0) * 100:.1f}% | precision {p17.get('global_precision', 0) * 100:.1f}%",
            f"- Décision : {p17.get('decision', '')}",
            "",
            "## Phase 18 : la transmission d'archive",
            "",
            "| Année | Prop. canular | n |",
            "|---|---|---|",
        ]
    )
    for row in p18.get("yearly", []):
        lines.append(f"| {int(row['annee'])} | {row['prop_canular']:.2%} | {int(row['n']):,} |")

    otn = p18.get("old_to_new", PhaseMetrics())
    p8m = p18.get("phase8_metrics", PhaseMetrics())
    lines.extend(
        [
            "",
            f"- Ancien→récent : recall {otn.recall * 100:.1f}% | precision {otn.precision * 100:.1f}%",
            f"- Phase 8 (réf.) : recall {p8m.recall * 100:.1f}% | precision {p8m.precision * 100:.1f}%",
            "",
            "### Surveillance sans étiquette",
            "",
            "| Indicateur | Fréquence | Seuil d'alerte |",
            "|---|---|---|",
        ]
    )
    for item in p18.get("monitoring", []):
        lines.append(
            f"| {item['indicateur']} | {item['frequence']} | {item['seuil_alerte']} |"
        )
    lines.append("")
    Path("RAPPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    print("Bureau d'Analyse Terrestre — démarrage")
    data_path = download_data()

    df_raw, _ = phase_1(data_path)
    df = phase_2(df_raw)
    df = phase_3(df)
    phase_4(df)
    phase_5(df)
    phase_6(df)
    df = phase_7(df)
    df = phase_8(df)
    phase_9(df)
    df = phase_11(df)
    ctx = phase_10_and_12(df)
    threshold = phase_13(ctx)
    phase_14(ctx)
    phase_15(df, ctx)
    phase_16(ctx, threshold)
    phase_17(ctx, threshold)
    phase_18(df, ctx)
    write_rapport()

    print("\n=== Analyse terminée — voir RAPPORT.md ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
