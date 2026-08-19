"""Constantes, URLs, colonnes et expressions régulières."""

from __future__ import annotations

import re
from pathlib import Path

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

SAFE_COLS = [
    "city",
    "state",
    "country",
    "shape",
    "duration_seconds",
    "duration_hours_min",
    "latitude",
    "longitude",
]

LEAKY_COLS = [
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

LEAKAGE_TABLE = [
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

MONITORING_INDICATORS = [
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
