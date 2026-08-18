#!/usr/bin/env python3
"""
Bureau d'Analyse Terrestre — OVNI (Klaxo-3)
Script reproductible : téléchargement des données puis exécution des 12 phases.
Auteur : Hicham Guendouz
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

DATA_URL = (
    "https://raw.githubusercontent.com/planetsig/ufo-reports/master/"
    "csv-data/ufo-complete-geocoded-time-standardized.csv"
)
DATA_FILE = Path("releves_klaxo3.csv")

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


def phase_1(data_path: Path) -> None:
    """Phase 1 : ouvrir la caisse — chargement du fichier."""
    print("\n=== Phase 1 : ouvrir la caisse ===")
    # TODO: implémenter le chargement et compter lignes totales / chargées / mises à part
    raise NotImplementedError("Phase 1 à implémenter")


def phase_2(df) -> None:
    """Phase 2 : conversion des types."""
    print("\n=== Phase 2 : rien n'est du bon type ===")
    raise NotImplementedError("Phase 2 à implémenter")


def phase_3(df) -> None:
    """Phase 3 : détection des canulars."""
    print("\n=== Phase 3 : le Conseil veut trier les canulars ===")
    raise NotImplementedError("Phase 3 à implémenter")


def phase_4(df) -> None:
    """Phase 4 : premier modèle de classification."""
    print("\n=== Phase 4 : le premier verdict ===")
    raise NotImplementedError("Phase 4 à implémenter")


def phase_5(df) -> None:
    """Phase 5 : audit fuite de données."""
    print("\n=== Phase 5 : le Conseil ne vous croit pas ===")
    raise NotImplementedError("Phase 5 à implémenter")


def phase_6(df) -> None:
    """Phase 6 : baseline du stagiaire."""
    print("\n=== Phase 6 : le modèle le plus bête du Bureau ===")
    raise NotImplementedError("Phase 6 à implémenter")


def phase_7(df) -> None:
    """Phase 7 : découpe par événement (multi-témoins)."""
    print("\n=== Phase 7 : plusieurs témoins, un seul événement ===")
    raise NotImplementedError("Phase 7 à implémenter")


def phase_8(df) -> None:
    """Phase 8 : découpe temporelle."""
    print("\n=== Phase 8 : l'ordre des choses ===")
    raise NotImplementedError("Phase 8 à implémenter")


def phase_9(df) -> None:
    """Phase 9 : gestion des valeurs manquantes."""
    print("\n=== Phase 9 : les cases vides ===")
    raise NotImplementedError("Phase 9 à implémenter")


def phase_10(df) -> None:
    """Phase 10 : pipeline sans fuite (fit sur train seulement)."""
    print("\n=== Phase 10 : la chaîne de traitement du Bureau ===")
    raise NotImplementedError("Phase 10 à implémenter")


def phase_11(df) -> None:
    """Phase 11 : harmonisation des durées."""
    print("\n=== Phase 11 : combien de temps ça a duré ===")
    raise NotImplementedError("Phase 11 à implémenter")


def phase_12(df) -> None:
    """Phase 12 : encodage ville, heure et shape."""
    print("\n=== Phase 12 : la ville et l'heure ===")
    raise NotImplementedError("Phase 12 à implémenter")


def main() -> int:
    print("Bureau d'Analyse Terrestre — démarrage")
    data_path = download_data()

    # Les phases seront enchaînées au fur et à mesure de l'implémentation.
    # Pour l'instant, seul le téléchargement est opérationnel.
    print(f"\nFichier prêt : {data_path} ({data_path.stat().st_size:,} octets)")
    print(f"Colonnes attendues ({len(COLUMNS)}) : {', '.join(COLUMNS)}")
    print("\nPhases 1–12 : squelette en place, implémentation à venir.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
