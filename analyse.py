#!/usr/bin/env python3
"""
Bureau d'Analyse Terrestre — OVNI (Klaxo-3)
Script reproductible : téléchargement des données puis exécution des 18 phases.
Auteur : Hicham Guendouz
"""

from __future__ import annotations

import sys
import warnings

from bureau.data import download_data
from bureau.phases import (
    phase_1,
    phase_10_and_12,
    phase_11,
    phase_13,
    phase_14,
    phase_15,
    phase_16,
    phase_17,
    phase_18,
    phase_2,
    phase_3,
    phase_4,
    phase_5,
    phase_6,
    phase_7,
    phase_8,
    phase_9,
)
from bureau.report import write_rapport

warnings.filterwarnings("ignore", category=FutureWarning)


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
