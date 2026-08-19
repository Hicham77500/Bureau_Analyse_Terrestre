# Bureau d'Analyse Terrestre

Projet OVNI — Organisation Vraiment Novatrice de l'Intelligence.  
Analyse des relevés de la sonde Klaxo-3 (Machine Learning Avancé, Partie 1).

**Auteur :** Hicham Guendouz

## Lancement

```bash
python analyse.py
```

Le script télécharge les données puis exécute les 18 phases d'analyse de bout en bout.

## Données

Source : [ufo-complete-geocoded-time-standardized.csv](https://raw.githubusercontent.com/planetsig/ufo-reports/master/csv-data/ufo-complete-geocoded-time-standardized.csv)

Le fichier CSV n'est pas versionné (~15 Mo). Il est téléchargé automatiquement sous le nom `releves_klaxo3.csv`.

## Structure du projet

```
Bureau_Analyse_Terrestre/
├── analyse.py              # point d'entrée (orchestrateur)
├── bureau/
│   ├── config.py           # constantes, URLs, colonnes, regex
│   ├── data.py             # téléchargement, chargement, parsing durées
│   ├── features.py         # encodage ville/heure/shape, harmonisation durée
│   ├── model.py            # pipelines, évaluation, calibration
│   ├── phases.py           # les 18 phases d'analyse
│   ├── report.py           # génération template-driven de RAPPORT.md
│   └── types.py            # PhaseMetrics, Report, contexte pipeline
├── RAPPORT.md              # rapport lu par le Conseil, une section par phase
├── exploration.ipynb       # notebook de travail (exploration et itérations)
└── docs/                   # énoncés PDF des phases
```

## Fichiers principaux

- `analyse.py` — lance l'analyse complète
- `bureau/` — modules Python (logique métier)
- `RAPPORT.md` — rapport lu par le Conseil, une section par phase
- `exploration.ipynb` — notebook de travail (exploration et itérations)
- `docs/partie1-1_reception_des_releves.pdf` — phases 1–6
- `docs/partie1-2_le_conseil_renvoie_le_rapport.pdf` — phases 7–12
- `docs/partie1-3_defendre_une_decision.pdf` — phases 13–18
