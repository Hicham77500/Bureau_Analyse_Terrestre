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

## Fichiers

- `analyse.py` — script reproductible (rendu final)
- `RAPPORT.md` — rapport lu par le Conseil, une section par phase
- `exploration.ipynb` — notebook de travail (exploration et itérations)
- `docs/partie1-1_reception_des_releves.pdf` — phases 1–6
- `docs/partie1-2_le_conseil_renvoie_le_rapport.pdf` — phases 7–12
- `docs/partie1-3_defendre_une_decision.pdf` — phases 13–18
