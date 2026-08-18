# Rapport — Bureau d'Analyse Terrestre

**Auteur :** Hicham Guendouz

---

## Phase 1 : ouvrir la caisse

- Lignes totales : **88,875**
- Lignes chargées : **88,679**
- Lignes mises de côté : **196**
- Problème : Ces lignes n'ont pas exactement 11 champs après parsing CSV (virgules non échappées dans le commentaire, retours à la ligne internes, ou colonnes tronquées).
- Exemple : `10/1/2006 12:00,,,,,0,,,((EDITORIAL COMMENT ABOUT THE UFO PHENOMEN))  ufo+alien+reptiles,10/30/2006,0,0`

## Phase 2 : rien n'est du bon type

- **datetime** : 1,220 échecs — ex. ['10/10/2005 24:00', '10/11/1994 24:00', '10/11/2006 24:00']
- **date_posted** : 0 échecs — ex. []
- **duration_seconds** : 3 échecs — ex. ['2`', '8`', '0.5`']
- **duration_hours_min** : 8,876 échecs — ex. ['several minutes', 'one hour?', '4.5 or more min.']
- **latitude** : 1 échecs — ex. ['33q.200088']
- **longitude** : 0 échecs — ex. []

## Phase 3 : le Conseil veut trier les canulars

- Règle : Un relevé est marqué canular si son commentaire contient un mot-clé indiquant une explication ordinaire ou un faux signalement (hoax, avion, météore, lanterne chinoise, etc.).
- Canulars : **5,002** (5.64%)
- Limite : Faux négatif : un canular sans mot-clé explicite dans le commentaire reste classé comme observation « réelle ».

## Phase 4 : le premier verdict

- Recall : **48.9** %
- Precision : **97.8** %

## Phase 5 : le Conseil ne vous croit pas

| Colonne | Auteur | Quand | Sait si canular | Retirer |
|---|---|---|---|---|
| datetime | témoin | observation | non | non |
| city / state / country | témoin | observation | non | non |
| shape | témoin | observation | non | non |
| duration_seconds / duration_hours_min | témoin | observation | non | non |
| comments | témoin (+ modération) | soumission / relecture | oui (mot-clé explicite) | oui |
| date_posted | plateforme | publication | oui (corrélation temporelle) | oui |
| latitude / longitude | géocodeur | post-traitement | non directement | non |

- Avant : recall 48.9%, precision 97.8%
- Après : recall 1.4%, precision 13.5%
- Explication : Le recall/precision initiaux étaient artificiellement élevés : la cible hoax est définie par des mots-clés présents dans `comments`, donc le modèle trichait en mémorisant le texte.

## Phase 6 : le modèle le plus bête du Bureau

- Accuracy stagiaire : 94.4%
- Recall stagiaire : 0.0%
- Recall modèle : 1.4%
- Métrique retenue : recall

## Phase 7 : plusieurs témoins, un seul événement

- Événements >1 témoin : **690**
- Max témoins : **9**
- Lignes mélangées avant correction : **522**
- Doublons exacts : **18**
- Recall avant/après : 1.4% → 0.8%

## Phase 8 : l'ordre des choses

- Coupure : 2012-03-22 08:30:00
- Train / test : 70,943 / 17,736
- Canulars train / test : 5.76% / 5.16%
- Recall : 0.8% | Precision : 6.5%
- Date utilisée : datetime (observation)

## Phase 9 : les cases vides

| Colonne | Prop. canular si manquant | Prop. canular si présent |
|---|---|---|
| country | 5.35% | 5.69% |
| state | 4.82% | 5.72% |
| duration_hours_min | 7.06% | 5.59% |

Traitement : Imputation médiane / mode **sur le train uniquement** + indicateur binaire `*_missing` pour conserver le signal de la case vide.

## Phase 10 : la chaîne de traitement du Bureau

- Recall : 0.2%
- Precision : 8.3%
- Prédiction relevé inventé : 0

## Phase 11 : combien de temps ça a duré

- Inutilisables : 4
- Contradictions : 1,487
- Médiane (s) : 120
- > 1 jour : 189
- Décision : On privilégie duration_seconds quand les deux colonnes divergent fortement ; sinon on complète avec le parsing textuel de duration_hours_min.

## Phase 12 : la ville et l'heure

- Colonnes avant / après : 8 / 12
- Règle ville : Chaque ville est remplacée par sa fréquence relative apprise sur le train (villes rares → score bas, sans one-hot).
- Villes uniques (1 occurrence) : 14,177
- Distance 23h→0h : 0.261
- Distance 23h→20h : 0.765
- Formes après fusion : 27
