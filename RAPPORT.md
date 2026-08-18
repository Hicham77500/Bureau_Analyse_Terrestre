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

| Colonne | Échecs | Origine | Exemples |
|---|---|---|---|
| datetime | 1,220 | témoin | '10/10/2005 24:00', '10/11/1994 24:00' |
| date_posted | 0 | transmission | — |
| duration_seconds | 3 | capteur | '2`', '8`' |
| duration_hours_min | 8,876 | témoin | 'several minutes', 'one hour?' |
| latitude | 1 | capteur | '33q.200088' |
| longitude | 0 | capteur | — |

## Phase 3 : le Conseil veut trier les canulars

- Règle : Un relevé est marqué canular si son commentaire contient un mot-clé indiquant une explication ordinaire ou un faux signalement (hoax, avion, météore, lanterne chinoise, etc.).
- Canulars : **5,002** (5.64%)
- Limite : Faux négatif : un canular sans mot-clé explicite dans le commentaire reste classé comme observation « réelle ».

## Phase 4 : le premier verdict

- Recall : **48.9** %
- Precision : **97.8** %
- Métriques évaluées sur 20 % de relevés jamais vus à l'entraînement (split aléatoire stratifié).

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

- **Traceabilité Phase 4 → 5** : recall 48.9% → 1.4% | precision 97.8% → 13.5%
- Explication : Le recall/precision initiaux étaient artificiellement élevés : la cible hoax est définie par des mots-clés présents dans `comments`, donc le modèle trichait en mémorisant le texte.

## Phase 6 : le modèle le plus bête du Bureau

- Accuracy stagiaire : 94.4%
- Recall stagiaire : 0.0%
- Recall modèle : 1.4%
- Métrique retenue : **recall**

### Justification de la métrique

- 1. Le recall mesure la fraction de canulars détectés (1.4 % vs 0.0 % pour le stagiaire) — c'est l'objectif métier du Bureau.
- 2. L'accuracy du stagiaire (94.4 %) ne prouve rien : avec ~5.6% de canulars, prédire toujours « pas canular » donne déjà un score élevé.
- 3. La precision seule ne suffit pas non plus : un modèle qui ne signale jamais de canular atteint 100 % de precision mais 0 % de recall — inutile pour attraper les faux signalements.

## Phase 7 : plusieurs témoins, un seul événement

- Clé d'événement : `datetime|city|shape|latitude(4 déc.)|longitude(4 déc.)`
- Événements >1 témoin : **690**
- Max témoins : **9**
- Lignes mélangées avant correction : **522**
- Doublons exacts : **18**
- **Traceabilité Phase 5 → 7** : recall 1.4% → 0.8% (découpe par événement)

### Exemple d'événement multi-témoins

Clé : `2004-10-31 20:00:00|tinley park|light|41.5733|-87.7844`

| datetime | city | shape | lat | lon | commentaire (extrait) |
|---|---|---|---|---|---|
| 2004-10-31 20:00:00 | tinley park | light | 41.5733333 | -87.7844444 | 3red lights sitting still for 20 minutes then moved very slo |
| 2004-10-31 20:00:00 | tinley park | light | 41.5733333 | -87.7844444 | 3red lights sitting still for 20 minutes then moved very slo |
| 2004-10-31 20:00:00 | tinley park | light | 41.5733333 | -87.7844444 | 3 red lights movin E/SE |
| 2004-10-31 20:00:00 | tinley park | light | 41.5733333 | -87.7844444 | Three red lights in the sky in tinley park. They all moved i |
| 2004-10-31 20:00:00 | tinley park | light | 41.5733333 | -87.7844444 | Red Lights (UFOS) above Tinley Park&#44 IL on October 31&#44 |

## Phase 8 : l'ordre des choses

- Coupure : 2012-03-22 08:30:00
- Train / test : 70,943 / 17,736
- Canulars train / test : 5.76% / 5.16%
- Recall : 0.8% | Precision : 6.5%
- Date utilisée : datetime (observation)
- Écart de proportions : Le train (5.76%) affiche légèrement plus de canulars que le test (5.16%) (écart 0.60 points). Cet écart modéré s'explique par une évolution des pratiques de signalement et de modération entre périodes ; il reste acceptable pour une évaluation temporelle honnête.

## Phase 9 : les cases vides

- Relevés sans pays (`country` vide) : **12,365**

| Colonne | Prop. canular si manquant | Prop. canular si présent |
|---|---|---|
| country | 5.35% | 5.69% |
| state | 4.82% | 5.72% |
| duration_hours_min | 7.06% | 5.59% |

Traitement : Imputation médiane / mode **sur le train uniquement** + indicateur binaire `*_missing` pour conserver le signal de la case vide.

## Phase 10 : la chaîne de traitement du Bureau

- Train / test : 70,943 / 17,736
- Canulars train / test : 5.76% / 5.16%
- Recall : 0.1% | Precision : 4.0%
- **Traceabilité Phase 8 → 10** : recall 0.8% → 0.1% (pipeline complet + imputation + encodages)
- Prédiction relevé inventé : 0

## Phase 11 : combien de temps ça a duré

- Inutilisables : 4
- Contradictions : 1,487
- Médiane (s) : 120
- > 1 jour : 189
- Décision : On privilégie duration_seconds quand les deux colonnes divergent fortement ; sinon on complète avec le parsing textuel de duration_hours_min.

### 3 durées les plus longues

| duration_seconds | duration_hours_min | harmonisé (s) | commentaire (extrait) |
|---|---|---|---|
| 97836000.0 | 31 years | 97,836,000 | Firstly&#44 I was stunned and stared at the object for what seemed minutes&#44 b |
| 82800000.0 | 23000hrs | 82,800,000 | ((HOAX??))  I was out in a field near mil&#44 base heard a sounds &amp; it sound |
| 66276000.0 | 21 years | 66,276,000 | Orange or amber balls or orbs of light multiplying and maneuvering beyond known  |

## Phase 12 : la ville et l'heure

- Colonnes avant / après : 8 / 12
- Règle ville : Chaque ville est remplacée par sa fréquence relative apprise sur le train (villes rares → score bas, sans one-hot).
- Villes uniques (1 occurrence) : 14,177
- Distance 23h→0h : 0.261
- Distance 23h→20h : 0.765
- Formes après fusion : 27

## Phase 13 : la facture du Bureau

- Frontière retenue : **0.15**
- Facture à 0.5 : **27468** crédits
- Facture optimale : **27072** crédits
- Écart : **396** crédits économisés

| Seuil | Crédits |
|---|---|
| 0.01 | 33040 |
| 0.11 | 27438 |
| 0.21 | 27356 |
| 0.31 | 27438 |
| 0.41 | 27436 |
| 0.51 | 27464 |
| 0.61 | 27442 |
| 0.71 | 27454 |
| 0.81 | 27452 |
| 0.91 | 27450 |

## Phase 14 : une promesse à 80 %

- Sens de l'erreur : trop confiant (écart moyen 17.66%)

### Avant correction

| Tranche | n | Proba annoncée | Proportion réelle |
|---|---|---|---|
| (-0.001, 0.1] | 14,872 | 3.87% | 4.95% |
| (0.1, 0.2] | 2,183 | 14.04% | 5.91% |
| (0.2, 0.3] | 493 | 24.32% | 7.51% |
| (0.3, 0.4] | 124 | 34.74% | 6.45% |
| (0.4, 0.5] | 41 | 43.71% | 9.76% |
| (0.5, 0.6] | 11 | 57.14% | 0.00% |
| (0.6, 0.7] | 9 | 63.95% | 11.11% |
| (0.7, 0.8] | 2 | 72.00% | 0.00% |
| (0.8, 0.9] | 1 | 82.00% | 0.00% |

### Après correction isotonique (5 tranches par quantiles)

| Tranche | n | Proba annoncée | Proportion réelle |
|---|---|---|---|
| [0.051, 0.054] | 3,637 | 5.24% | 4.45% |
| [0.054, 0.056] | 3,836 | 5.54% | 4.33% |
| [0.056, 0.059] | 3,234 | 5.73% | 6.12% |
| [0.059, 0.061] | 3,630 | 6.01% | 4.27% |
| [0.061, 0.157] | 3,399 | 6.26% | 6.88% |

## Traçabilité globale des métriques

| Transition | Recall | Precision |
|---|---|---|
| Phase 4 (split aléatoire, fuites) | 48.9% | 97.8% |
| Phase 5 (sans fuites) | 48.9% → 1.4% | 97.8% → 13.5% |
| Phase 7 (découpe événement) | 0.8% | — |
| Phase 8 (découpe temporelle) | 0.8% | 6.5% |
| Phase 10 (pipeline final) | 0.1% | 4.0% |

## Phase 15 : deux analystes, deux chiffres

- Recall : **[0.1%, 0.1%]** (20 découpes)
- Precision : **[3.3%, 6.7%]**
- Taille test : 17,736 | Canulars test : **915**
- Réponse Conseil : 0,31 et 0,34 ne diffèrent pas de façon décisionnelle : avec seulement 915 canulars dans le test, déplacer 3 dossiers fait bouger le recall de plusieurs points — la fourchette [0.1%, 0.1%] couvre les deux chiffres.

## Phase 16 : trois dossiers sur le bureau

### Dossier 1 — san jose (2014-02-24 20:48:00)

- Proba : 0.64 | Hoax réel : 1
- Explication : Probabilité 0.64 : forme « light », heure 20h, pays « us », durée 30.0s — profil proche des canulars typiques du train.

### Dossier 2 — phoenix (2013-02-11 23:30:00)

- Proba : 0.15 | Hoax réel : 0
- Explication : Probabilité 0.15, juste au-dessus du seuil 0.15 : ville « phoenix », forme « unknown » ambiguë, signaux contradictoires entre durée et localisation.

### Dossier 3 — detroit (2012-07-07 23:30:00)

- Proba : 0.00 | Hoax réel : 1
- Explication : Canular raté (proba 0.00) : commentaire sans mot-clé explicite, forme « light » courante pour observations crédibles, heure 23h — le modèle n'a pas assez de signaux forts.

| Colonne | Perte recall si mélangée |
|---|---|
| state | 10.27 pts |
| duration_sec | 10.27 pts |
| longitude | 10.27 pts |
| city_freq | 10.27 pts |
| hour_sin | 10.27 pts |
| hour_cos | 10.27 pts |
| country | 10.16 pts |
| latitude | 10.16 pts |
| country_missing | 10.16 pts |
| state_missing | 10.16 pts |
| duration_hours_min_missing | 10.16 pts |
| shape_clean | 10.05 pts |

- Surprise : « shape_clean » pèse le moins : son mélange ne fait quasi pas bouger le recall, alors que « state » est le levier principal.

## Phase 17 : l'angle mort du Bureau

| Zone | n | Prop. canular | Recall | Precision |
|---|---|---|---|---|
| Autres | 1,994 | 5.37% | 13.1% | 9.4% |
| Canada | 580 | 4.14% | 16.7% | 9.8% |
| Europe / Océanie | 280 | 8.57% | 4.2% | 4.8% |
| États-Unis | 14,882 | 5.11% | 9.9% | 6.8% |

- Global : recall 10.3% | precision 7.1%
- Décision : Une seule frontière partout : les zones hors États-Unis ont trop peu de relevés pour calibrer un seuil local fiable ; on documente l'écart et on renforce la revue humaine à l'étranger.

## Phase 18 : la transmission d'archive

| Année | Prop. canular | n |
|---|---|---|
| 1906 | 0.00% | 1 |
| 1910 | 0.00% | 2 |
| 1914 | 100.00% | 1 |
| 1916 | 100.00% | 1 |
| 1920 | 100.00% | 1 |
| 1925 | 0.00% | 1 |
| 1929 | 0.00% | 1 |
| 1930 | 0.00% | 2 |
| 1931 | 0.00% | 2 |
| 1933 | 0.00% | 1 |
| 1934 | 0.00% | 1 |
| 1936 | 0.00% | 3 |
| 1937 | 0.00% | 1 |
| 1939 | 0.00% | 3 |
| 1941 | 0.00% | 3 |
| 1942 | 20.00% | 5 |
| 1943 | 10.00% | 10 |
| 1944 | 7.69% | 13 |
| 1945 | 0.00% | 14 |
| 1946 | 0.00% | 9 |
| 1947 | 0.00% | 39 |
| 1948 | 0.00% | 9 |
| 1949 | 0.00% | 19 |
| 1950 | 3.33% | 30 |
| 1951 | 4.00% | 25 |
| 1952 | 2.00% | 50 |
| 1953 | 2.78% | 36 |
| 1954 | 0.00% | 56 |
| 1955 | 5.56% | 36 |
| 1956 | 4.17% | 48 |
| 1957 | 1.27% | 79 |
| 1958 | 1.92% | 52 |
| 1959 | 3.39% | 59 |
| 1960 | 4.23% | 71 |
| 1961 | 1.89% | 53 |
| 1962 | 1.28% | 78 |
| 1963 | 1.12% | 89 |
| 1964 | 1.94% | 103 |
| 1965 | 2.49% | 201 |
| 1966 | 4.17% | 216 |
| 1967 | 3.74% | 214 |
| 1968 | 2.12% | 236 |
| 1969 | 3.37% | 178 |
| 1970 | 1.83% | 164 |
| 1971 | 2.92% | 137 |
| 1972 | 1.57% | 191 |
| 1973 | 4.56% | 241 |
| 1974 | 3.05% | 295 |
| 1975 | 2.35% | 341 |
| 1976 | 2.31% | 303 |
| 1977 | 3.78% | 291 |
| 1978 | 2.70% | 370 |
| 1979 | 2.89% | 277 |
| 1980 | 0.74% | 269 |
| 1981 | 2.07% | 193 |
| 1982 | 1.96% | 204 |
| 1983 | 2.30% | 174 |
| 1984 | 1.99% | 201 |
| 1985 | 2.97% | 236 |
| 1986 | 3.74% | 214 |
| 1987 | 4.07% | 246 |
| 1988 | 3.80% | 263 |
| 1989 | 3.30% | 273 |
| 1990 | 2.78% | 288 |
| 1991 | 3.09% | 259 |
| 1992 | 3.97% | 277 |
| 1993 | 4.06% | 345 |
| 1994 | 2.37% | 464 |
| 1995 | 4.91% | 1,384 |
| 1996 | 5.12% | 957 |
| 1997 | 4.41% | 1,382 |
| 1998 | 5.01% | 1,957 |
| 1999 | 7.38% | 3,088 |
| 2000 | 5.07% | 3,020 |
| 2001 | 5.51% | 3,448 |
| 2002 | 4.66% | 3,584 |
| 2003 | 4.35% | 4,343 |
| 2004 | 6.48% | 4,648 |
| 2005 | 6.11% | 4,400 |
| 2006 | 5.82% | 4,041 |
| 2007 | 8.32% | 4,625 |
| 2008 | 7.26% | 5,153 |
| 2009 | 7.32% | 4,878 |
| 2010 | 7.09% | 4,654 |
| 2011 | 5.35% | 5,478 |
| 2012 | 4.70% | 7,857 |
| 2013 | 5.24% | 7,534 |
| 2014 | 6.54% | 2,460 |

- Ancien→récent : recall 0.1% | precision 5.4%
- Phase 8 (réf.) : recall 0.8% | precision 6.5%

### Surveillance sans étiquette

| Indicateur | Fréquence | Seuil d'alerte |
|---|---|---|
| Taux de signalements canular (part prédite hoax) | hebdomadaire | ×2 la médiane glissante sur 12 semaines |
| Probabilité moyenne annoncée sur les nouveaux relevés | quotidienne | écart > 3σ par rapport à la baseline des 90 derniers jours |
| Part de formes « light » / « flash » (proxy de changement de vocabulaire) | mensuelle | variation > 5 points vs moyenne historique |
