"""Génération template-driven de RAPPORT.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bureau.types import PhaseMetrics, report


def _m(data: dict[str, Any], key: str = "metrics") -> PhaseMetrics:
    return data.get(key, PhaseMetrics())


def _pct(v: float | None) -> str:
    return "?" if v is None else f"{v * 100:.1f}"


def _tbl(headers: list[str], rows: list[list[Any]]) -> list[str]:
    sep = "|" + "|".join("---" for _ in headers) + "|"
    out = ["| " + " | ".join(headers) + " |", sep]
    out.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return out


def _sec(title: str, body: list[str]) -> list[str]:
    return [f"## {title}", ""] + body + [""]


def _cal_rows(rows: list[dict[str, Any]]) -> list[list[Any]]:
    return [[r["tranche"], f"{r['n']:,}", f"{r['proba_moyenne']:.2%}", f"{r['proportion_reelle']:.2%}"] for r in rows]


def _build_sections() -> list[list[str]]:
    g = report.get
    p1, p2, p3, p4 = g(1), g(2), g(3), g(4)
    p5, p6, p7, p8 = g(5), g(6), g(7), g(8)
    p9, p10, p11, p12 = g(9), g(10), g(11), g(12)
    p13, p14, p15 = g(13), g(14), g(15)
    p16, p17, p18 = g(16), g(17), g(18)
    p4m, p5b, p5a = _m(p4), _m(p5, "before"), _m(p5, "after")
    p7b, p7a, p8m, p10m = _m(p7, "before"), _m(p7, "after"), _m(p8), _m(p10)

    return [
        _sec("Phase 1 : ouvrir la caisse", [
            f"- Lignes totales : **{p1.get('total_lines', '?'):,}**",
            f"- Lignes chargées : **{p1.get('loaded', '?'):,}**",
            f"- Lignes mises de côté : **{p1.get('set_aside', '?'):,}**",
            f"- Problème : {p1.get('reason', '')}",
            f"- Exemple : `{p1.get('example', '')}`",
        ]),
        _sec("Phase 2 : rien n'est du bon type", _tbl(
            ["Colonne", "Échecs", "Origine", "Exemples"],
            [[n, f"{i['count']:,}", p2.get("origins", {}).get(n, "?"),
              ", ".join(repr(e) for e in i["examples"][:2]) if i["examples"] else "—"]
             for n, i in p2.get("anomalies", {}).items()],
        )),
        _sec("Phase 3 : le Conseil veut trier les canulars", [
            f"- Règle : {p3.get('rule', '')}",
            f"- Canulars : **{p3.get('count', '?'):,}** ({p3.get('proportion', 0):.2%})",
            f"- Limite : {p3.get('limitation', '')}",
        ]),
        _sec("Phase 4 : le premier verdict", [
            f"- Recall : **{_pct(p4m.recall)}** %",
            f"- Precision : **{_pct(p4m.precision)}** %",
            f"- {p4.get('note', 'Métriques sur données de test jamais vues à l entraînement.')}",
        ]),
        _sec("Phase 5 : le Conseil ne vous croit pas", _tbl(
            ["Colonne", "Auteur", "Quand", "Sait si canular", "Retirer"],
            [[r["colonne"], r["auteur"], r["quand"], r["connaît_canular"], r["retirer"]] for r in p5.get("table", [])],
        ) + ["", f"- **Traceabilité Phase 4 → 5** : recall {_pct(p5b.recall)}% → {_pct(p5a.recall)}% | "
             f"precision {_pct(p5b.precision)}% → {_pct(p5a.precision)}%",
             f"- Explication : {p5.get('explanation', '')}"]),
        _sec("Phase 6 : le modèle le plus bête du Bureau", [
            f"- Accuracy stagiaire : {p6.get('baseline_accuracy', 0) * 100:.1f}%",
            f"- Recall stagiaire : {_pct(p6.get('baseline_recall'))}%",
            f"- Recall modèle : {_pct(p6.get('model_recall'))}%",
            f"- Métrique retenue : **{p6.get('metric', 'recall')}**", "", "### Justification de la métrique", "",
        ] + [f"- {ln.strip()}" for ln in p6.get("metric_defense", "").split("\n") if ln.strip()]),
        _sec("Phase 7 : plusieurs témoins, un seul événement", [
            f"- Clé d'événement : `{p7.get('event_key', 'datetime|city|shape|lat|lon')}`",
            f"- Événements >1 témoin : **{p7.get('multi_events', '?'):,}**",
            f"- Max témoins : **{p7.get('max_witnesses', '?')}**",
            f"- Lignes mélangées avant correction : **{p7.get('rows_mixed', '?'):,}**",
            f"- Doublons exacts : **{p7.get('exact_duplicates', '?'):,}**",
            f"- **Traceabilité Phase 5 → 7** : recall {_pct(p7b.recall)}% → {_pct(p7a.recall)}% (découpe par événement)",
            "", "### Exemple d'événement multi-témoins", "", f"Clé : `{p7.get('example_event_key', '?')}`", "",
        ] + _tbl(["datetime", "city", "shape", "lat", "lon", "commentaire (extrait)"], [
            [w.get("datetime", "?"), w.get("city", "?"), w.get("shape", "?"), w.get("latitude", "?"),
             w.get("longitude", "?"), str(w.get("comments", ""))[:60].replace("|", "/")]
            for w in p7.get("example_witnesses", [])[:5]
        ])),
        _sec("Phase 8 : l'ordre des choses", [
            f"- Coupure : {p8.get('cutoff', '?')}",
            f"- Train / test : {p8.get('train_count', '?'):,} / {p8.get('test_count', '?'):,}",
            f"- Canulars train / test : {p8.get('hoax_train', 0):.2%} / {p8.get('hoax_test', 0):.2%}",
            f"- Recall : {_pct(p8m.recall)}% | Precision : {_pct(p8m.precision)}%",
            f"- Date utilisée : {p8.get('date_choice', '')}",
            f"- Écart de proportions : {p8.get('hoax_narrative', '')}",
        ]),
        _sec("Phase 9 : les cases vides", [
            f"- Relevés sans pays (`country` vide) : **{p9.get('country_missing', '?'):,}**", "",
        ] + _tbl(["Colonne", "Prop. canular si manquant", "Prop. canular si présent"], [
            [r["colonne"], f"{r['prop_canular_si_manquant']:.2%}", f"{r['prop_canular_si_present']:.2%}"]
            for r in p9.get("proportions", [])
        ]) + [f"Traitement : {p9.get('treatment', '')}"]),
        _sec("Phase 10 : la chaîne de traitement du Bureau", [
            f"- Train / test : {p10.get('train_count', '?'):,} / {p10.get('test_count', '?'):,}",
            f"- Canulars train / test : {p10.get('hoax_train', 0):.2%} / {p10.get('hoax_test', 0):.2%}",
            f"- Recall : {_pct(p10m.recall)}% | Precision : {_pct(p10m.precision)}%",
            f"- **Traceabilité Phase 8 → 10** : recall {p10.get('phase8_recall', 0) * 100:.1f}% → "
            f"{_pct(p10m.recall)}% (pipeline complet + imputation + encodages)",
            f"- Prédiction relevé inventé : {p10.get('demo_prediction', '?')}",
        ]),
        _sec("Phase 11 : combien de temps ça a duré", [
            f"- Inutilisables : {p11.get('unusable', '?'):,}",
            f"- Contradictions : {p11.get('contradictory', '?'):,}",
            f"- Médiane (s) : {p11.get('median', 0):,.0f}",
            f"- > 1 jour : {p11.get('over_day', '?'):,}",
            f"- Décision : {p11.get('decision', '')}", "", "### 3 durées les plus longues", "",
        ] + _tbl(["duration_seconds", "duration_hours_min", "harmonisé (s)", "commentaire (extrait)"], [
            [r.get("duration_seconds", "?"), r.get("duration_hours_min", "?"),
             f"{r.get('duration_sec', 0):,.0f}", str(r.get("comments", ""))[:80].replace("|", "/")]
            for r in p11.get("longest", [])
        ])),
        _sec("Phase 12 : la ville et l'heure", [
            f"- Colonnes avant / après : {p12.get('cols_before', '?')} / {p12.get('cols_after', '?')}",
            f"- Règle ville : {p12.get('city_rule', '')}",
            f"- Villes uniques (1 occurrence) : {p12.get('cities_once', '?'):,}",
            f"- Distance 23h→0h : {p12.get('dist_23_0', 0):.3f}",
            f"- Distance 23h→20h : {p12.get('dist_23_20', 0):.3f}",
            f"- Formes après fusion : {p12.get('shape_count', '?')}",
        ]),
        _sec("Phase 13 : la facture du Bureau", [
            f"- Frontière retenue : **{p13.get('threshold', 0):.2f}**",
            f"- Facture à 0.5 : **{p13.get('cost_default', '?')}** crédits",
            f"- Facture optimale : **{p13.get('cost_optimal', '?')}** crédits",
            f"- Écart : **{p13.get('savings', '?')}** crédits économisés", "",
        ] + _tbl(["Seuil", "Crédits"], [[f"{r['seuil']:.2f}", r["credits"]] for r in p13.get("cost_curve", [])[::10]])),
        _sec("Phase 14 : une promesse à 80 %", [
            f"- Sens de l'erreur : {p14.get('direction', '?')} (écart moyen {p14.get('avg_gap', 0):.2%})", "",
            "### Avant correction", "",
        ] + _tbl(["Tranche", "n", "Proba annoncée", "Proportion réelle"], _cal_rows(p14.get("before", []))) + [
            "", "### Après correction isotonique (5 tranches par quantiles)", "",
        ] + _tbl(["Tranche", "n", "Proba annoncée", "Proportion réelle"], _cal_rows(p14.get("after", [])))),
        _sec("Traçabilité globale des métriques", _tbl(["Transition", "Recall", "Precision"], [
            ["Phase 4 (split aléatoire, fuites)", f"{_pct(p4m.recall)}%", f"{_pct(p4m.precision)}%"],
            ["Phase 5 (sans fuites)", f"{_pct(p5b.recall)}% → {_pct(p5a.recall)}%",
             f"{_pct(p5b.precision)}% → {_pct(p5a.precision)}%"],
            ["Phase 7 (découpe événement)", f"{_pct(p7a.recall)}%", "—"],
            ["Phase 8 (découpe temporelle)", f"{_pct(p8m.recall)}%", f"{_pct(p8m.precision)}%"],
            ["Phase 10 (pipeline final)", f"{_pct(p10m.recall)}%", f"{_pct(p10m.precision)}%"],
        ])),
        _sec("Phase 15 : deux analystes, deux chiffres", [
            f"- Recall : **[{p15.get('recall_interval', (0, 0))[0] * 100:.1f}%, "
            f"{p15.get('recall_interval', (0, 0))[1] * 100:.1f}%]** ({p15.get('n_splits', '?')} découpes)",
            f"- Precision : **[{p15.get('precision_interval', (0, 0))[0] * 100:.1f}%, "
            f"{p15.get('precision_interval', (0, 0))[1] * 100:.1f}%]**",
            f"- Taille test : {p15.get('test_size', '?'):,} | Canulars test : **{p15.get('n_hoax_test', '?')}**",
            f"- Réponse Conseil : {p15.get('council_answer', '')}",
        ]),
        _sec("Phase 16 : trois dossiers sur le bureau", sum([
            [f"### Dossier {i} — {d.get('city', '?')} ({d.get('datetime', '?')})", "",
             f"- Proba : {d.get('proba', 0):.2f} | Hoax réel : {d.get('hoax', '?')}",
             f"- Explication : {d.get('explanation', '')}", ""]
            for i, d in enumerate(p16.get("dossiers", []), 1)
        ], _tbl(["Colonne", "Perte recall si mélangée"],
                [[r["colonne"], f"{r['perte_recall'] * 100:.2f} pts"] for r in p16.get("ranking", [])])
          + [f"- Surprise : {p16.get('surprise', '')}"])),
        _sec("Phase 17 : l'angle mort du Bureau", _tbl(
            ["Zone", "n", "Prop. canular", "Recall", "Precision"],
            [[r["zone"], f"{r['n']:,}", f"{r['prop_canular']:.2%}",
              f"{r['recall'] * 100:.1f}%", f"{r['precision'] * 100:.1f}%"] for r in p17.get("zones", [])],
        ) + ["", f"- Global : recall {_pct(p17.get('global_recall'))}% | "
             f"precision {_pct(p17.get('global_precision'))}%",
             f"- Décision : {p17.get('decision', '')}"]),
        _sec("Phase 18 : la transmission d'archive", _tbl(
            ["Année", "Prop. canular", "n"],
            [[int(r["annee"]), f"{r['prop_canular']:.2%}", f"{int(r['n']):,}"] for r in p18.get("yearly", [])],
        ) + ["", f"- Ancien→récent : recall {_pct(_m(p18, 'old_to_new').recall)}% | "
             f"precision {_pct(_m(p18, 'old_to_new').precision)}%",
             f"- Phase 8 (réf.) : recall {_pct(_m(p18, 'phase8_metrics').recall)}% | "
             f"precision {_pct(_m(p18, 'phase8_metrics').precision)}%",
             "", "### Surveillance sans étiquette", ""] + _tbl(
            ["Indicateur", "Fréquence", "Seuil d'alerte"],
            [[i["indicateur"], i["frequence"], i["seuil_alerte"]] for i in p18.get("monitoring", [])],
        )),
    ]


def write_rapport(path: Path | str = "RAPPORT.md") -> None:
    """Met à jour RAPPORT.md avec les chiffres calculés."""
    lines = [
        "# Rapport — Bureau d'Analyse Terrestre", "",
        "**Auteur :** Hicham Guendouz", "", "---", "",
    ]
    for section in _build_sections():
        lines.extend(section)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
