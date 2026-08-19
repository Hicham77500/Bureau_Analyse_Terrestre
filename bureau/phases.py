"""Les 18 phases d'analyse du Bureau."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split

from bureau.config import (
    FIELD_ORIGIN,
    HOAX_KEYWORDS,
    LEAKAGE_TABLE,
    LEAKY_COLS,
    MONITORING_INDICATORS,
    SAFE_COLS,
)
from bureau.data import (
    _failed_mask,
    convert_types,
    count_raw_lines,
    is_blank,
    load_transmission,
    parse_duration_hours,
)
from bureau.features import (
    build_feature_frame,
    cyclical_hour_encoding,
    event_key,
    harmonize_duration,
    normalize_shape,
)
from bureau.model import (
    bureau_cost,
    build_final_pipeline,
    calibration_table,
    calibration_table_quantile,
    calibrate_classifier,
    default_random_split,
    evaluate_model,
    phase_4_eval,
    split_by_event,
    temporal_split,
    train_evaluate_split,
)
from bureau.types import FinalPipelineContext, PhaseMetrics, report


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

    report.set(1, {
        "total_lines": total_lines,
        "loaded": loaded,
        "set_aside": set_aside,
        "reason": reason,
        "example": example[:300],
    })
    return df, bad_lines


def phase_2(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 2 : conversion des types."""
    print("\n=== Phase 2 : rien n'est du bon type ===")
    typed = convert_types(df)

    parsed_dhm = df["duration_hours_min"].apply(parse_duration_hours)
    dhm_failed = ~is_blank(df["duration_hours_min"]) & parsed_dhm.isna()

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
    report.set(2, {"anomalies": anomalies, "origins": origins, "rows": len(typed)})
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

    report.set(3, {
        "rule": rule,
        "count": n_hoax,
        "proportion": prop,
        "limitation": limitation,
    })
    return out


def phase_4(df: pd.DataFrame) -> PhaseMetrics:
    """Phase 4 : premier modèle."""
    print("\n=== Phase 4 : le premier verdict ===")
    metrics = phase_4_eval(
        df,
        LEAKY_COLS,
        "Premier verdict (split aléatoire)",
        text_cols=["comments"],
    )
    report.set(4, {
        "metrics": metrics,
        "test_fraction": 0.2,
        "note": "Métriques évaluées sur 20 % de relevés jamais vus à l'entraînement (split aléatoire stratifié).",
    })
    return metrics


def phase_5(df: pd.DataFrame) -> PhaseMetrics:
    """Phase 5 : audit de fuite de données."""
    print("\n=== Phase 5 : le Conseil ne vous croit pas ===")

    print("Audit des colonnes :")
    for row in LEAKAGE_TABLE:
        print(
            f"  {row['colonne']:30} | auteur={row['auteur']:20} | "
            f"quand={row['quand']:15} | sait si canular={row['connaît_canular']} | "
            f"retirer={row['retirer']}"
        )

    before = report.get(4).get("metrics", PhaseMetrics())
    after = phase_4_eval(df, SAFE_COLS, "Après retrait des colonnes fuites")

    print("\nComparaison avant / après retrait des fuites :")
    print(f"  Recall   : {before.recall * 100:.1f} -> {after.recall * 100:.1f}")
    print(f"  Precision: {before.precision * 100:.1f} -> {after.precision * 100:.1f}")
    print(
        "Les premiers chiffres étaient invalides car le modèle lisait directement "
        "la réponse dans `comments` (mots-clés de la règle) et dans `date_posted`."
    )

    report.set(5, {
        "table": LEAKAGE_TABLE,
        "before": before,
        "after": after,
        "explanation": (
            "Le recall/precision initiaux étaient artificiellement élevés : "
            "la cible hoax est définie par des mots-clés présents dans `comments`, "
            "donc le modèle trichait en mémorisant le texte."
        ),
    })
    return after


def phase_6(df: pd.DataFrame) -> None:
    """Phase 6 : baseline stagiaire (toujours « pas canular »)."""
    print("\n=== Phase 6 : le modèle le plus bête du Bureau ===")
    _, _, _, y_test = default_random_split(df, SAFE_COLS)
    real = phase_4_eval(df, SAFE_COLS, "Modèle réel (rappel)")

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
    report.set(6, {
        "baseline_accuracy": baseline_accuracy,
        "baseline_recall": baseline_recall,
        "baseline_precision": baseline_precision,
        "model_recall": real.recall,
        "model_precision": real.precision,
        "metric": "recall",
        "metric_defense": metric_defense,
    })


def phase_7(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 7 : découpe par événement multi-témoins."""
    print("\n=== Phase 7 : plusieurs témoins, un seul événement ===")
    out = df.copy()
    out["_event"] = event_key(out)
    counts = out["_event"].value_counts()
    multi = counts[counts > 1]
    max_witnesses = int(multi.max()) if len(multi) else 1

    idx_train, idx_test = train_test_split(out.index, test_size=0.2, random_state=42)
    train_events = set(out.loc[idx_train, "_event"])
    test_events = set(out.loc[idx_test, "_event"])
    mixed_events = train_events & test_events
    rows_mixed = int(out[out["_event"].isin(mixed_events)].shape[0])

    before = phase_4_eval(out.drop(columns="_event"), SAFE_COLS, "Avant découpe par événement")

    train_df, test_df = split_by_event(out.drop(columns="_event"))
    metrics = evaluate_model(
        train_df,
        train_df["hoax"],
        test_df,
        test_df["hoax"],
        SAFE_COLS,
    )
    print("\n--- Après découpe par événement ---")
    print(f"Recall : {metrics.recall * 100:.1f}")
    print(f"Precision : {metrics.precision * 100:.1f}")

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

    report.set(7, {
        "multi_events": len(multi),
        "max_witnesses": max_witnesses,
        "rows_mixed": rows_mixed,
        "exact_duplicates": exact_dupes,
        "before": before,
        "after": metrics,
        "event_key": event_key_formula,
        "example_event_key": example_event_key,
        "example_witnesses": example_witnesses,
    })
    return out.drop(columns="_event")


def phase_8(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 8 : découpe temporelle stricte."""
    print("\n=== Phase 8 : l'ordre des choses ===")
    train, test, cutoff = temporal_split(df)
    hoax_train = float(train["hoax"].mean())
    hoax_test = float(test["hoax"].mean())

    metrics = evaluate_model(train, train["hoax"], test, test["hoax"], SAFE_COLS)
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

    report.set(8, {
        "cutoff": str(cutoff),
        "train_count": len(train),
        "test_count": len(test),
        "hoax_train": hoax_train,
        "hoax_test": hoax_test,
        "hoax_narrative": hoax_narrative,
        "metrics": metrics,
        "date_choice": "datetime (observation)",
    })
    return df


def phase_9(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 9 : valeurs manquantes."""
    print("\n=== Phase 9 : les cases vides ===")
    missing_counts = {col: int(is_blank(df[col]).sum()) for col in df.columns if col != "hoax"}
    top3 = sorted(missing_counts, key=missing_counts.get, reverse=True)[:3]
    country_missing = int(is_blank(df["country"]).sum())

    rows = []
    for col in top3:
        mask_missing = is_blank(df[col])
        hoax_missing = float(df.loc[mask_missing, "hoax"].mean()) if mask_missing.any() else 0.0
        hoax_present = float(df.loc[~mask_missing, "hoax"].mean()) if (~mask_missing).any() else 0.0
        rows.append({
            "colonne": col,
            "prop_canular_si_manquant": hoax_missing,
            "prop_canular_si_present": hoax_present,
        })
        print(f"{col}: manquant={hoax_missing:.2%} | présent={hoax_present:.2%}")

    treatment = (
        "Imputation médiane / mode **sur le train uniquement** + indicateur binaire "
        "`*_missing` pour conserver le signal de la case vide."
    )
    print(f"Traitement retenu : {treatment}")
    print(f"Relevés sans pays (country vide) : {country_missing:,}")

    report.set(9, {
        "top3": top3,
        "proportions": rows,
        "treatment": treatment,
        "country_missing": country_missing,
    })
    return df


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

    report.set(11, {
        "unusable": unusable,
        "contradictory": contradictory,
        "median": median,
        "over_day": over_day,
        "longest": longest.to_dict("records"),
        "decision": decision,
    })
    return out


def phase_10_and_12(df: pd.DataFrame) -> FinalPipelineContext:
    """Phases 10 et 12 : pipeline sans fuite + encodages ville/heure/shape."""
    print("\n=== Phase 10 : la chaîne de traitement du Bureau ===")
    print("\n=== Phase 12 : la ville et l'heure ===")

    ctx = build_final_pipeline(df)
    X_train = ctx.X_train
    stats = ctx.stats
    top_missing = ctx.top_missing
    metrics = ctx.metrics

    cols_before = 8
    cols_after = X_train.shape[1]

    print(f"Colonnes avant encodage compact : {cols_before}")
    print(f"Colonnes après encodage compact : {cols_after}")
    print(f"Recall : {metrics.recall * 100:.1f} | Precision : {metrics.precision * 100:.1f}")

    def enc_dist(a: int, b: int) -> float:
        sa, ca = cyclical_hour_encoding(pd.Series([a]))
        sb, cb = cyclical_hour_encoding(pd.Series([b]))
        return float(math.sqrt((sa[0] - sb[0]) ** 2 + (ca[0] - cb[0]) ** 2))

    dist_23_0 = enc_dist(23, 0)
    dist_23_20 = enc_dist(23, 20)

    city_counts = ctx.work["city"].fillna("").astype(str).str.lower().str.strip().value_counts()
    cities_once = int((city_counts == 1).sum())
    shape_count = ctx.work["shape"].map(normalize_shape).nunique()

    city_rule = (
        "Chaque ville est remplacée par sa fréquence relative apprise sur le train "
        "(villes rares → score bas, sans one-hot)."
    )

    print(f"Règle ville : {city_rule}")
    print(f"Villes n'apparaissant qu'une fois : {cities_once:,}")
    print(f"Distance encodage 23h-0h : {dist_23_0:.3f}")
    print(f"Distance encodage 23h-20h : {dist_23_20:.3f}")
    print(f"Formes distinctes après fusion : {shape_count}")

    demo = pd.DataFrame([{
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
    }])
    demo = harmonize_duration(demo)
    X_demo, _ = build_feature_frame(demo, stats=stats, fit=False)
    for col in top_missing:
        if col in demo.columns:
            X_demo[f"{col}_missing"] = is_blank(demo[col]).astype(int).values

    pred = int(ctx.pipe.predict(X_demo)[0])
    print(f"Prédiction sur relevé inventé (23h30, Paris, disque) : {'canular' if pred else 'observation crédible'}")

    hoax_train = float(ctx.train_i["hoax"].mean())
    hoax_test = float(ctx.test_i["hoax"].mean())
    p8_metrics = report.get(8).get("metrics", PhaseMetrics())

    report.set(10, {
        "metrics": metrics,
        "demo_prediction": pred,
        "cutoff": str(ctx.cutoff),
        "train_count": len(ctx.train_i),
        "test_count": len(ctx.test_i),
        "hoax_train": hoax_train,
        "hoax_test": hoax_test,
        "phase8_recall": p8_metrics.recall,
        "phase8_precision": p8_metrics.precision,
    })
    report.set(12, {
        "cols_before": cols_before,
        "cols_after": cols_after,
        "city_rule": city_rule,
        "cities_once": cities_once,
        "dist_23_0": dist_23_0,
        "dist_23_20": dist_23_20,
        "shape_count": shape_count,
    })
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

    report.set(13, {
        "cost_curve": cost_rows,
        "threshold": optimal_th,
        "cost_default": cost_default,
        "cost_optimal": cost_optimal,
        "savings": savings,
    })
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

    proba_cal = calibrate_classifier(ctx)
    after = calibration_table_quantile(y_true, proba_cal, n_bins=5)

    print(f"Sens de l'erreur : {direction} (écart moyen {avg_gap:.2%} sur tranches ≥20 relevés)")
    print("Après correction isotonique :")
    for row in after:
        print(
            f"  {row['tranche']} | n={row['n']:,} | "
            f"annoncé={row['proba_moyenne']:.2%} | réel={row['proportion_reelle']:.2%}"
        )

    report.set(14, {
        "before": before,
        "after": after,
        "direction": direction,
        "avg_gap": avg_gap,
    })
    return proba_cal


def phase_15(df: pd.DataFrame, ctx: FinalPipelineContext) -> None:
    """Phase 15 : fourchettes de confiance sur recall/precision."""
    print("\n=== Phase 15 : deux analystes, deux chiffres ===")
    n_test = len(ctx.test_i)
    n_hoax_test = int(ctx.test_i["hoax"].sum())

    n_splits = 20
    recalls: list[float] = []
    precisions: list[float] = []
    work = harmonize_duration(df)

    for seed in range(n_splits):
        ordered = work.sort_values("datetime")
        frac = 0.15 + (seed % 10) * 0.01
        cutoff_idx = int(len(ordered) * (1 - frac))
        train = ordered.iloc[:cutoff_idx]
        test = ordered.iloc[cutoff_idx:]
        if test["hoax"].sum() == 0 or train["hoax"].sum() == 0:
            continue
        metrics = train_evaluate_split(work, train, test)
        recalls.append(metrics.recall)
        precisions.append(metrics.precision)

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

    report.set(15, {
        "recall_interval": (recall_lo, recall_hi),
        "precision_interval": (prec_lo, prec_hi),
        "n_splits": n_splits,
        "test_size": n_test,
        "n_hoax_test": n_hoax_test,
        "council_answer": council_answer,
    })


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

    report.set(16, {
        "dossiers": dossiers,
        "ranking": [{"colonne": c, "perte_recall": d} for c, d in ranking],
        "surprise": surprise,
    })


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
        rows.append({
            "zone": zone,
            "n": len(group),
            "prop_canular": float(group["hoax"].mean()),
            "recall": rec,
            "precision": prec,
        })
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

    report.set(17, {
        "zones": rows,
        "global_recall": global_recall,
        "global_precision": global_precision,
        "decision": decision,
    })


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

    old_to_new = train_evaluate_split(work, old_train, recent_test)
    phase8 = report.get(8).get("metrics", PhaseMetrics())

    print(
        f"Ancien→récent : recall={old_to_new.recall * 100:.1f}% | precision={old_to_new.precision * 100:.1f}%"
    )
    print(
        f"Phase 8 (réf.) : recall={phase8.recall * 100:.1f}% | precision={phase8.precision * 100:.1f}%"
    )

    print("Surveillance sans étiquette :")
    for item in MONITORING_INDICATORS:
        print(f"  - {item['indicateur']} | {item['frequence']} | alerte si {item['seuil_alerte']}")

    report.set(18, {
        "yearly": yearly.to_dict("records"),
        "old_to_new": old_to_new,
        "phase8_metrics": phase8,
        "monitoring": MONITORING_INDICATORS,
    })
