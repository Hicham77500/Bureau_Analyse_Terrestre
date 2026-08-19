"""Pipelines ML, découpes train/test et évaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bureau.config import COST_FN, COST_FP
from bureau.features import (
    add_missing_indicators,
    build_feature_frame,
    event_key,
    harmonize_duration,
    top_missing_columns,
)
from bureau.types import FinalPipelineContext, PhaseMetrics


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


def default_random_split(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X = df[feature_cols]
    y = df["hoax"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def print_metrics(label: str, metrics: PhaseMetrics) -> None:
    print(f"\n--- {label} ---")
    print(f"Recall (canulars attrapés / 100) : {metrics.recall * 100:.1f}")
    print(f"Precision (vrais canulars / 100 alertes) : {metrics.precision * 100:.1f}")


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
    print_metrics(label, metrics)
    return metrics


def split_by_event(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe train/test en gardant tous les témoins d'un événement du même côté."""
    out = df.copy()
    out["_event"] = event_key(out)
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


def temporal_split(
    df: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    ordered = df.sort_values("datetime")
    cutoff_idx = int(len(ordered) * (1 - test_fraction))
    cutoff = ordered.iloc[cutoff_idx]["datetime"]
    train = ordered.iloc[:cutoff_idx]
    test = ordered.iloc[cutoff_idx:]
    return train, test, cutoff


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
                            [],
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


def prepare_feature_matrices(
    work: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    """Prépare train/test avec indicateurs manquants et features encodées."""
    top_missing = top_missing_columns(work)
    train_i, test_i = add_missing_indicators(train, test, [c for c in top_missing if c in train.columns])
    X_train, stats = build_feature_frame(train_i, fit=True)
    X_test, _ = build_feature_frame(test_i, stats=stats, fit=False)
    for col in top_missing:
        if col in train_i.columns:
            miss = f"{col}_missing"
            X_train[miss] = train_i[miss].values
            X_test[miss] = test_i[miss].values
    return train_i, test_i, X_train, X_test, stats, top_missing


def train_evaluate_split(
    work: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> PhaseMetrics:
    """Entraîne le pipeline final sur train et évalue sur test."""
    train_i, test_i, X_train, X_test, _, _ = prepare_feature_matrices(work, train, test)
    pipe = fit_final_classifier(X_train, train_i["hoax"])
    y_pred = pipe.predict(X_test)
    return PhaseMetrics(
        recall=float(recall_score(test_i["hoax"], y_pred, zero_division=0)),
        precision=float(precision_score(test_i["hoax"], y_pred, zero_division=0)),
    )


def prepare_final_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.Timestamp, list[str]]:
    work = harmonize_duration(df)
    train, test, cutoff = temporal_split(work)
    train_i, test_i, X_train, X_test, stats, top_missing = prepare_feature_matrices(work, train, test)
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


def calibrate_classifier(ctx: FinalPipelineContext) -> np.ndarray:
    calibrated = CalibratedClassifierCV(ctx.pipe, method="isotonic", cv=3)
    calibrated.fit(ctx.X_train, ctx.train_i["hoax"])
    return calibrated.predict_proba(ctx.X_test)[:, 1]
