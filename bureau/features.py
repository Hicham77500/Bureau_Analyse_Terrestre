"""Ingénierie des features : durée, forme, ville, heure."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bureau.config import SHAPE_ALIASES
from bureau.data import is_blank, parse_duration_hours


def event_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["datetime"].astype(str)
        + "|"
        + df["city"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["shape"].fillna("").astype(str).str.lower().str.strip()
        + "|"
        + df["latitude"].round(4).astype(str)
        + "|"
        + df["longitude"].round(4).astype(str)
    )


def harmonize_duration(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sec = pd.to_numeric(out["duration_seconds"], errors="coerce")
    parsed = out["duration_hours_min"].apply(parse_duration_hours)
    out["duration_sec"] = sec
    out.loc[out["duration_sec"].isna(), "duration_sec"] = parsed

    both = sec.notna() & parsed.notna()
    rel_diff = (sec[both] - parsed[both]).abs() / parsed[both].clip(lower=1)
    out.loc[both & (rel_diff > 0.5), "duration_sec"] = sec[both & (rel_diff > 0.5)]

    return out


def normalize_shape(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    key = str(value).strip().lower()
    return SHAPE_ALIASES.get(key, key if key else "unknown")


def cyclical_hour_encoding(hours: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * hours / 24
    return np.sin(angle), np.cos(angle)


def city_frequency_encoding(cities: pd.Series, vocab: dict[str, float]) -> pd.Series:
    cleaned = cities.fillna("").astype(str).str.lower().str.strip()
    return cleaned.map(vocab).fillna(0.0)


def build_feature_frame(
    df: pd.DataFrame,
    stats: dict[str, Any] | None = None,
    *,
    fit: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if stats is None:
        stats = {}

    out = df.copy()
    out["shape_clean"] = out["shape"].map(normalize_shape)
    out["hour"] = out["datetime"].dt.hour
    out["city_clean"] = out["city"].fillna("").astype(str).str.lower().str.strip()

    if fit:
        city_freq = out["city_clean"].value_counts(normalize=True).to_dict()
        stats["city_freq"] = city_freq
    city_freq = stats["city_freq"]
    out["city_freq"] = city_frequency_encoding(out["city_clean"], city_freq)

    sin_h, cos_h = cyclical_hour_encoding(out["hour"].fillna(0))
    out["hour_sin"] = sin_h
    out["hour_cos"] = cos_h

    feature_cols = [
        "state",
        "country",
        "shape_clean",
        "duration_sec",
        "latitude",
        "longitude",
        "city_freq",
        "hour_sin",
        "hour_cos",
    ]
    return out[feature_cols], stats


def add_missing_indicators(
    train: pd.DataFrame, test: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train.copy()
    te = test.copy()
    for col in cols:
        tr[f"{col}_missing"] = is_blank(tr[col]).astype(int)
        te[f"{col}_missing"] = is_blank(te[col]).astype(int)
    return tr, te


def top_missing_columns(work: pd.DataFrame, n: int = 3) -> list[str]:
    missing_counts = {
        col: int(is_blank(work[col]).sum()) for col in work.columns if col != "hoax"
    }
    return sorted(missing_counts, key=missing_counts.get, reverse=True)[:n]
