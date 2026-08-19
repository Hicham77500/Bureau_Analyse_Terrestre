"""Types partagés, constantes et état du rapport."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class PhaseMetrics:
    recall: float | None = None
    precision: float | None = None


@dataclass
class Report:
    """Stocke les chiffres affichés et réutilisés dans RAPPORT.md."""

    phases: dict[str, dict[str, Any]] = field(default_factory=dict)

    def set(self, phase: int, data: dict[str, Any]) -> None:
        self.phases[f"phase{phase}"] = data

    def get(self, phase: int, default: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.phases.get(f"phase{phase}", default or {})


@dataclass
class FinalPipelineContext:
    pipe: Pipeline
    work: pd.DataFrame
    train_i: pd.DataFrame
    test_i: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    stats: dict[str, Any]
    cutoff: pd.Timestamp
    top_missing: list[str]
    feature_cols: list[str]
    metrics: PhaseMetrics
    y_proba: np.ndarray


report = Report()
