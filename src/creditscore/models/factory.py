"""Estimator construction.

Three model families, one interface. Feature scaling is attached only where it
is needed (logistic regression), inside a :class:`~sklearn.pipeline.Pipeline`,
so the scaler travels with the model and can never be forgotten at serving
time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from creditscore.config import AppConfig, EstimatorConfig
from creditscore.fairness.mitigation import ProxyNeutralizer

ModelKind = str

MODEL_KINDS: tuple[ModelKind, ...] = ("logistic_regression", "random_forest", "xgboost")

DISPLAY_NAMES: dict[ModelKind, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


@dataclass(frozen=True, slots=True)
class EstimatorSpec:
    """A constructed estimator and the grid to search over it."""

    kind: ModelKind
    estimator: BaseEstimator
    grid: dict[str, list[Any]]
    supports_sample_weight: bool
    is_tree_ensemble: bool


def estimator_config(cfg: AppConfig, kind: ModelKind) -> EstimatorConfig:
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}")
    return getattr(cfg.models, kind)  # type: ignore[no-any-return]


def scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """XGBoost's imbalance correction: negatives per positive."""
    arr = np.asarray(pd.Series(y).to_numpy()).astype(int)
    positives = int(arr.sum())
    negatives = int(arr.size - positives)
    return float(negatives / positives) if positives else 1.0


def build(
    kind: ModelKind,
    cfg: AppConfig,
    *,
    y_train: pd.Series | np.ndarray | None = None,
    early_stopping: bool = False,
    suppress_features: Sequence[str] = (),
) -> EstimatorSpec:
    """Build an unfitted estimator and its hyperparameter grid.

    ``suppress_features`` names proxy variables to neutralise. The neutraliser
    is placed *inside* the pipeline so it travels with the artefact and applies
    identically at serving time, with no protected attribute needed at
    inference.
    """
    ecfg = estimator_config(cfg, kind)
    seed = cfg.project.random_state
    needs_pipeline = ecfg.scale_features or bool(suppress_features)
    prefix = "model__" if needs_pipeline else ""
    grid = {f"{prefix}{key}": list(values) for key, values in ecfg.grid.items()}

    estimator: BaseEstimator
    if kind == "logistic_regression":
        estimator = LogisticRegression(random_state=seed)
    elif kind == "random_forest":
        estimator = RandomForestClassifier(random_state=seed, n_jobs=-1)
    else:
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="auc",
            objective="binary:logistic",
            scale_pos_weight=scale_pos_weight(y_train) if y_train is not None else 1.0,
            early_stopping_rounds=(cfg.models.early_stopping.rounds if early_stopping else None),
        )

    if needs_pipeline:
        steps: list[tuple[str, BaseEstimator]] = []
        if suppress_features:
            steps.append(("proxy_neutraliser", ProxyNeutralizer(suppress_features)))
        if ecfg.scale_features:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        estimator = Pipeline(steps)

    return EstimatorSpec(
        kind=kind,
        estimator=estimator,
        grid=grid,
        supports_sample_weight=True,
        is_tree_ensemble=kind in {"random_forest", "xgboost"},
    )


def fit_with_weights(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: np.ndarray | None,
    *,
    watch: tuple[pd.DataFrame, pd.Series] | None = None,
) -> BaseEstimator:
    """Fit, routing ``sample_weight`` and any early-stopping watch set correctly.

    ``watch`` is only meaningful for the boosted model; the other families
    ignore it.
    """
    kwargs: dict[str, Any] = {}
    prefix = "model__" if isinstance(estimator, Pipeline) else ""
    if sample_weight is not None:
        kwargs[f"{prefix}sample_weight"] = sample_weight
    if watch is not None and _accepts_eval_set(estimator):
        kwargs[f"{prefix}eval_set"] = [(watch[0], watch[1])]
        kwargs[f"{prefix}verbose"] = False
    estimator.fit(X, y, **kwargs)
    return estimator


def _accepts_eval_set(estimator: BaseEstimator) -> bool:
    target = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    return hasattr(target, "get_booster")


def inner_estimator(estimator: BaseEstimator) -> BaseEstimator:
    """Unwrap a Pipeline to the estimator SHAP should be pointed at."""
    return estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
