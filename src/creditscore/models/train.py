"""Model selection, fitting and probability calibration.

Protocol, in order:

1. **Search** the hyperparameter grid by fitting on the (SMOTE-resampled)
   training fold and scoring on the untouched validation fold. Selection uses
   AUC-ROC, which is rank based and therefore unaffected by the calibration
   applied in step 3.
2. **Refit** the winning configuration on the resampled training fold.
3. **Calibrate** on the *original, un-resampled* validation fold. Resampling
   inflates the minority class by design, so probabilities coming straight out
   of a SMOTE-trained model are badly biased upward and are unusable for the
   scorecard; isotonic regression on real class proportions repairs that.
4. **Report** every published number on the held-out test fold, which nothing
   above has seen.

Grid search is an explicit loop over a fixed validation fold rather than
``GridSearchCV`` k-fold. Cross-validating would mean resampling inside each
fold and would mix validation rows into training — the point of a dedicated
validation fold is that the resampling boundary stays visible.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import ParameterGrid

from creditscore.config import AppConfig
from creditscore.data.splits import Dataset, resample_training
from creditscore.evaluation.metrics import ClassificationMetrics, compute_metrics
from creditscore.logging import get_logger
from creditscore.models.factory import (
    DISPLAY_NAMES,
    MODEL_KINDS,
    ModelKind,
    build,
    fit_with_weights,
)

log = get_logger(__name__)


@dataclass(slots=True)
class TrainedModel:
    """A fitted, calibrated model plus everything needed to audit it."""

    kind: ModelKind
    display_name: str
    estimator: BaseEstimator
    """The calibrated estimator used for scoring."""
    raw_estimator: BaseEstimator
    """The uncalibrated estimator; SHAP is computed against this one."""
    best_params: dict[str, Any]
    validation_metrics: ClassificationMetrics
    search_trace: list[dict[str, Any]] = field(default_factory=list)
    calibrated: bool = False
    fit_seconds: float = 0.0
    n_train_rows: int = 0
    sample_weighted: bool = False
    suppressed_features: list[str] = field(default_factory=list)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default for each row."""
        return np.asarray(self.estimator.predict_proba(X))[:, 1]

    def raw_predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.raw_estimator.predict_proba(X))[:, 1]

    def summary(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "display_name": self.display_name,
            "best_params": self.best_params,
            "calibrated": self.calibrated,
            "fit_seconds": round(self.fit_seconds, 3),
            "n_train_rows": self.n_train_rows,
            "sample_weighted": self.sample_weighted,
            "suppressed_features": list(self.suppressed_features),
            "validation": self.validation_metrics.to_dict(),
        }


def _carve_watch_set(
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: np.ndarray | None,
    cfg: AppConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray | None]:
    """Split an early-stopping watch set off the training fold, stratified."""
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(X))
    fit_idx, watch_idx = train_test_split(
        indices,
        test_size=cfg.models.early_stopping.holdout_fraction,
        random_state=cfg.project.random_state,
        stratify=y.to_numpy(),
    )
    weights = None if sample_weight is None else sample_weight[fit_idx]
    return (
        X.iloc[fit_idx],
        X.iloc[watch_idx],
        y.iloc[fit_idx],
        y.iloc[watch_idx],
        weights,
    )


def _calibrate(
    estimator: BaseEstimator, X_val: pd.DataFrame, y_val: pd.Series, method: str
) -> BaseEstimator:
    """Wrap a fitted estimator in a calibrator fitted on the validation fold."""
    try:  # scikit-learn >= 1.6
        from sklearn.frozen import FrozenEstimator

        calibrator = CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
    except ImportError:  # pragma: no cover - older scikit-learn
        calibrator = CalibratedClassifierCV(estimator, method=method, cv="prefit")
    calibrator.fit(X_val, y_val)
    return calibrator


def train_model(
    kind: ModelKind,
    dataset: Dataset,
    cfg: AppConfig,
    *,
    sample_weight: np.ndarray | None = None,
    suppress_features: Sequence[str] = (),
) -> TrainedModel:
    """Search, fit and calibrate one model family.

    ``sample_weight`` carries the fairness reweighing weights when mitigation
    is being applied; it aligns with ``dataset.train`` before any resampling.
    ``suppress_features`` names proxy variables to neutralise inside the fitted
    pipeline.
    """
    started = time.perf_counter()

    fit_X, fit_y = dataset.train.X, dataset.train.y
    fit_weight = sample_weight
    watch: tuple[pd.DataFrame, pd.Series] | None = None
    uses_early_stopping = kind == "xgboost" and cfg.models.early_stopping.enabled

    if uses_early_stopping:
        # Carve the watch set out of the training fold *before* resampling, so
        # it stays real data and the validation fold remains reserved for model
        # selection and calibration.
        fit_X, watch_X, fit_y, watch_y, fit_weight = _carve_watch_set(
            dataset.train.X, dataset.train.y, sample_weight, cfg
        )
        watch = (watch_X, watch_y)

    X_train, y_train, weights = resample_training(fit_X, fit_y, cfg, fit_weight)
    spec = build(
        kind,
        cfg,
        y_train=y_train,
        early_stopping=uses_early_stopping,
        suppress_features=suppress_features,
    )
    grid = list(ParameterGrid(spec.grid)) or [{}]

    best_score = -np.inf
    best_params: dict[str, Any] = {}
    best_estimator: BaseEstimator | None = None
    trace: list[dict[str, Any]] = []

    for params in grid:
        candidate = clone(spec.estimator)
        candidate.set_params(**params)
        fit_with_weights(candidate, X_train, y_train, weights, watch=watch)
        val_proba = np.asarray(candidate.predict_proba(dataset.validation.X))[:, 1]
        metrics = compute_metrics(dataset.validation.y.to_numpy(), val_proba)
        trace.append({"params": params, "validation_roc_auc": metrics.roc_auc})
        log.info(
            "train.candidate",
            model=kind,
            params=params,
            validation_roc_auc=round(metrics.roc_auc, 5),
        )
        if metrics.roc_auc > best_score:
            best_score, best_params, best_estimator = metrics.roc_auc, params, candidate

    if best_estimator is None:  # pragma: no cover - impossible with a non-empty grid
        raise RuntimeError(f"no candidate fitted for {kind}")

    if uses_early_stopping:
        best_iteration = getattr(best_estimator, "best_iteration", None)
        if best_iteration is not None:
            best_params = {**best_params, "n_estimators_used": int(best_iteration) + 1}

    raw_estimator = best_estimator
    estimator: BaseEstimator = raw_estimator
    calibrated = False
    if cfg.models.calibration.enabled:
        estimator = _calibrate(
            raw_estimator, dataset.validation.X, dataset.validation.y, cfg.models.calibration.method
        )
        calibrated = True

    val_proba = np.asarray(estimator.predict_proba(dataset.validation.X))[:, 1]
    validation_metrics = compute_metrics(dataset.validation.y.to_numpy(), val_proba)

    model = TrainedModel(
        kind=kind,
        display_name=DISPLAY_NAMES[kind],
        estimator=estimator,
        raw_estimator=raw_estimator,
        best_params=best_params,
        validation_metrics=validation_metrics,
        search_trace=trace,
        calibrated=calibrated,
        fit_seconds=time.perf_counter() - started,
        n_train_rows=len(X_train),
        sample_weighted=sample_weight is not None,
        suppressed_features=list(suppress_features),
    )
    log.info(
        "train.selected",
        model=kind,
        params=best_params,
        **{k: round(v, 5) for k, v in validation_metrics.headline().items()},
        seconds=round(model.fit_seconds, 2),
    )
    return model


def train_all(
    dataset: Dataset,
    cfg: AppConfig,
    *,
    kinds: tuple[ModelKind, ...] = MODEL_KINDS,
    sample_weight: np.ndarray | None = None,
) -> dict[ModelKind, TrainedModel]:
    """Train the full comparative suite."""
    return {kind: train_model(kind, dataset, cfg, sample_weight=sample_weight) for kind in kinds}


#: Model families ordered by complexity, simplest first. Used to break ties
#: between models whose validation performance is indistinguishable.
COMPLEXITY_ORDER: tuple[ModelKind, ...] = ("logistic_regression", "random_forest", "xgboost")


def select_champion(models: dict[ModelKind, TrainedModel], cfg: AppConfig) -> TrainedModel:
    """Pick the deployment candidate by validation performance.

    Ties are broken toward the **simpler** model. Multi-threaded tree fitting
    varies in the last few decimal places between runs, so a strict argmax over
    models separated by ~0.001 AUC will deploy a different family from one run
    to the next on identical inputs — which breaks reproducibility exactly where
    it matters most, in what is actually shipped. Within
    ``models.selection_tolerance`` the candidates are treated as
    indistinguishable and parsimony decides, which is both a stable rule and
    standard model-risk practice.
    """
    if not models:
        raise ValueError("no trained models to select from")
    choice = cfg.models.champion
    if choice != "auto":
        if choice not in models:
            raise ValueError(f"configured champion {choice!r} was not trained")
        return models[choice]

    metric = cfg.models.selection_metric

    def score_of(model: TrainedModel) -> float:
        value = getattr(model.validation_metrics, metric, None)
        if value is None:
            raise ValueError(f"unknown selection metric {metric!r}")
        return float(value)

    def complexity_of(kind: ModelKind) -> int:
        return COMPLEXITY_ORDER.index(kind) if kind in COMPLEXITY_ORDER else len(COMPLEXITY_ORDER)

    best = max(score_of(model) for model in models.values())
    contenders = [
        (kind, model)
        for kind, model in models.items()
        if best - score_of(model) <= cfg.models.selection_tolerance
    ]
    kind, champion = min(contenders, key=lambda item: (complexity_of(item[0]), -score_of(item[1])))

    log.info(
        "champion.selected",
        model=kind,
        metric=metric,
        value=round(score_of(champion), 5),
        best_available=round(best, 5),
        tie_broken_on_parsimony=len(contenders) > 1,
        contenders=[k for k, _ in contenders],
    )
    return champion
