"""SHAP explanations, global and per applicant.

Shapley values are the only feature-attribution method with the additivity
guarantee a lender needs: the contributions of the fourteen features plus the
base value reconstruct the model's output exactly. That is what makes an
adverse-action notice defensible — the reasons given *are* the decision, not a
plausible story told about it.

Explanations are computed against the **uncalibrated** estimator. The isotonic
calibrator is a monotone post-map: it changes the probability, never the
ranking or the relative pull of each feature, and TreeExplainer cannot see
through it. The additive decomposition is therefore reported in the model's
native margin space, and the score impact of any change is obtained by
re-scoring through the full calibrated pipeline (see
:mod:`creditscore.explainability.recommendations`).

This module normalises the several shapes SHAP returns across model families
and versions into one contract: ``(n_rows, n_features)`` for the probability of
default, plus a scalar base value.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from creditscore.config import AppConfig
from creditscore.features.definitions import (
    MODEL_COLUMNS,
    SPEC_BY_NAME,
    Direction,
    display_label,
)
from creditscore.logging import get_logger

log = get_logger(__name__)

#: Minimum |correlation| between a feature and its own SHAP values before the
#: model is considered to have a directional opinion about that feature at all.
_DIRECTION_MATERIALITY = 0.05


@dataclass(frozen=True, slots=True)
class FeatureContribution:
    """One feature's pull on one applicant's score."""

    feature: str
    label: str
    value: float
    shap_value: float
    """Positive pushes toward default; negative pushes toward repayment."""
    direction: str

    @property
    def helps(self) -> bool:
        return self.shap_value < 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "label": self.label,
            "value": self.value,
            "shap_value": self.shap_value,
            "direction": self.direction,
            "effect": "reduces_risk" if self.helps else "increases_risk",
        }


@dataclass(frozen=True, slots=True)
class LocalExplanation:
    """Additive decomposition of a single prediction."""

    base_value: float
    contributions: list[FeatureContribution]
    margin: float
    """base_value + sum(shap_values); the model's raw output for this row."""

    def top(self, k: int, *, risk_increasing: bool | None = None) -> list[FeatureContribution]:
        items = self.contributions
        if risk_increasing is True:
            items = [c for c in items if c.shap_value > 0]
        elif risk_increasing is False:
            items = [c for c in items if c.shap_value < 0]
        return sorted(items, key=lambda c: abs(c.shap_value), reverse=True)[:k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_value": self.base_value,
            "margin": self.margin,
            "contributions": [c.to_dict() for c in self.contributions],
        }


@dataclass(slots=True)
class GlobalImportance:
    """Population-level feature ranking."""

    mean_abs_shap: dict[str, float]
    mean_signed_shap: dict[str, float]
    n_rows: int
    directional_agreement: dict[str, bool] = field(default_factory=dict)
    """Whether the model's learned direction matches the declared prior."""

    def ranking(self) -> list[tuple[str, float]]:
        return sorted(self.mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "ranking": [
                {
                    "rank": i + 1,
                    "feature": name,
                    "label": display_label(name),
                    "mean_abs_shap": value,
                    "mean_signed_shap": self.mean_signed_shap.get(name, float("nan")),
                    "direction_matches_prior": self.directional_agreement.get(name),
                }
                for i, (name, value) in enumerate(self.ranking())
            ],
        }


def _unwrap(estimator: BaseEstimator) -> tuple[BaseEstimator, Pipeline | None]:
    if isinstance(estimator, Pipeline):
        return estimator.named_steps["model"], estimator
    return estimator, None


def _normalise(values: Any, expected: Any) -> tuple[np.ndarray, float]:
    """Collapse SHAP's several return shapes to ``(n, f)`` and a scalar base.

    Binary tree ensembles variously return a list of two arrays, a
    ``(n, f, 2)`` array, or a plain ``(n, f)`` array depending on the library
    and the model family. In every case the positive class is what we want.
    """
    if isinstance(values, list):
        array = np.asarray(values[-1], dtype=float)
    else:
        array = np.asarray(values, dtype=float)
        if array.ndim == 3:
            array = array[..., -1]
    if array.ndim == 1:
        array = array.reshape(1, -1)

    base = np.asarray(expected, dtype=float)
    base_value = float(base.reshape(-1)[-1]) if base.size > 1 else float(base.reshape(-1)[0])
    return array, base_value


class ShapEngine:
    """Builds and caches a SHAP explainer for a fitted estimator."""

    def __init__(
        self,
        estimator: BaseEstimator,
        background: pd.DataFrame,
        *,
        feature_names: tuple[str, ...] = MODEL_COLUMNS,
    ) -> None:
        import shap

        self.feature_names = tuple(feature_names)
        self._transform: Callable[[pd.DataFrame], Any]
        self._model, self._pipeline = _unwrap(estimator)
        self._background = background.loc[:, list(self.feature_names)].astype(float)

        is_tree = hasattr(self._model, "estimators_") or self._model.__class__.__name__.startswith(
            "XGB"
        )
        if is_tree:
            # tree_path_dependent: exact, fast, and needs no background pass.
            self._explainer = shap.TreeExplainer(self._model)
            self._transform = self._identity
            self._kind = "tree"
        else:
            transformed = self._apply_pipeline_prefix(self._background)
            self._explainer = shap.LinearExplainer(self._model, transformed)
            self._transform = self._apply_pipeline_prefix
            self._kind = "linear"
        log.info("shap.engine_ready", kind=self._kind, model=self._model.__class__.__name__)

    # ------------------------------------------------------------- helpers --

    def _identity(self, X: pd.DataFrame) -> pd.DataFrame:
        return X

    def _apply_pipeline_prefix(self, X: pd.DataFrame) -> np.ndarray:
        """Run every pipeline step before the estimator (i.e. the scaler)."""
        if self._pipeline is None:
            return np.asarray(X, dtype=float)
        data: Any = X
        for name, step in self._pipeline.steps[:-1]:
            data = step.transform(data)
            del name
        return np.asarray(data, dtype=float)

    def _shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        frame = X.loc[:, list(self.feature_names)].astype(float)
        raw = self._explainer.shap_values(self._transform(frame))
        return _normalise(raw, self._explainer.expected_value)

    # ----------------------------------------------------------------- api --

    def explain_local(self, X: pd.DataFrame) -> list[LocalExplanation]:
        """Per-row additive decompositions."""
        values, base = self._shap_values(X)
        frame = X.loc[:, list(self.feature_names)].astype(float)
        out: list[LocalExplanation] = []
        for i in range(values.shape[0]):
            contributions = [
                FeatureContribution(
                    feature=name,
                    label=display_label(name),
                    value=float(frame.iloc[i][name]),
                    shap_value=float(values[i, j]),
                    direction=(
                        SPEC_BY_NAME[name].direction.value
                        if name in SPEC_BY_NAME
                        else Direction.LOWER_IS_BETTER.value
                    ),
                )
                for j, name in enumerate(self.feature_names)
            ]
            out.append(
                LocalExplanation(
                    base_value=base,
                    contributions=contributions,
                    margin=float(base + values[i].sum()),
                )
            )
        return out

    def _cost_capped_sample(self, requested: int, n_rows: int) -> int:
        """Shrink the global sample when the model makes exact SHAP expensive.

        ``tree_path_dependent`` SHAP costs roughly ``O(trees · leaves · depth²)``
        per row. A wide, deep random forest can therefore take *hours* on a
        sample that a boosted model handles in seconds — the difference is
        three orders of magnitude, not a constant factor. Rather than let a
        pipeline run appear to hang, the sample is capped against a budget
        derived from the fitted ensemble's actual size.
        """
        estimators = getattr(self._model, "estimators_", None)
        if estimators is None:
            return min(requested, n_rows)

        n_trees = len(estimators)
        depths = [getattr(t.tree_, "max_depth", 0) for t in estimators[:20]]
        depth = max(depths) if depths else 0
        if n_trees == 0 or depth == 0:
            return min(requested, n_rows)

        # Budget tuned so a 300-tree, depth-16 forest lands near 1,000 rows —
        # ample for a stable mean-|SHAP| ranking, and seconds rather than hours.
        budget = 80_000_000 / max(n_trees * depth * depth, 1)
        capped = int(max(300, min(requested, budget)))
        if capped < requested:
            log.warning(
                "shap.global_sample_capped",
                requested=requested,
                using=capped,
                trees=n_trees,
                max_depth=depth,
                reason="exact tree SHAP cost grows with trees x depth^2",
            )
        return min(capped, n_rows)

    def explain_global(self, X: pd.DataFrame, sample: int | None = None) -> GlobalImportance:
        """Mean absolute SHAP per feature over a sample of rows."""
        frame = X
        if sample is not None:
            n = self._cost_capped_sample(sample, len(X))
            if n < len(X):
                frame = X.sample(n=n, random_state=0)
        values, _ = self._shap_values(frame)

        mean_abs = {
            name: float(np.abs(values[:, j]).mean()) for j, name in enumerate(self.feature_names)
        }
        mean_signed = {
            name: float(values[:, j].mean()) for j, name in enumerate(self.feature_names)
        }

        # Sanity check: does the model agree with the declared direction of each
        # feature? Correlating the feature value against its own SHAP value
        # gives the model's learned monotonic sense. A disagreement is not an
        # error, but it is something a reviewer must see before deployment.
        agreement: dict[str, bool] = {}
        arr = frame.loc[:, list(self.feature_names)].astype(float).to_numpy()
        for j, name in enumerate(self.feature_names):
            if name not in SPEC_BY_NAME:
                continue
            column = arr[:, j]
            if float(column.std()) < 1e-12:
                continue
            corr = float(np.corrcoef(column, values[:, j])[0, 1])
            if not np.isfinite(corr) or abs(corr) < _DIRECTION_MATERIALITY:
                # The model has no meaningful monotone view of this feature;
                # calling that a "mismatch" would be noise, not a finding.
                continue
            expected_sign = (
                -1.0 if SPEC_BY_NAME[name].direction is Direction.HIGHER_IS_BETTER else 1.0
            )
            agreement[name] = bool(np.sign(corr) == expected_sign)

        mismatched = [k for k, ok in agreement.items() if not ok]
        if mismatched:
            log.warning("shap.direction_mismatch", features=mismatched)

        return GlobalImportance(
            mean_abs_shap=mean_abs,
            mean_signed_shap=mean_signed,
            n_rows=len(frame),
            directional_agreement=agreement,
        )


def build_background(X: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """Sample a compact, representative background set to ship with the model."""
    n = min(cfg.explainability.background_sample, len(X))
    return X.sample(n=n, random_state=cfg.project.random_state).reset_index(drop=True)


def build_feature_reference(X: pd.DataFrame) -> pd.DataFrame:
    """Percentile grid per feature, used to phrase improvement targets.

    Shipped inside the artefact so the API can say "your regularity is in the
    bottom quartile of comparable applicants" without access to training data.
    """
    quantiles = [0.05, 0.10, 0.25, 0.50, 0.70, 0.75, 0.90, 0.95]
    reference = X.loc[:, list(MODEL_COLUMNS)].astype(float).quantile(quantiles)
    reference.index = [f"p{int(q * 100)}" for q in quantiles]
    return reference
