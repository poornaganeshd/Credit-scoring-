"""Pre-processing bias mitigation by reweighing.

Implements Kamiran & Calders (2012). For every (protected group, outcome) cell
the weight is the ratio of the count expected under independence to the count
actually observed:

.. math::

    w(a, y) = \\frac{P(A=a)\\,P(Y=y)}{P(A=a, Y=y)}

Training on these weights makes the protected attribute and the label
statistically independent *in the training distribution*, so the estimator has
no incentive to use group membership as a proxy for risk.

Reweighing was chosen over in-processing (adversarial debiasing) and
post-processing (per-group thresholds) for two reasons that matter in a lending
context:

* **The deployed model stays a plain classifier.** Nothing about scoring time
  changes, so the pipeline needs no protected attribute at inference — which
  matters because at inference the applicant's gender and migrant status are
  frequently unknown, and asking for them to run the model would itself be
  objectionable.
* **No per-group decision thresholds.** Applying a different cut-off by gender
  or region is disparate *treatment*, which is a far harder legal position than
  correcting disparate *impact* during training.

The cost is that reweighing targets independence only; the audit therefore
re-checks separation (equalised odds) after mitigation rather than assuming it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from creditscore.logging import get_logger

log = get_logger(__name__)

_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class ReweighingResult:
    """Per-row weights plus the cell table that produced them."""

    weights: np.ndarray
    cell_weights: dict[str, float]
    attributes: tuple[str, ...]

    def describe(self) -> dict[str, float]:
        return {
            "min": float(self.weights.min()),
            "max": float(self.weights.max()),
            "mean": float(self.weights.mean()),
            "effective_sample_size": float(
                self.weights.sum() ** 2 / max(float((self.weights**2).sum()), _EPS)
            ),
        }


def compute_reweighing(
    y: pd.Series | np.ndarray,
    attributes: pd.DataFrame,
    attribute_names: list[str] | tuple[str, ...],
) -> ReweighingResult:
    """Kamiran-Calders weights over the joint of ``attribute_names``.

    Weighting on the *joint* rather than one attribute at a time matters here:
    a rural seasonal migrant woman sits in the intersection of all three
    breached dimensions, and correcting each margin separately would leave that
    cell under-corrected.
    """
    names = tuple(attribute_names)
    if not names:
        raise ValueError("at least one protected attribute is required")
    missing = set(names) - set(attributes.columns)
    if missing:
        raise ValueError(f"protected attributes not found: {sorted(missing)}")

    y_arr = np.asarray(pd.Series(y).to_numpy()).astype(int)
    if len(attributes) != y_arr.size:
        raise ValueError("attributes and y must align")

    group_key = attributes[list(names)].astype(str).agg("|".join, axis=1).to_numpy()
    n = float(y_arr.size)

    weights = np.ones(n_ := y_arr.size, dtype=float)
    cell_weights: dict[str, float] = {}

    for group in np.unique(group_key):
        group_mask = group_key == group
        p_group = float(group_mask.sum()) / n
        for label in (0, 1):
            label_mask = y_arr == label
            p_label = float(label_mask.sum()) / n
            cell_mask = group_mask & label_mask
            p_cell = float(cell_mask.sum()) / n
            if p_cell < _EPS:
                # Empty cell: nothing to reweight, and 0/0 would be undefined.
                continue
            weight = (p_group * p_label) / p_cell
            weights[cell_mask] = weight
            cell_weights[f"{group}|y={label}"] = float(weight)

    # Normalise to mean 1 so the effective sample size — and therefore any
    # regularisation strength tuned before mitigation — is preserved.
    weights *= n_ / max(float(weights.sum()), _EPS)

    result = ReweighingResult(weights=weights, cell_weights=cell_weights, attributes=names)
    log.info("reweighing.computed", attributes=list(names), **result.describe())
    return result


# --------------------------------------------------------------------------- #
# Proxy suppression
# --------------------------------------------------------------------------- #
#
# Reweighing has a precondition that is easy to miss: it corrects a *base-rate*
# imbalance between groups. When the groups already default at the same rate,
# every cell weight is ~1.0 and reweighing is a no-op, however severe the
# measured disparate impact.
#
# That is exactly the situation this system faces. The disparity here does not
# come from one group repaying less often; it comes from one group's behaviour
# being *measured worse* — a shared household handset makes a recharge record
# look erratic, an absent utility connection sends the strongest trajectory
# features to neutral. The model then reads degraded measurement as elevated
# risk.
#
# The remedy for a proxy channel is to close the channel. Each feature is scored
# for how strongly it carries group membership, and the worst offenders are
# neutralised: replaced by a constant for every applicant, so the model cannot
# use them at all.
#
# Neutralising rather than dropping is deliberate. The feature contract, the API
# schema and the artefact's column order stay intact, and the transform lives
# inside the fitted pipeline — so it applies identically at serving time and,
# critically, **needs no protected attribute at inference**. A repair that
# required knowing an applicant's gender in order to score them would be worse
# than the problem it solves.


def proxy_associations(
    X: pd.DataFrame,
    attributes: pd.DataFrame,
    attribute_names: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """How strongly each feature encodes membership of a protected group.

    Point-biserial correlation between the feature and a group indicator,
    absolute value, maximised over the supplied attributes. A feature scoring
    high is one an auditor would call a proxy variable.
    """
    scores: dict[str, float] = dict.fromkeys(X.columns, 0.0)
    for attribute in attribute_names:
        values = attributes[attribute].astype(str).to_numpy()
        for group in np.unique(values):
            indicator = (values == group).astype(float)
            if indicator.std() < _EPS:
                continue
            for column in X.columns:
                series = X[column].to_numpy(dtype=float)
                if series.std() < _EPS:
                    continue
                corr = float(np.corrcoef(series, indicator)[0, 1])
                if np.isfinite(corr):
                    scores[column] = max(scores[column], abs(corr))
    return scores


def select_proxy_features(
    associations: dict[str, float], threshold: float, *, max_features: int | None = None
) -> list[str]:
    """Features whose association with a protected group exceeds ``threshold``.

    Returned strongest-first, so a caller that caps the count suppresses the
    worst offenders rather than an arbitrary subset.
    """
    ranked = sorted(
        (name for name, score in associations.items() if score >= threshold),
        key=lambda name: associations[name],
        reverse=True,
    )
    return ranked[:max_features] if max_features is not None else ranked


class ProxyNeutralizer(BaseEstimator, TransformerMixin):
    """Replaces named columns with a constant learned from the training fold.

    Equivalent to removing the feature, but shape-preserving, so the model
    matrix contract is unchanged and the artefact stays loadable by code that
    knows nothing about mitigation.
    """

    def __init__(self, features: Sequence[str] = ()) -> None:
        # Stored verbatim, not copied or coerced: ``sklearn.base.clone`` compares
        # constructor arguments against ``get_params`` by identity and refuses to
        # clone an estimator whose ``__init__`` modified one. Normalisation
        # happens in ``fit``, where it belongs.
        self.features = features

    def fit(self, X: pd.DataFrame, y: object = None) -> ProxyNeutralizer:  # noqa: ARG002 - sklearn transformer API
        frame = pd.DataFrame(X)
        names = list(self.features)
        unknown = set(names) - set(frame.columns)
        if unknown:
            raise ValueError(f"cannot neutralise unknown features: {sorted(unknown)}")
        self.fill_values_: dict[str, float] = {
            name: float(frame[name].median()) for name in names
        }
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame(X).copy()
        for name, value in getattr(self, "fill_values_", {}).items():
            if name in frame.columns:
                frame[name] = value
        return frame

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:  # noqa: ARG002 - sklearn transformer API
        return np.asarray(getattr(self, "feature_names_in_", []), dtype=object)


def verify_independence(
    y: np.ndarray, attributes: pd.DataFrame, names: tuple[str, ...], weights: np.ndarray
) -> dict[str, float]:
    """Weighted default rate per group; these should be near-identical.

    A useful assertion in tests and a useful log line in production: if the
    weighted rates still differ materially, the weights were computed against
    the wrong frame.
    """
    group_key = attributes[list(names)].astype(str).agg("|".join, axis=1).to_numpy()
    out: dict[str, float] = {}
    for group in np.unique(group_key):
        mask = group_key == group
        total = float(weights[mask].sum())
        out[str(group)] = float((weights[mask] * y[mask]).sum() / max(total, _EPS))
    return out
