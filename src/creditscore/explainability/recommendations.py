"""Turning a rejection into a route forward.

A score with no path to a better score is a dead end, and for an applicant with
no bureau file it is a permanent one. This module converts the features that
pushed a decision toward decline into concrete, achievable actions, and
quantifies each one by **counterfactually re-scoring the applicant** through the
full calibrated pipeline. The uplift shown is therefore the model's own answer,
not an extrapolation from the SHAP value.

Three rules keep the output honest:

* **Only movable features.** Nothing suggests changing something the applicant
  does not control, and nothing suggests changing a missingness indicator.
* **Only realistic targets.** A feature is moved to a percentile of the
  training population that a comparable applicant actually occupies, not to its
  theoretical best.
* **Only positive, material uplift.** An action that the model does not reward
  is not shown, however intuitive it sounds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from creditscore.config import AppConfig
from creditscore.explainability.shap_engine import LocalExplanation
from creditscore.features.definitions import FEATURE_NAMES, SPEC_BY_NAME, Direction
from creditscore.scoring.scorecard import Scorecard

#: Minimum score gain for an action to be worth telling someone about.
MIN_MATERIAL_UPLIFT = 3

#: Applicant-facing guidance per feature. Written for the target population:
#: prepaid mobile users, BBPS bill payers and UPI wallet holders in India's
#: informal economy, not for salaried borrowers.
ACTION_CATALOGUE: dict[str, str] = {
    "recharge_frequency": (
        "Keep your mobile connection continuously active. Recharging on a steady "
        "schedule — even with a small plan — builds a visible record of regular income."
    ),
    "recharge_interval_cv": (
        "Recharge at a predictable interval rather than only when your balance runs out. "
        "A monthly plan on roughly the same date each month is read as stability, and the "
        "amount does not matter."
    ),
    "recharge_amount_trend": (
        "As your earnings allow, move to a slightly longer-validity plan. A gradual upward "
        "trend in recharge value signals improving income."
    ),
    "recharge_to_income_ratio": (
        "Your mobile spend is high relative to your income. A longer-validity plan usually "
        "costs less per month than repeated small top-ups."
    ),
    "avg_days_late": (
        "Pay your utility bills before the due date. Even a few days earlier, sustained "
        "over several cycles, is one of the strongest positive signals in this assessment."
    ),
    "missed_payment_count": (
        "Avoid skipping a billing cycle. If paying in full is difficult, a partial payment "
        "recorded on time is far better than a cycle closed unpaid."
    ),
    "payment_trend": (
        "Pay each bill a little sooner than the last. The assessment rewards the direction "
        "your payment behaviour is moving in, not only where it stands today."
    ),
    "bill_amount_volatility": (
        "Large swings in your utility bills reduce confidence in the estimate. Steady "
        "month-to-month consumption on a connection in your own name reads as settled."
    ),
    "wallet_txn_frequency": (
        "Route more of your everyday payments through UPI instead of cash. Frequency "
        "matters more than value — small daily payments count."
    ),
    "avg_txn_size": (
        "Where it is practical, use your wallet for larger payments too, not only small "
        "ones. This gives a fuller picture of the money you actually handle."
    ),
    "inflow_outflow_ratio": (
        "Receive your earnings into your wallet or bank account rather than in cash. "
        "Visible inflows are what allow the assessment to see money coming in."
    ),
    "balance_volatility": (
        "Try to hold a small buffer in your wallet rather than emptying it after each "
        "credit. A balance that never reaches zero indicates resilience."
    ),
    "address_change_count": (
        "Keep one address as your registered primary location, even if work takes you "
        "elsewhere seasonally. Regular, repeating movement is already treated as stable; "
        "unrecorded relocation is not."
    ),
    "primary_zone_dwell_days": (
        "Keep a consistent primary district on record. A longer continuous association "
        "with one location strengthens the assessment."
    ),
}

#: Features the applicant cannot meaningfully act on within a lending horizon.
_NOT_ACTIONABLE: frozenset[str] = frozenset({"primary_zone_dwell_days"})


@dataclass(frozen=True, slots=True)
class Recommendation:
    """One actionable improvement with its modelled score impact."""

    feature: str
    label: str
    action: str
    current_value: float
    target_value: float
    current_percentile_band: str
    estimated_score_gain: int
    shap_contribution: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile_band(value: float, reference: pd.Series, higher_is_better: bool) -> str:
    """Where this applicant sits against the training population."""
    thresholds = [("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)]
    percentile = 95
    for key, pct in thresholds:
        if key in reference.index and value <= float(reference[key]):
            percentile = pct
            break
    if not higher_is_better:
        percentile = 100 - percentile
    if percentile <= 25:
        return "bottom quartile"
    if percentile <= 50:
        return "below median"
    if percentile <= 75:
        return "above median"
    return "top quartile"


def _target_value(name: str, current: float, reference: pd.DataFrame, percentile: float) -> float:
    """A realistic target: the given percentile, in the improving direction."""
    spec = SPEC_BY_NAME[name]
    higher_is_better = spec.direction is Direction.HIGHER_IS_BETTER
    key = f"p{int(percentile * 100)}" if higher_is_better else f"p{int((1 - percentile) * 100)}"
    if key not in reference.index:
        key = "p75" if higher_is_better else "p25"
    target = float(cast(float, reference.loc[key, name]))
    # Never propose moving backwards.
    return max(target, current) if higher_is_better else min(target, current)


def generate_recommendations(
    features: pd.DataFrame,
    explanation: LocalExplanation,
    estimator: BaseEstimator,
    scorecard: Scorecard,
    reference: pd.DataFrame,
    cfg: AppConfig,
) -> list[Recommendation]:
    """Rank improvement actions for one applicant by realised score gain.

    ``features`` must be a single-row frame in canonical column order.
    """
    if len(features) != 1:
        raise ValueError("recommendations are generated for one applicant at a time")

    base_pd = float(np.asarray(estimator.predict_proba(features))[0, 1])
    base_score = scorecard.score_one(base_pd)

    contributions = {c.feature: c.shap_value for c in explanation.contributions}
    # Consider only features currently pushing the applicant toward decline.
    candidates = [
        name
        for name in FEATURE_NAMES
        if name not in _NOT_ACTIONABLE and contributions.get(name, 0.0) > 0
    ]
    if not candidates:
        return []

    # One batched forward pass over all counterfactuals.
    trials = pd.concat([features] * len(candidates), ignore_index=True)
    targets: list[float] = []
    for row, name in enumerate(candidates):
        current = float(features.iloc[0][name])
        target = SPEC_BY_NAME[name].clip(
            _target_value(
                name, current, reference, cfg.explainability.recommendation_target_percentile
            )
        )
        trials.loc[row, name] = target
        targets.append(target)

    new_pds = np.asarray(estimator.predict_proba(trials))[:, 1]
    new_scores = scorecard.score(new_pds)

    results: list[Recommendation] = []
    for row, name in enumerate(candidates):
        gain = int(new_scores[row]) - base_score
        if gain < MIN_MATERIAL_UPLIFT:
            continue
        spec = SPEC_BY_NAME[name]
        current = float(features.iloc[0][name])
        results.append(
            Recommendation(
                feature=name,
                label=spec.label,
                action=ACTION_CATALOGUE[name],
                current_value=round(current, 4),
                target_value=round(targets[row], 4),
                current_percentile_band=_percentile_band(
                    current,
                    reference[name],
                    spec.direction is Direction.HIGHER_IS_BETTER,
                ),
                estimated_score_gain=gain,
                shap_contribution=round(contributions[name], 6),
            )
        )

    results.sort(key=lambda r: r.estimated_score_gain, reverse=True)
    return results[: cfg.explainability.max_recommendations]


def adverse_action_reasons(explanation: LocalExplanation, k: int = 4) -> list[str]:
    """Principal reasons for an unfavourable decision, strongest first.

    The disclosure format lenders are expected to provide when a decision goes
    against an applicant. Derived directly from the SHAP decomposition, so the
    reasons given are the reasons the model used.
    """
    reasons: list[str] = []
    for contribution in explanation.top(k, risk_increasing=True):
        spec = SPEC_BY_NAME.get(contribution.feature)
        if spec is None:
            continue
        qualifier = (
            "lower than expected"
            if spec.direction is Direction.HIGHER_IS_BETTER
            else "higher than expected"
        )
        reasons.append(f"{spec.label} is {qualifier} ({contribution.value:.4g} {spec.unit}).")
    return reasons
