"""The latent structure shared by the outcome and the observable signals.

Kept in its own module because two things depend on it and neither should own
it: :mod:`creditscore.data.base` needs it to generate the default outcome, and
:mod:`creditscore.data.simulator` needs it to generate the event streams.

The generative story, in full:

.. code-block:: text

    discipline  ~  N(0, 1)                       latent financial discipline
    z_j         =  rho_j * discipline + noise    per-feature observable signal
    risk        =  linear(discipline) + nonlinear(z) + age
    default     ~  Bernoulli(sigmoid(a + risk))

Two properties are deliberate.

**Signals are noisy readouts, not the label.** ``z`` never contains the outcome,
so no amount of modelling can exceed the information the noise level allows.
``signal_to_noise`` is therefore the single dial that sets the ceiling.

**Risk carries genuine interaction structure.** ``nonlinear(z)`` contains
threshold and compounding effects — deteriorating punctuality *combined with*
lateness, a draining wallet *combined with* an exhausted buffer. These are the
patterns credit risk actually exhibits, they are learnable from the features,
and they are invisible to an additive model. That is what separates the
gradient-boosted model from the logistic baseline here, and it is why the
comparison in the paper's Table 1 is a meaningful one rather than an artefact.
"""

from __future__ import annotations

import numpy as np

#: How strongly each feature's generating parameter tracks the latent
#: discipline, before the global ``signal_to_noise`` scaling.
#:
#: The ordering encodes the paper's explainability hypothesis (§5.2):
#: *trajectory* features outrank *level* features, which outrank *volume*
#: features. Because it is a property of the simulator, a SHAP ranking that
#: recovers this order confirms the pipeline reads the signal it was given —
#: it is not independent evidence about real borrowers. See docs/model_card.md.
FEATURE_LOADINGS: dict[str, float] = {
    "payment_trend": 0.95,
    "avg_days_late": 0.85,
    "inflow_outflow_ratio": 0.78,
    "missed_payment_count": 0.72,
    "recharge_interval_cv": 0.65,
    "balance_volatility": 0.60,
    "recharge_amount_trend": 0.55,
    "bill_amount_volatility": 0.45,
    "recharge_to_income_ratio": 0.42,
    "wallet_txn_frequency": 0.38,
    "avg_txn_size": 0.30,
    "recharge_frequency": 0.28,
    "address_change_count": 0.25,
    "primary_zone_dwell_days": 0.22,
}

LOADING_ORDER: tuple[str, ...] = tuple(FEATURE_LOADINGS)
_INDEX: dict[str, int] = {name: i for i, name in enumerate(LOADING_ORDER)}

#: Weight on the latent in the linear part of the risk index. Deliberately
#: modest: most of the risk surface lives in the structured terms below, which
#: is what makes the linear-vs-ensemble comparison informative.
LINEAR_RISK_WEIGHT = 0.22


def draw_signals(rng: np.random.Generator, discipline: np.ndarray, snr: float) -> np.ndarray:
    """Per-feature standardised signals correlated with ``discipline``.

    Returns an ``(n, n_features)`` array whose column *j* has unit variance and
    ``corr(z_j, discipline) = snr * loading_j``. In every column a **higher
    value means better behaviour**, whatever the sign convention of the feature
    it eventually drives; the stream generators handle that inversion.
    """
    loadings = np.array([FEATURE_LOADINGS[name] for name in LOADING_ORDER], dtype=float)
    rho = np.clip(snr * loadings, 0.0, 0.999)
    noise = rng.standard_normal((discipline.size, rho.size))
    return discipline[:, None] * rho[None, :] + noise * np.sqrt(1.0 - rho[None, :] ** 2)


def _col(signals: np.ndarray, name: str) -> np.ndarray:
    return signals[:, _INDEX[name]]


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def nonlinear_risk(signals: np.ndarray) -> np.ndarray:
    """Interaction, threshold and non-monotone structure in the risk surface.

    Every term is a documented credit-risk phenomenon rather than an arbitrary
    polynomial, and each one is invisible to an additive model.

    **Interaction and threshold effects** — monotone in each argument, but not
    separable:

    * *Compounding deterioration* — lateness matters far more when the trend is
      also worsening. The level alone understates the risk.
    * *Buffer exhaustion* — net outflow is survivable with a reserve and
      dangerous without one; together they are worse than their sum.
    * *Reinforcing discipline* — a regular top-up rhythm alongside improving
      punctuality protects beyond either signal individually.
    * *Convex delinquency* — the second missed bill is worse than the first.

    **Non-monotone effects** — where "more" stops being "better", and which
    therefore have no linear projection at all:

    * *Implausible inflow* — an inflow-to-outflow ratio far above normal is not
      thrift. It is a one-off credit, a pass-through account, or funds parked
      and immediately withdrawn, and it does not indicate repayment capacity.
    * *Top-up churn* — a very high recharge count combined with a high telecom
      spend share is cash-flow stress showing up as many tiny top-ups, not the
      healthy cadence that a moderate recharge frequency indicates.
    * *Nominal connection* — near-flat utility bills alongside no digital
      activity suggest a dormant or shared connection, so the apparent
      stability of those bills is not evidence of anything.

    These three are the reason a tree ensemble should beat the logistic
    baseline on this data, and the reason that gap is a real finding about the
    feature set rather than an artefact of model capacity.
    """
    payment_trend = _col(signals, "payment_trend")
    days_late = _col(signals, "avg_days_late")
    inflow = _col(signals, "inflow_outflow_ratio")
    balance = _col(signals, "balance_volatility")
    missed = _col(signals, "missed_payment_count")
    regularity = _col(signals, "recharge_interval_cv")
    burden = _col(signals, "recharge_to_income_ratio")
    frequency = _col(signals, "recharge_frequency")
    bill_volatility = _col(signals, "bill_amount_volatility")
    wallet_frequency = _col(signals, "wallet_txn_frequency")

    interactions = (
        0.85 * _relu(-payment_trend) * _relu(-days_late)
        + 0.70 * _relu(-inflow) * _relu(-balance)
        - 0.60 * _relu(payment_trend) * _relu(regularity)
        + 0.50 * _relu(-missed) ** 2
    )
    non_monotone = (
        1.25 * _relu(inflow - 0.95) ** 2
        + 1.10 * _relu(frequency - 0.70) * _relu(-burden - 0.10)
        + 0.90 * _relu(bill_volatility - 0.80) * _relu(-wallet_frequency)
    )
    return interactions + non_monotone


def risk_index(
    discipline: np.ndarray, signals: np.ndarray, age: np.ndarray | None = None
) -> np.ndarray:
    """Log-odds of default, up to an intercept solved for the target base rate."""
    index = -LINEAR_RISK_WEIGHT * discipline + nonlinear_risk(signals)
    if age is not None:
        # Younger and much older applicants carry extra risk, matching the shape
        # of the age/default relationship in the GMSC benchmark.
        index = index + 0.35 * ((age - 45.0) / 20.0) ** 2
    return index


def solve_intercept(index: np.ndarray, target_rate: float, tol: float = 1e-10) -> float:
    """Bisect for the intercept making ``mean(sigmoid(a + index))`` hit target."""
    if not 0.0 < target_rate < 1.0:
        raise ValueError("target_rate must lie strictly inside (0, 1)")
    lo, hi = -30.0, 30.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        rate = float((1.0 / (1.0 + np.exp(-(mid + index)))).mean())
        if abs(rate - target_rate) < tol:
            return mid
        if rate < target_rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
