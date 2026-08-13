"""The fourteen behavioural features.

This module is the single source of truth for the feature contract. The
simulator, the feature engineer, the model matrix, the SHAP explainer, the API
schema and the dashboard all read their column order and semantics from here,
so a feature can never be added in one place and silently missed in another.

Each feature declares a ``direction``:

``HIGHER_IS_BETTER``
    A larger value indicates lower credit risk.
``LOWER_IS_BETTER``
    A larger value indicates higher credit risk.

The direction is not used by the models — they learn it from data — but it
drives the human-readable explanations and the improvement roadmap, and it is
asserted against the fitted model in the explainability sanity check.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Direction(str, Enum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class FeatureGroup(str, Enum):
    RECHARGE = "recharge"
    UTILITY = "utility"
    WALLET = "wallet"
    LOCATION = "location"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Declarative description of one engineered behavioural feature."""

    name: str
    group: FeatureGroup
    direction: Direction
    unit: str
    label: str
    description: str
    # Plausible operating range. Used for input validation, dashboard sliders
    # and clipping of simulated values. Not a hard modelling constraint.
    lo: float
    hi: float
    # Value substituted when the underlying data stream is absent. For wallet
    # features this is a deliberately neutral value: a cash-only applicant must
    # not be penalised for the absence of a digital trail (report §3.2).
    neutral: float

    def clip(self, value: float) -> float:
        return min(max(value, self.lo), self.hi)


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # ---------------------------------------------------------- recharge (4) --
    FeatureSpec(
        name="recharge_frequency",
        group=FeatureGroup.RECHARGE,
        direction=Direction.HIGHER_IS_BETTER,
        unit="recharges/month",
        label="Recharge frequency",
        description=(
            "Mobile recharge events per month over the observation window. A "
            "sustained recharge cadence evidences recurring disposable income."
        ),
        lo=0.0,
        hi=8.0,
        neutral=1.0,
    ),
    FeatureSpec(
        name="recharge_interval_cv",
        group=FeatureGroup.RECHARGE,
        direction=Direction.LOWER_IS_BETTER,
        unit="coefficient of variation",
        label="Recharge regularity",
        description=(
            "Coefficient of variation of the gap between consecutive recharges. "
            "Low values mean a predictable top-up rhythm; the metric is scale "
            "free, so a disciplined low-spend user is not penalised for "
            "recharging cheaply."
        ),
        lo=0.0,
        hi=2.0,
        neutral=0.55,
    ),
    FeatureSpec(
        name="recharge_amount_trend",
        group=FeatureGroup.RECHARGE,
        direction=Direction.HIGHER_IS_BETTER,
        unit="relative slope/month",
        label="Recharge amount trend",
        description=(
            "Ordinary-least-squares slope of recharge amount over time, "
            "normalised by the mean amount. Serves as an income-direction proxy."
        ),
        lo=-0.5,
        hi=0.5,
        neutral=0.0,
    ),
    FeatureSpec(
        name="recharge_to_income_ratio",
        group=FeatureGroup.RECHARGE,
        direction=Direction.LOWER_IS_BETTER,
        unit="ratio",
        label="Recharge spend share of income",
        description=(
            "Monthly recharge outlay as a share of the monthly income proxy. "
            "A high share indicates telecom spend crowding out other "
            "obligations."
        ),
        lo=0.0,
        hi=0.25,
        neutral=0.03,
    ),
    # ----------------------------------------------------------- utility (4) --
    FeatureSpec(
        name="avg_days_late",
        group=FeatureGroup.UTILITY,
        direction=Direction.LOWER_IS_BETTER,
        unit="days",
        label="Average days late",
        description=(
            "Mean days between a utility bill's due date and its payment date "
            "across the observation window. Negative values mean early payment."
        ),
        lo=-10.0,
        hi=45.0,
        neutral=3.0,
    ),
    FeatureSpec(
        name="missed_payment_count",
        group=FeatureGroup.UTILITY,
        direction=Direction.LOWER_IS_BETTER,
        unit="count",
        label="Missed payments",
        description=(
            "Utility billing cycles closed without payment inside the observation window."
        ),
        lo=0.0,
        hi=12.0,
        neutral=0.0,
    ),
    FeatureSpec(
        name="payment_trend",
        group=FeatureGroup.UTILITY,
        direction=Direction.HIGHER_IS_BETTER,
        unit="days improved/month",
        label="Payment punctuality trend",
        description=(
            "Negated OLS slope of days-late over time: positive values mean the "
            "applicant is paying progressively sooner. Trajectory, unlike a "
            "bureau snapshot, distinguishes a recovering borrower from a "
            "deteriorating one."
        ),
        lo=-3.0,
        hi=3.0,
        neutral=0.0,
    ),
    FeatureSpec(
        name="bill_amount_volatility",
        group=FeatureGroup.UTILITY,
        direction=Direction.LOWER_IS_BETTER,
        unit="coefficient of variation",
        label="Bill amount volatility",
        description=(
            "Coefficient of variation of billed utility amounts. High "
            "volatility flags unstable consumption or shared/irregular "
            "occupancy."
        ),
        lo=0.0,
        hi=1.5,
        neutral=0.30,
    ),
    # ------------------------------------------------------------ wallet (4) --
    FeatureSpec(
        name="wallet_txn_frequency",
        group=FeatureGroup.WALLET,
        direction=Direction.HIGHER_IS_BETTER,
        unit="transactions/month",
        label="Wallet transaction frequency",
        description=(
            "UPI and wallet transactions per month. Evidences active "
            "participation in the digital economy."
        ),
        lo=0.0,
        hi=200.0,
        neutral=24.0,
    ),
    FeatureSpec(
        name="avg_txn_size",
        group=FeatureGroup.WALLET,
        direction=Direction.HIGHER_IS_BETTER,
        unit="INR",
        label="Average transaction size",
        description=(
            "Mean value of wallet transactions. Calibrated against the NPCI "
            "H1-2025 average ticket size of INR 1,348."
        ),
        lo=0.0,
        hi=20000.0,
        neutral=1348.0,
    ),
    FeatureSpec(
        name="inflow_outflow_ratio",
        group=FeatureGroup.WALLET,
        direction=Direction.HIGHER_IS_BETTER,
        unit="ratio",
        label="Inflow to outflow ratio",
        description=(
            "Total credits divided by total debits in the wallet. Values above "
            "1.0 indicate net accumulation; sustained values below 1.0 indicate "
            "drawdown."
        ),
        lo=0.0,
        hi=3.0,
        neutral=1.0,
    ),
    FeatureSpec(
        name="balance_volatility",
        group=FeatureGroup.WALLET,
        direction=Direction.LOWER_IS_BETTER,
        unit="coefficient of variation",
        label="Balance volatility",
        description=(
            "Coefficient of variation of the end-of-day wallet balance. High "
            "values indicate a buffer that is repeatedly exhausted."
        ),
        lo=0.0,
        hi=3.0,
        neutral=0.80,
    ),
    # ---------------------------------------------------------- location (2) --
    FeatureSpec(
        name="address_change_count",
        group=FeatureGroup.LOCATION,
        direction=Direction.LOWER_IS_BETTER,
        unit="effective count",
        label="Effective address changes",
        description=(
            "Address changes over the observation window, discounted by the "
            "regularity of the movement pattern. A seasonal migrant who "
            "alternates predictably between a small set of zones registers a "
            "near-zero effective count; erratic relocation registers the full "
            "count. See creditscore.features.engineering.effective_address_"
            "changes."
        ),
        lo=0.0,
        hi=8.0,
        neutral=0.0,
    ),
    FeatureSpec(
        name="primary_zone_dwell_days",
        group=FeatureGroup.LOCATION,
        direction=Direction.HIGHER_IS_BETTER,
        unit="days",
        label="Primary zone dwell time",
        description=(
            "Days spent in the most-occupied district zone. Zone granularity "
            "only — GPS coordinates are never collected, to avoid indirectly "
            "encoding caste, religion or neighbourhood economic class."
        ),
        lo=0.0,
        hi=365.0,
        neutral=300.0,
    ),
)

#: Canonical model-matrix column order.
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)

#: Missing-data indicators. Carried alongside the fourteen features because the
#: *absence* of a stream is information, but it must never act as a penalty on
#: its own. See docs/model_card.md.
MISSING_INDICATORS: tuple[str, ...] = ("wallet_data_missing", "utility_data_missing")

#: Full model matrix contract.
MODEL_COLUMNS: tuple[str, ...] = FEATURE_NAMES + MISSING_INDICATORS

SPEC_BY_NAME: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}

GROUP_MEMBERS: dict[FeatureGroup, tuple[str, ...]] = {
    group: tuple(s.name for s in FEATURE_SPECS if s.group is group) for group in FeatureGroup
}


#: Human-readable labels for the missingness indicators, which are model
#: columns but not behavioural features and so have no :class:`FeatureSpec`.
INDICATOR_LABELS: dict[str, str] = {
    "wallet_data_missing": "Wallet data unavailable",
    "utility_data_missing": "Utility data unavailable",
}


def display_label(name: str) -> str:
    """Readable label for any model column, indicators included."""
    if name in SPEC_BY_NAME:
        return SPEC_BY_NAME[name].label
    return INDICATOR_LABELS.get(name, name)


def spec(name: str) -> FeatureSpec:
    """Look up a feature spec, with a helpful error for typos."""
    try:
        return SPEC_BY_NAME[name]
    except KeyError:  # pragma: no cover - developer error path
        raise KeyError(f"unknown feature {name!r}; known: {sorted(SPEC_BY_NAME)}") from None


def neutral_vector() -> dict[str, float]:
    """Neutral value for every feature, used as the cold-start prior."""
    return {s.name: s.neutral for s in FEATURE_SPECS}


assert len(FEATURE_SPECS) == 14, "the report specifies exactly fourteen behavioural features"
assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)), "feature names must be unique"
