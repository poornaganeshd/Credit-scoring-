"""Raw consented events → the fourteen behavioural features.

There is exactly one implementation of each feature. The batch training
pipeline and the live scoring API both call the functions in this module, so a
feature can never mean one thing offline and another online — the classic
source of train/serve skew in credit systems.

Two policy decisions are encoded here and are load-bearing for the paper's
claims:

**Missing data is never a penalty.**
    A cash-only applicant has no wallet trail. Their wallet features take the
    population-neutral values declared in :mod:`creditscore.features.definitions`
    and ``wallet_data_missing`` is raised. An absent utility connection is
    flagged through ``utility_data_missing`` rather than silently imputed, so
    the model can learn that *absence* is uninformative while a *missed* bill,
    which is a genuine event, is not.

**Predictable movement is stability, not instability.**
    ``address_change_count`` is a regularity-discounted count. A seasonal
    migrant alternating between two zones on a stable cycle scores near zero;
    erratic relocation scores the full count. See
    :func:`effective_address_changes`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from creditscore.features.definitions import (
    FEATURE_NAMES,
    MISSING_INDICATORS,
    MODEL_COLUMNS,
    SPEC_BY_NAME,
    neutral_vector,
    spec,
)
from creditscore.schemas import ApplicantRecord, DataStream, FeatureVector

_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Numeric primitives
# --------------------------------------------------------------------------- #


def coefficient_of_variation(values: np.ndarray, *, min_n: int = 2) -> float | None:
    """Scale-free dispersion: ``std / mean``.

    Returns ``None`` when there is too little data or the mean is degenerate,
    which the callers translate into the feature's neutral value rather than
    into an extreme score.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_n:
        return None
    mean = float(arr.mean())
    if abs(mean) < _EPS:
        return None
    return float(arr.std(ddof=0) / abs(mean))


def ols_slope(y: np.ndarray, x: np.ndarray | None = None) -> float | None:
    """Least-squares slope of ``y`` on ``x`` (defaults to an index)."""
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(y_arr)
    y_arr = y_arr[mask]
    if y_arr.size < 3:
        # Two points define a line exactly; a "trend" from two observations is
        # noise, so we decline to report one.
        return None
    x_arr = np.arange(y_arr.size, dtype=float) if x is None else np.asarray(x, dtype=float)[mask]
    x_var = float(((x_arr - x_arr.mean()) ** 2).sum())
    if x_var < _EPS:
        return None
    cov = float(((x_arr - x_arr.mean()) * (y_arr - y_arr.mean())).sum())
    return cov / x_var


def relative_trend(values: np.ndarray, periods_per_month: float = 1.0) -> float | None:
    """Slope of ``values`` normalised by their mean, expressed per month.

    Normalising makes the trend comparable between an applicant who recharges
    INR 99 and one who recharges INR 999 — the point is direction, not level.
    """
    arr = np.asarray(values, dtype=float)
    slope = ols_slope(arr)
    if slope is None:
        return None
    mean = float(np.abs(arr).mean())
    if mean < _EPS:
        return None
    return float(slope / mean * periods_per_month)


# --------------------------------------------------------------------------- #
# Location stability
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class LocationStabilityPolicy:
    """Tunables for the seasonal-migration discount.

    ``regularity_tau``
        Coefficient-of-variation scale at which a movement pattern stops
        counting as regular. At CV = tau the regularity term is ``exp(-1) ≈
        0.37``; by CV = 2*tau it is effectively zero.
    ``max_cycle_zones``
        A cycle over more than this many distinct zones is treated as drift
        rather than a commute, and receives no discount.
    ``min_concentration``
        Share of observed days that must fall in the two most-occupied zones
        for the pattern to count as a cycle.
    """

    regularity_tau: float = 0.35
    max_cycle_zones: int = 3
    min_concentration: float = 0.85


DEFAULT_LOCATION_POLICY = LocationStabilityPolicy()


def cyclic_stability(
    spell_days: np.ndarray,
    zone_ids: list[str],
    *,
    policy: LocationStabilityPolicy = DEFAULT_LOCATION_POLICY,
) -> float:
    """Degree to which a movement history is a *repeating cycle* in ``[0, 1]``.

    A value of 1.0 means the applicant moves on a stable, predictable rhythm
    between a small set of zones — the seasonal-migrant pattern, which is a
    form of stability. A value of 0.0 means the movement carries no discernible
    pattern.

    The right-censored final spell is excluded from the regularity estimate: it
    is truncated by the observation window, not by the applicant's behaviour,
    and including it would make every regular migrant look irregular.
    """
    days = np.asarray(spell_days, dtype=float)
    if days.size < 2 or len(zone_ids) != days.size:
        return 0.0

    distinct = len(set(zone_ids))
    if distinct < 2 or distinct > policy.max_cycle_zones:
        return 0.0

    # A cycle must revisit somewhere.
    revisits = sum(1 for i, z in enumerate(zone_ids) if z in zone_ids[:i])
    if revisits == 0:
        return 0.0

    complete = days[:-1]  # drop the censored tail
    cv = coefficient_of_variation(complete, min_n=2)
    if cv is None:
        return 0.0
    regularity = float(np.exp(-((cv / policy.regularity_tau) ** 2)))

    totals: dict[str, float] = {}
    for zone, d in zip(zone_ids, days, strict=True):
        totals[zone] = totals.get(zone, 0.0) + float(d)
    total_days = sum(totals.values())
    if total_days < _EPS:
        return 0.0
    top_two = sum(sorted(totals.values(), reverse=True)[:2])
    concentration = top_two / total_days
    if concentration < policy.min_concentration:
        return 0.0

    return float(np.clip(regularity * concentration, 0.0, 1.0))


def effective_address_changes(
    spell_days: np.ndarray,
    zone_ids: list[str],
    *,
    policy: LocationStabilityPolicy = DEFAULT_LOCATION_POLICY,
) -> float:
    """Address changes discounted by how predictable the movement is.

    ``effective = raw_changes * (1 - cyclic_stability)``

    A naive "more moves = more risk" rule misclassifies India's ~80 million
    seasonal migrant workers, whose movement is an income strategy rather than
    a risk signal. This discount is the mechanism that prevents that.
    """
    raw_changes = max(len(zone_ids) - 1, 0)
    if raw_changes == 0:
        return 0.0
    return float(raw_changes * (1.0 - cyclic_stability(spell_days, zone_ids, policy=policy)))


def primary_zone_dwell_days(spell_days: np.ndarray, zone_ids: list[str]) -> float:
    """Total days spent in the single most-occupied zone."""
    if not zone_ids:
        return 0.0
    totals: dict[str, float] = {}
    for zone, d in zip(zone_ids, np.asarray(spell_days, dtype=float), strict=True):
        totals[zone] = totals.get(zone, 0.0) + float(d)
    return float(max(totals.values()))


# --------------------------------------------------------------------------- #
# Per-stream feature blocks
# --------------------------------------------------------------------------- #


def recharge_features(
    amounts: np.ndarray,
    day_offsets: np.ndarray,
    *,
    months: float,
    monthly_income_inr: float,
) -> dict[str, float]:
    """Four recharge features from amounts and their day offsets."""
    out = {name: SPEC_BY_NAME[name].neutral for name in ("recharge_interval_cv",)}
    amounts = np.asarray(amounts, dtype=float)
    offsets = np.sort(np.asarray(day_offsets, dtype=float))
    n = amounts.size

    out["recharge_frequency"] = float(n / months) if months > 0 else 0.0

    gaps = np.diff(offsets) if n >= 2 else np.array([])
    cv = coefficient_of_variation(gaps, min_n=2)
    if cv is not None:
        out["recharge_interval_cv"] = cv

    trend = relative_trend(amounts)
    out["recharge_amount_trend"] = trend if trend is not None else 0.0

    monthly_spend = float(amounts.sum() / months) if months > 0 else 0.0
    out["recharge_to_income_ratio"] = (
        monthly_spend / monthly_income_inr if monthly_income_inr > _EPS else 0.0
    )
    return out


def utility_features(
    days_late: np.ndarray,
    amounts: np.ndarray,
    *,
    months: float,
) -> dict[str, float]:
    """Four utility features.

    ``days_late`` uses ``NaN`` for a cycle that closed unpaid. Unpaid cycles
    are excluded from the punctuality statistics — they are counted once, as a
    missed payment, rather than twice.
    """
    days_late = np.asarray(days_late, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    paid = days_late[np.isfinite(days_late)]

    out: dict[str, float] = {}
    out["avg_days_late"] = (
        float(paid.mean()) if paid.size else SPEC_BY_NAME["avg_days_late"].neutral
    )
    out["missed_payment_count"] = float(np.count_nonzero(~np.isfinite(days_late)))

    # Punctuality *improving* is a positive signal, so the slope is negated:
    # falling days-late becomes a rising payment_trend.
    slope = ols_slope(paid)
    periods_per_month = (paid.size / months) if months > 0 and paid.size else 1.0
    out["payment_trend"] = float(-slope * periods_per_month) if slope is not None else 0.0

    cv = coefficient_of_variation(amounts, min_n=3)
    out["bill_amount_volatility"] = (
        cv if cv is not None else SPEC_BY_NAME["bill_amount_volatility"].neutral
    )
    return out


def wallet_features(
    amounts: np.ndarray,
    directions: np.ndarray,
    balances: np.ndarray,
    *,
    months: float,
) -> dict[str, float]:
    """Four wallet features.

    ``directions`` is ``+1`` for a credit and ``-1`` for a debit.
    """
    amounts = np.asarray(amounts, dtype=float)
    directions = np.asarray(directions, dtype=float)
    balances = np.asarray(balances, dtype=float)

    out: dict[str, float] = {}
    out["wallet_txn_frequency"] = float(amounts.size / months) if months > 0 else 0.0
    out["avg_txn_size"] = (
        float(amounts.mean()) if amounts.size else SPEC_BY_NAME["avg_txn_size"].neutral
    )

    inflow = float(amounts[directions > 0].sum())
    outflow = float(amounts[directions < 0].sum())
    if outflow > _EPS:
        out["inflow_outflow_ratio"] = inflow / outflow
    else:
        # Credits with no debits is not "infinitely good"; treat as neutral.
        out["inflow_outflow_ratio"] = SPEC_BY_NAME["inflow_outflow_ratio"].neutral

    cv = coefficient_of_variation(balances, min_n=3)
    out["balance_volatility"] = cv if cv is not None else SPEC_BY_NAME["balance_volatility"].neutral
    return out


def location_features(
    spell_days: np.ndarray,
    zone_ids: list[str],
    *,
    policy: LocationStabilityPolicy = DEFAULT_LOCATION_POLICY,
) -> dict[str, float]:
    """Two location features, both at district-zone granularity."""
    return {
        "address_change_count": effective_address_changes(spell_days, zone_ids, policy=policy),
        "primary_zone_dwell_days": primary_zone_dwell_days(spell_days, zone_ids),
    }


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def assemble(
    *,
    recharge: dict[str, float] | None,
    utility: dict[str, float] | None,
    wallet: dict[str, float] | None,
    location: dict[str, float] | None,
) -> dict[str, float]:
    """Merge the stream blocks, applying the missing-data policy, then clip.

    ``None`` means *the stream was not available at all* (no consent, or no
    account). That is different from an empty stream that was available: the
    callers below encode that distinction.
    """
    values = neutral_vector()
    for block in (recharge, utility, wallet, location):
        if block:
            values.update(block)

    values["wallet_data_missing"] = 1.0 if wallet is None else 0.0
    values["utility_data_missing"] = 1.0 if utility is None else 0.0

    clipped = {name: spec(name).clip(float(values[name])) for name in FEATURE_NAMES}
    clipped.update({name: float(values[name]) for name in MISSING_INDICATORS})
    return clipped


def engineer_features(
    record: ApplicantRecord,
    *,
    policy: LocationStabilityPolicy = DEFAULT_LOCATION_POLICY,
) -> FeatureVector:
    """Engineer the fourteen features for a single applicant record.

    Only consented streams are read; an un-consented stream is treated exactly
    like an absent one.
    """
    months = float(record.observation_months)
    origin: date = record.as_of

    recharge_block: dict[str, float] | None = None
    if record.consented(DataStream.RECHARGE) and record.recharges:
        recharge_block = recharge_features(
            np.array([e.amount_inr for e in record.recharges], dtype=float),
            np.array([(e.event_date - origin).days for e in record.recharges], dtype=float),
            months=months,
            monthly_income_inr=record.monthly_income_proxy_inr,
        )

    utility_block: dict[str, float] | None = None
    if record.consented(DataStream.UTILITY) and record.utility_bills:
        bills = sorted(record.utility_bills, key=lambda b: b.due_date)
        utility_block = utility_features(
            np.array([b.days_late if b.days_late is not None else np.nan for b in bills]),
            np.array([b.amount_inr for b in bills], dtype=float),
            months=months,
        )

    wallet_block: dict[str, float] | None = None
    if record.consented(DataStream.WALLET) and record.wallet_transactions:
        txns = sorted(record.wallet_transactions, key=lambda t: t.txn_date)
        balances = np.array(
            [t.closing_balance_inr for t in txns if t.closing_balance_inr is not None],
            dtype=float,
        )
        wallet_block = wallet_features(
            np.array([t.amount_inr for t in txns], dtype=float),
            np.array([1.0 if t.direction == "credit" else -1.0 for t in txns], dtype=float),
            balances,
            months=months,
        )

    location_block: dict[str, float] | None = None
    if record.consented(DataStream.LOCATION) and record.location_spells:
        spells = sorted(record.location_spells, key=lambda s: s.start_date)
        location_block = location_features(
            np.array([s.days for s in spells], dtype=float),
            [s.zone_id for s in spells],
            policy=policy,
        )

    values = assemble(
        recharge=recharge_block,
        utility=utility_block,
        wallet=wallet_block,
        location=location_block,
    )
    return FeatureVector(**values)


def build_feature_frame(rows: list[dict[str, float]]) -> pd.DataFrame:
    """Build the model matrix in canonical column order.

    Raises when a protected attribute has leaked into the feature dictionaries:
    demographics are audit-only and must never reach an estimator.
    """
    frame = pd.DataFrame(rows)
    protected = {"gender", "area", "migrant_status", "age", "religion", "caste"}
    leaked = protected & set(frame.columns)
    if leaked:
        raise ValueError(f"protected attributes must not enter the model matrix: {sorted(leaked)}")
    missing = set(MODEL_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"feature frame is missing columns: {sorted(missing)}")
    return frame.loc[:, list(MODEL_COLUMNS)].astype("float64")


def to_model_matrix(vectors: list[FeatureVector]) -> pd.DataFrame:
    """Convenience wrapper for a list of :class:`FeatureVector`."""
    return build_feature_frame([v.model_dump() for v in vectors])
