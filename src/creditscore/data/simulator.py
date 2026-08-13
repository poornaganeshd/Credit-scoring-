"""Behavioural event-stream simulator.

Generates the four consented raw streams — recharge, utility, wallet and
location — for every applicant in a :class:`~creditscore.data.base.BasePopulation`,
then reduces them to the fourteen features using *the same primitives the live
API uses* (:mod:`creditscore.features.engineering`). There is no separate
"fast path" that could drift from the serving path.

Calibration anchors (see docs/data_card.md for citations):

* UPI average ticket size INR 1,348; P2M average INR 627 with ~86% of P2M
  transactions below INR 500 (NPCI, H1 2025).
* Prepaid recharge denominations drawn from published Indian telecom plan
  prices, with a ~28 day modal validity.
* Seasonal migration modelled as a regular cycle over a small zone set, with a
  ~5.5 month leg, matching agricultural and construction labour cycles.

Every stochastic draw derives from ``np.random.SeedSequence``, so a run is
reproducible bit-for-bit regardless of how many worker processes are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from creditscore.config import AppConfig
from creditscore.data.base import BasePopulation
from creditscore.data.latent import LOADING_ORDER, draw_signals
from creditscore.features.engineering import (
    DEFAULT_LOCATION_POLICY,
    LocationStabilityPolicy,
    assemble,
    location_features,
    recharge_features,
    utility_features,
    wallet_features,
)
from creditscore.logging import get_logger
from creditscore.schemas import (
    ApplicantRecord,
    ConsentRecord,
    DataStream,
    Demographics,
    LocationSpell,
    MigrantStatus,
    RechargeEvent,
    UtilityBillEvent,
    WalletTransaction,
)

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _Latents:
    """One applicant's generating parameters."""

    signals: dict[str, float]
    monthly_income_inr: float
    has_wallet: bool
    has_utility: bool
    wallet_activity_multiplier: float
    is_migrant: bool
    observation_days: int
    shared_handset: bool = False


# --------------------------------------------------------------------------- #
# Signal construction
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Availability:
    """How much evidence exists about each applicant.

    This is the *only* channel through which demographics enter the generative
    model. They shape what is *observable*, never the latent discipline and
    never the default probability — so every disparity the audit finds is a
    measurement artefact of the pipeline, which is precisely the kind of proxy
    discrimination the audit exists to catch.
    """

    has_wallet: np.ndarray
    has_utility: np.ndarray
    wallet_activity: np.ndarray
    shared_handset: np.ndarray
    """Applicants whose recharge record describes a shared household connection
    rather than their own behaviour."""


def _availability(
    rng: np.random.Generator, population: BasePopulation, cfg: AppConfig
) -> Availability:
    demo = cfg.simulation.demographics
    n = len(population)
    is_female = population.gender == "female"
    is_rural = population.area == "rural"
    is_migrant = population.migrant_status == MigrantStatus.SEASONAL_MIGRANT.value

    activity = np.ones(n, dtype=float)
    activity[is_female] *= demo.female_wallet_activity_multiplier
    activity[is_rural] *= demo.rural_wallet_activity_multiplier

    # Thinner digital footprints also mean a higher chance of no footprint.
    p_has_wallet = (1.0 - cfg.simulation.wallet.cash_only_share) * np.sqrt(activity)
    has_wallet = rng.random(n) < np.clip(p_has_wallet, 0.02, 0.99)

    p_has_utility = np.full(n, 1.0 - cfg.simulation.utility.no_utility_share)
    p_has_utility[is_rural] *= demo.rural_utility_coverage_multiplier
    p_has_utility[is_migrant] *= demo.migrant_utility_coverage_multiplier
    has_utility = rng.random(n) < np.clip(p_has_utility, 0.02, 0.99)

    # Handset sharing: independent draws per attribute, combined as "at least
    # one applies", so the two groups overlap rather than stacking.
    p_shared = np.zeros(n, dtype=float)
    p_shared[is_female] = demo.female_shared_handset_share
    rural_p = np.where(is_rural, demo.rural_shared_handset_share, 0.0)
    p_shared = 1.0 - (1.0 - p_shared) * (1.0 - rural_p)
    shared_handset = rng.random(n) < p_shared

    return Availability(
        has_wallet=has_wallet,
        has_utility=has_utility,
        wallet_activity=activity,
        shared_handset=shared_handset,
    )


# --------------------------------------------------------------------------- #
# Stream generators
# --------------------------------------------------------------------------- #


def _gamma_gaps(rng: np.random.Generator, mean: float, cv: float, size: int) -> np.ndarray:
    """Inter-event gaps with a prescribed mean and coefficient of variation."""
    cv = float(np.clip(cv, 0.03, 1.6))
    shape = 1.0 / cv**2
    return rng.gamma(shape=shape, scale=mean / shape, size=size)


def generate_recharges(
    rng: np.random.Generator, lat: _Latents, cfg: AppConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Recharge amounts and their day offsets within the observation window."""
    sim = cfg.simulation.recharge
    s = lat.signals

    demo = cfg.simulation.demographics
    mean_gap = float(
        np.clip(sim.base_interval_days * np.exp(-0.22 * s["recharge_frequency"]), 6.0, 95.0)
    )
    cv = float(np.clip(0.42 * np.exp(-0.55 * s["recharge_interval_cv"]), 0.04, 1.6))
    if lat.shared_handset:
        # The visible record belongs to a shared household connection, so it is
        # sparser and more erratic than the applicant's own behaviour. Nothing
        # about their repayment capacity has changed.
        cv = float(np.clip(cv + demo.shared_handset_irregularity, 0.04, 1.6))
        mean_gap = float(
            np.clip(mean_gap / max(demo.shared_handset_frequency_multiplier, 1e-6), 6.0, 130.0)
        )

    offsets: list[float] = []
    t = float(rng.uniform(0.0, mean_gap))
    while t < lat.observation_days:
        offsets.append(t)
        t += float(_gamma_gaps(rng, mean_gap, cv, 1)[0])
    if not offsets:
        return np.array([]), np.array([])

    # Plan choice scales with income and inversely with telecom spend share.
    plans = np.asarray(sim.plan_denominations, dtype=float)
    # Sub-proportional: a low-income applicant does not halve their plan when
    # their income halves, so telecom spend is a larger share of a smaller
    # income. This is why `recharge_to_income_ratio` carries an income gradient.
    affordability = np.log(lat.monthly_income_inr / 12_000.0)
    centre = 0.5 + 0.09 * affordability - 0.18 * s["recharge_to_income_ratio"]
    idx = int(np.clip(centre, 0.02, 0.98) * (plans.size - 1))

    n = len(offsets)
    drift = 0.045 * s["recharge_amount_trend"]
    steps = np.arange(n, dtype=float) - (n - 1) / 2.0
    jitter = rng.normal(0.0, 0.9, n)
    picks = np.clip(np.rint(idx + drift * steps * n / 3.0 + jitter), 0, plans.size - 1).astype(int)
    return plans[picks], np.asarray(offsets, dtype=float)


def generate_utility_bills(
    rng: np.random.Generator, lat: _Latents, cfg: AppConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Days-late (NaN when unpaid), billed amounts, and bill day offsets."""
    sim = cfg.simulation.utility
    s = lat.signals
    n_cycles = max(int(lat.observation_days // sim.billing_cycle_days), 1)

    level = 4.5 - 4.2 * s["avg_days_late"]
    slope = -0.45 * s["payment_trend"]
    centred = np.arange(n_cycles, dtype=float) - (n_cycles - 1) / 2.0
    days_late = level + slope * centred + rng.normal(0.0, 2.6, n_cycles)

    p_miss = 1.0 / (1.0 + np.exp(-(-2.6 - 0.95 * s["missed_payment_count"])))
    missed = rng.random(n_cycles) < p_miss
    days_late = np.where(missed, np.nan, days_late)

    bill_cv = float(np.clip(0.26 * np.exp(-0.5 * s["bill_amount_volatility"]), 0.02, 1.4))
    base = sim.base_bill_inr * (lat.monthly_income_inr / 12_000.0) ** 0.45
    sigma = float(np.sqrt(np.log1p(bill_cv**2)))
    amounts = base * rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=n_cycles)

    offsets = np.arange(n_cycles, dtype=float) * sim.billing_cycle_days
    return days_late, amounts, offsets


def sample_wallet_amounts(
    rng: np.random.Generator, n: int, cfg: AppConfig, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Transaction amounts and a P2M flag, matching the published NPCI mix.

    A two-component mixture within P2M reproduces both published moments at
    once — the INR 627 mean *and* the 86% share below INR 500 — which a single
    log-normal cannot do without an implausible median.
    """
    if n == 0:
        return np.array([]), np.array([], dtype=bool)
    w = cfg.simulation.wallet
    is_p2m = rng.random(n) < w.p2m_share

    small = rng.lognormal(mean=4.50, sigma=0.85, size=n)  # everyday retail
    large = rng.lognormal(mean=7.72, sigma=1.00, size=n)  # bulk merchant
    take_small = rng.random(n) < w.p2m_under_500_share
    p2m_amounts = np.where(take_small, small, large)

    p2p_amounts = rng.lognormal(mean=7.56, sigma=1.10, size=n)  # peer transfers

    amounts = np.where(is_p2m, p2m_amounts, p2p_amounts) * scale
    return np.clip(amounts, 1.0, 1_000_000.0), is_p2m


def generate_wallet(
    rng: np.random.Generator, lat: _Latents, cfg: AppConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Amounts, signed directions and the end-of-day balance path."""
    w = cfg.simulation.wallet
    s = lat.signals
    months = lat.observation_days / 30.0

    rate = w.monthly_txn_count_median * np.exp(0.34 * s["wallet_txn_frequency"])
    rate *= lat.wallet_activity_multiplier
    n_txn = int(rng.poisson(max(rate * months, 0.5)))
    if n_txn < 2:
        return np.array([]), np.array([]), np.array([])

    ticket_scale = float(
        np.exp(0.30 * s["avg_txn_size"]) * (lat.monthly_income_inr / 12_000.0) ** 0.35
    )
    amounts, _ = sample_wallet_amounts(rng, n_txn, cfg, scale=ticket_scale)

    # Target inflow/outflow ratio, realised by scaling the credit leg.
    target_ratio = float(np.clip(np.exp(0.26 * s["inflow_outflow_ratio"]), 0.25, 2.9))
    is_credit = rng.random(n_txn) < 0.42
    if not is_credit.any() or is_credit.all():
        is_credit[: max(n_txn // 3, 1)] = True
        is_credit[max(n_txn // 3, 1) :] = False
    outflow = float(amounts[~is_credit].sum())
    inflow = float(amounts[is_credit].sum())
    if inflow > 0 and outflow > 0:
        amounts[is_credit] *= target_ratio * outflow / inflow

    directions = np.where(is_credit, 1.0, -1.0)

    # Balance path: a buffer that is drawn down and topped up. Volatility is
    # the signal; the floor at zero is what makes an exhausted buffer visible.
    opening = max(lat.monthly_income_inr * 0.12, 200.0)
    path = opening + np.cumsum(amounts * directions)
    target_cv = float(np.clip(0.75 * np.exp(-0.38 * s["balance_volatility"]), 0.05, 2.9))
    centred = path - path.mean()
    scale = target_cv * max(abs(float(path.mean())), opening) / (centred.std(ddof=0) + 1e-9)
    balances = np.clip(path.mean() + centred * scale, 0.0, None)
    return amounts, directions, balances


def generate_location(
    rng: np.random.Generator, lat: _Latents, cfg: AppConfig
) -> tuple[np.ndarray, list[str]]:
    """Spell durations (days) and the zone visited in each spell."""
    loc = cfg.simulation.location
    s = lat.signals
    horizon = lat.observation_days

    if lat.is_migrant:
        # A regular two-zone commute: work season away, then home.
        period = loc.migration_period_days
        home, work = (f"Z{int(z):03d}" for z in rng.choice(loc.n_zones, size=2, replace=False))
        legs: list[float] = []
        zones: list[str] = []
        elapsed = 0.0
        toggle = 0
        # Start part-way through a leg so the window is not artificially aligned.
        first = float(rng.uniform(0.35, 1.0) * period)
        while elapsed < horizon:
            leg = (
                first
                if not legs
                else period * (1.0 + rng.normal(0.0, loc.migration_period_jitter))
            )
            leg = float(np.clip(leg, 25.0, horizon))
            leg = min(leg, horizon - elapsed)
            legs.append(leg)
            zones.append(home if toggle % 2 == 0 else work)
            elapsed += leg
            toggle += 1
        return np.asarray(legs, dtype=float), zones

    lam = float(np.clip(0.30 * np.exp(-0.60 * s["address_change_count"]), 0.01, 4.0))
    n_changes = int(rng.poisson(lam))
    n_changes = min(n_changes, 6)
    if n_changes == 0:
        return np.array([float(horizon)]), [f"Z{int(rng.integers(loc.n_zones)):03d}"]

    cuts = np.sort(rng.uniform(0.05, 0.95, n_changes)) * horizon
    bounds = np.concatenate(([0.0], cuts, [float(horizon)]))
    durations = np.diff(bounds)
    picks = rng.choice(loc.n_zones, size=n_changes + 1, replace=False)
    # A stable primary residence pulls dwell time up even when moves happen.
    dwell_pull = float(np.clip(0.45 + 0.18 * s["primary_zone_dwell_days"], 0.05, 0.95))
    longest = int(durations.argmax())
    durations[longest] = max(durations[longest], dwell_pull * horizon)
    durations = durations / durations.sum() * horizon
    return durations, [f"Z{int(z):03d}" for z in picks]


# --------------------------------------------------------------------------- #
# Per-applicant assembly
# --------------------------------------------------------------------------- #


def _latents_for(
    idx: int,
    population: BasePopulation,
    signals: np.ndarray,
    availability: Availability,
    observation_days: int,
) -> _Latents:
    return _Latents(
        signals={name: float(signals[idx, j]) for j, name in enumerate(LOADING_ORDER)},
        monthly_income_inr=float(population.monthly_income_inr[idx]),
        has_wallet=bool(availability.has_wallet[idx]),
        has_utility=bool(availability.has_utility[idx]),
        wallet_activity_multiplier=float(availability.wallet_activity[idx]),
        is_migrant=bool(population.migrant_status[idx] == MigrantStatus.SEASONAL_MIGRANT.value),
        observation_days=observation_days,
        shared_handset=bool(availability.shared_handset[idx]),
    )


def _features_for(
    rng: np.random.Generator,
    lat: _Latents,
    cfg: AppConfig,
    policy: LocationStabilityPolicy,
) -> dict[str, float]:
    months = lat.observation_days / 30.0

    amounts, offsets = generate_recharges(rng, lat, cfg)
    recharge_block = (
        recharge_features(
            amounts, offsets, months=months, monthly_income_inr=lat.monthly_income_inr
        )
        if amounts.size
        else None
    )

    utility_block = None
    if lat.has_utility:
        days_late, bill_amounts, _ = generate_utility_bills(rng, lat, cfg)
        utility_block = utility_features(days_late, bill_amounts, months=months)

    wallet_block = None
    if lat.has_wallet:
        w_amounts, directions, balances = generate_wallet(rng, lat, cfg)
        if w_amounts.size:
            wallet_block = wallet_features(w_amounts, directions, balances, months=months)

    durations, zones = generate_location(rng, lat, cfg)
    location_block = location_features(durations, zones, policy=policy)

    return assemble(
        recharge=recharge_block,
        utility=utility_block,
        wallet=wallet_block,
        location=location_block,
    )


def _simulate_chunk(
    seed: np.random.SeedSequence,
    start: int,
    stop: int,
    population: BasePopulation,
    signals: np.ndarray,
    availability: Availability,
    cfg: AppConfig,
    observation_days: int,
    policy: LocationStabilityPolicy,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for idx in range(start, stop):
        lat = _latents_for(idx, population, signals, availability, observation_days)
        rows.append(_features_for(rng, lat, cfg, policy))
    return rows


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def simulate_population(
    population: BasePopulation,
    cfg: AppConfig,
    *,
    n_jobs: int = -1,
    policy: LocationStabilityPolicy = DEFAULT_LOCATION_POLICY,
) -> pd.DataFrame:
    """Simulate behavioural streams and return the analysis frame.

    Columns: ``applicant_id``, the fourteen features, the two missingness
    indicators, the audit-only demographics, ``monthly_income_inr`` and the
    ``default`` target.
    """
    n = len(population)
    root = np.random.SeedSequence(cfg.project.random_state + 1)
    setup_rng = np.random.default_rng(root.spawn(1)[0])

    # The signals are drawn once, in `data.base`, because the default outcome is
    # generated from them; re-drawing here would break that correspondence.
    signals = population.signals
    availability = _availability(setup_rng, population, cfg)
    observation_days = int(cfg.data.observation_months * 30)

    n_chunks = max(1, min(64, n // 2000 + 1))
    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    seeds = root.spawn(n_chunks)

    log.info("simulation.start", n=n, chunks=n_chunks, observation_days=observation_days)
    chunks = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_simulate_chunk)(
            seeds[k],
            int(bounds[k]),
            int(bounds[k + 1]),
            population,
            signals,
            availability,
            cfg,
            observation_days,
            policy,
        )
        for k in range(n_chunks)
    )
    rows = [row for chunk in chunks for row in chunk]

    frame = pd.DataFrame(rows)
    frame.insert(0, "applicant_id", population.applicant_id)
    frame["gender"] = population.gender
    frame["area"] = population.area
    frame["migrant_status"] = population.migrant_status
    frame["age"] = population.age
    frame["monthly_income_inr"] = population.monthly_income_inr
    frame["default"] = population.default

    log.info(
        "simulation.done",
        rows=len(frame),
        wallet_missing=round(float(frame["wallet_data_missing"].mean()), 4),
        utility_missing=round(float(frame["utility_data_missing"].mean()), 4),
    )
    return frame


def simulate_applicant_record(
    cfg: AppConfig,
    *,
    discipline: float = 0.0,
    monthly_income_inr: float = 12_000.0,
    gender: str = "female",
    area: str = "rural",
    migrant_status: str = "seasonal_migrant",
    age: int = 34,
    has_wallet: bool = True,
    has_utility: bool = True,
    shared_handset: bool = False,
    seed: int = 0,
    as_of: date | None = None,
) -> ApplicantRecord:
    """Build one fully-populated :class:`ApplicantRecord` with raw events.

    Used by the demo endpoints, the dashboard's sample applicants and the
    consistency tests that assert the batch and serving paths agree.
    """
    rng = np.random.default_rng(seed)
    observation_days = int(cfg.data.observation_months * 30)
    as_of = as_of or date.today()
    window_start = as_of - timedelta(days=observation_days)

    activity = 1.0
    demo_cfg = cfg.simulation.demographics
    if gender == "female":
        activity *= demo_cfg.female_wallet_activity_multiplier
    if area == "rural":
        activity *= demo_cfg.rural_wallet_activity_multiplier

    signal_row = draw_signals(
        rng, np.array([discipline], dtype=float), cfg.simulation.signal_to_noise
    )
    lat = _Latents(
        signals={name: float(signal_row[0, j]) for j, name in enumerate(LOADING_ORDER)},
        monthly_income_inr=monthly_income_inr,
        has_wallet=has_wallet,
        has_utility=has_utility,
        wallet_activity_multiplier=activity,
        is_migrant=migrant_status == MigrantStatus.SEASONAL_MIGRANT.value,
        observation_days=observation_days,
        shared_handset=shared_handset,
    )

    consents = [
        ConsentRecord(
            stream=stream,
            granted=True,
            granted_on=window_start,
            expires_on=as_of + timedelta(days=180),
            reference=f"AA-{stream.value.upper()}-{seed:06d}",
        )
        for stream in DataStream
    ]

    amounts, offsets = generate_recharges(rng, lat, cfg)
    recharges = [
        RechargeEvent(
            event_date=window_start + timedelta(days=int(off)),
            amount_inr=float(amt),
            validity_days=28,
        )
        for amt, off in zip(amounts, offsets, strict=True)
    ]

    bills: list[UtilityBillEvent] = []
    if has_utility:
        days_late, bill_amounts, bill_offsets = generate_utility_bills(rng, lat, cfg)
        for dl, amt, off in zip(days_late, bill_amounts, bill_offsets, strict=True):
            bill_date = window_start + timedelta(days=int(off))
            due = bill_date + timedelta(days=15)
            paid = None if not np.isfinite(dl) else due + timedelta(days=round(float(dl)))
            bills.append(
                UtilityBillEvent(
                    bill_date=bill_date,
                    due_date=due,
                    amount_inr=round(float(amt), 2),
                    paid_on=paid,
                )
            )

    txns: list[WalletTransaction] = []
    if has_wallet:
        w_amounts, directions, balances = generate_wallet(rng, lat, cfg)
        if w_amounts.size:
            days = np.sort(rng.integers(0, observation_days, w_amounts.size))
            for amt, direction, bal, day in zip(w_amounts, directions, balances, days, strict=True):
                txns.append(
                    WalletTransaction(
                        txn_date=window_start + timedelta(days=int(day)),
                        amount_inr=round(float(amt), 2),
                        direction="credit" if direction > 0 else "debit",
                        channel="p2m",
                        closing_balance_inr=round(float(bal), 2),
                    )
                )

    durations, zones = generate_location(rng, lat, cfg)
    spells: list[LocationSpell] = []
    cursor = window_start
    for dur, zone in zip(durations, zones, strict=True):
        end = cursor + timedelta(days=max(int(dur) - 1, 0))
        spells.append(LocationSpell(zone_id=zone, start_date=cursor, end_date=min(end, as_of)))
        cursor = end + timedelta(days=1)
        if cursor > as_of:
            break

    return ApplicantRecord(
        applicant_id=f"DEMO{seed:06d}",
        as_of=as_of,
        observation_months=cfg.data.observation_months,
        monthly_income_proxy_inr=monthly_income_inr,
        consents=consents,
        recharges=recharges,
        utility_bills=bills,
        wallet_transactions=txns,
        location_spells=spells,
        demographics=Demographics(
            gender=gender,  # type: ignore[arg-type]
            area=area,  # type: ignore[arg-type]
            migrant_status=migrant_status,  # type: ignore[arg-type]
            age=age,
        ),
    )
