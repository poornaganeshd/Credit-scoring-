"""The base applicant population: latent risk, income and demographics.

Two modes, selected automatically:

**Augmentation mode** (preferred)
    When ``data.gmsc_csv_path`` points at a real *Give Me Some Credit* training
    file, the default label and the monthly income come from that file, and a
    latent financial-discipline score is derived from its bureau attributes.
    Only the behavioural streams are then simulated on top. This is the mode
    described in the paper.

**Generative mode** (fallback)
    When no real file is present, the base population is drawn from the
    published GMSC marginals. Everything downstream is identical.

In both modes the causal story is the same and is deliberately explicit: a
single latent ``discipline`` drives *both* the repayment outcome *and* the
observable behavioural signals. Nothing else does. That means the behavioural
features carry real, learnable signal without ever leaking the label, and the
attainable AUC is governed by one interpretable knob,
``simulation.signal_to_noise``.

Protected attributes influence **data availability only** — never the latent
discipline and never the default probability. Any disparity the fairness audit
finds is therefore a genuine measurement artefact of the pipeline, exactly the
kind of proxy discrimination the audit exists to catch, and not a difference in
underlying repayment behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from creditscore.config import AppConfig
from creditscore.data.latent import draw_signals, risk_index, solve_intercept
from creditscore.logging import get_logger
from creditscore.schemas import Area, Gender, MigrantStatus

log = get_logger(__name__)

#: Columns of the Give Me Some Credit training file.
GMSC_TARGET = "SeriousDlqin2yrs"
GMSC_BUREAU_COLUMNS = (
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)

#: Published GMSC marginals used by the generative fallback. Sourced from the
#: dataset description; see docs/data_card.md.
_GMSC_MEDIAN_AGE = 52.0
_GMSC_AGE_SD = 14.8
_GMSC_MEDIAN_MONTHLY_INCOME = 5400.0

#: INR monthly income for the target informal-economy population. The GMSC
#: file is denominated in USD; incomes are rescaled onto an Indian informal
#: -sector distribution because the policy layer sizes loans in INR.
_INR_MEDIAN_MONTHLY_INCOME = 12_000.0
_INR_INCOME_SIGMA = 0.62
_RURAL_INCOME_MULTIPLIER = 0.72


@dataclass(frozen=True, slots=True)
class BasePopulation:
    """Applicant-level latents and outcomes, before behavioural simulation."""

    applicant_id: np.ndarray
    discipline: np.ndarray
    """Latent financial discipline, standardised. Higher is better."""
    signals: np.ndarray
    """``(n, 14)`` per-feature observable signals; see :mod:`creditscore.data.latent`."""
    default: np.ndarray
    """Binary outcome: 1 = serious delinquency within two years."""
    monthly_income_inr: np.ndarray
    gender: np.ndarray
    area: np.ndarray
    migrant_status: np.ndarray
    age: np.ndarray
    source: str
    """``"gmsc"`` in augmentation mode, ``"generative"`` otherwise."""

    def __len__(self) -> int:
        return int(self.applicant_id.size)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "applicant_id": self.applicant_id,
                "discipline": self.discipline,
                "default": self.default,
                "monthly_income_inr": self.monthly_income_inr,
                "gender": self.gender,
                "area": self.area,
                "migrant_status": self.migrant_status,
                "age": self.age,
            }
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _rank_normal(values: np.ndarray) -> np.ndarray:
    """Map values to a standard normal by rank (van der Waerden scores).

    Robust to the heavy tails and sentinel values that GMSC's bureau columns
    are notorious for (``RevolvingUtilizationOfUnsecuredLines`` reaches 50,708;
    the past-due counters use 96 and 98 as codes).
    """
    from scipy.special import ndtri  # local import: scipy ships with sklearn

    n = values.size
    order = values.argsort(kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    return np.asarray(ndtri(ranks / (n + 1.0)), dtype=float)


def _draw_demographics(
    rng: np.random.Generator, n: int, cfg: AppConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    demo = cfg.simulation.demographics
    gender = np.where(
        rng.random(n) < demo.female_share, Gender.FEMALE.value, Gender.MALE.value
    ).astype(object)
    area = np.where(rng.random(n) < demo.rural_share, Area.RURAL.value, Area.URBAN.value).astype(
        object
    )
    # Seasonal migration is overwhelmingly a rural-origin phenomenon.
    migrant_p = np.where(
        area == Area.RURAL.value,
        cfg.simulation.location.seasonal_migrant_share / max(demo.rural_share, 1e-6),
        cfg.simulation.location.seasonal_migrant_share * 0.25,
    )
    migrant = np.where(
        rng.random(n) < np.clip(migrant_p, 0.0, 1.0),
        MigrantStatus.SEASONAL_MIGRANT.value,
        MigrantStatus.SETTLED.value,
    ).astype(object)
    return gender, area, migrant


def _draw_income(rng: np.random.Generator, area: np.ndarray, discipline: np.ndarray) -> np.ndarray:
    """Log-normal income, mildly correlated with discipline."""
    n = area.size
    noise = rng.normal(0.0, 1.0, n)
    # 30% of the log-income variation tracks discipline; the rest is exogenous.
    z = 0.30 * discipline + np.sqrt(1.0 - 0.30**2) * noise
    income = _INR_MEDIAN_MONTHLY_INCOME * np.exp(_INR_INCOME_SIGMA * z)
    income = np.where(area == Area.RURAL.value, income * _RURAL_INCOME_MULTIPLIER, income)
    return np.clip(income, 3_000.0, 500_000.0)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #


def load_gmsc(path: Path) -> pd.DataFrame | None:
    """Read the Give Me Some Credit training file if it is present and valid."""
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame = frame.drop(columns=[c for c in frame.columns if c.startswith("Unnamed")])
    missing = {GMSC_TARGET, *GMSC_BUREAU_COLUMNS} - set(frame.columns)
    if missing:
        log.warning("gmsc.schema_mismatch", path=str(path), missing=sorted(missing))
        return None
    log.info("gmsc.loaded", path=str(path), rows=len(frame))
    return frame


def _discipline_from_bureau(frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Composite latent discipline from the GMSC bureau attributes.

    A weighted sum of rank-normalised delinquency, leverage and depth signals,
    re-standardised. Sentinel codes (96/98) survive this unharmed because the
    transform is rank based.
    """
    delinquency = (
        frame["NumberOfTime30-59DaysPastDueNotWorse"].to_numpy(float)
        + 2.0 * frame["NumberOfTime60-89DaysPastDueNotWorse"].to_numpy(float)
        + 3.0 * frame["NumberOfTimes90DaysLate"].to_numpy(float)
    )
    utilisation = frame["RevolvingUtilizationOfUnsecuredLines"].to_numpy(float)
    debt_ratio = np.nan_to_num(frame["DebtRatio"].to_numpy(float), nan=0.0)
    depth = frame["NumberOfOpenCreditLinesAndLoans"].to_numpy(float)

    composite = (
        -0.50 * _rank_normal(delinquency)
        - 0.25 * _rank_normal(utilisation)
        - 0.15 * _rank_normal(debt_ratio)
        + 0.10 * _rank_normal(depth)
    )
    # A little idiosyncratic noise: bureau attributes are an imperfect readout
    # of the same latent the behavioural signals observe.
    composite = composite + rng.normal(0.0, 0.25, composite.size)
    return (composite - composite.mean()) / (composite.std(ddof=0) + 1e-12)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def build_base_population(cfg: AppConfig, rng: np.random.Generator | None = None) -> BasePopulation:
    """Assemble the base population in whichever mode the data allows."""
    rng = rng or np.random.default_rng(cfg.project.random_state)
    frame = load_gmsc(cfg.data.gmsc_csv_path) if cfg.data.gmsc_csv_path else None

    if frame is not None:
        n = min(len(frame), cfg.data.n_applicants)
        if n < len(frame):
            frame = frame.sample(n=n, random_state=cfg.project.random_state).reset_index(drop=True)
        default = frame[GMSC_TARGET].to_numpy(int)
        discipline = _discipline_from_bureau(frame, rng)
        age = frame["age"].to_numpy(float)
        # The outcome is real and fixed, so the interaction structure in
        # `latent.nonlinear_risk` cannot be injected here: the behavioural
        # signals are conditioned on the bureau-derived latent only. Expect a
        # narrower spread between the linear and tree models in this mode.
        signals = draw_signals(rng, discipline, cfg.simulation.signal_to_noise)
        source = "gmsc"
    else:
        log.info(
            "gmsc.absent.using_generative_base",
            path=str(cfg.data.gmsc_csv_path),
            hint="place the real cs-training.csv there to run in augmentation mode",
        )
        n = cfg.data.n_applicants
        discipline = rng.normal(0.0, 1.0, n)
        age = np.clip(rng.normal(_GMSC_MEDIAN_AGE, _GMSC_AGE_SD, n), 18.0, 100.0)
        signals = draw_signals(rng, discipline, cfg.simulation.signal_to_noise)
        index = risk_index(discipline, signals, age)
        intercept = solve_intercept(index, cfg.data.default_rate)
        probability = 1.0 / (1.0 + np.exp(-(intercept + index)))
        default = (rng.random(n) < probability).astype(int)
        source = "generative"

    gender, area, migrant = _draw_demographics(rng, n, cfg)
    income = _draw_income(rng, area, discipline)
    applicant_id = np.array([f"APP{idx:08d}" for idx in range(n)], dtype=object)

    population = BasePopulation(
        applicant_id=applicant_id,
        discipline=discipline,
        signals=signals,
        default=default,
        monthly_income_inr=income,
        gender=gender,
        area=area,
        migrant_status=migrant,
        age=age,
        source=source,
    )
    log.info(
        "population.built",
        source=source,
        n=len(population),
        default_rate=round(float(default.mean()), 5),
        rural_share=round(float((area == Area.RURAL.value).mean()), 4),
        migrant_share=round(float((migrant == MigrantStatus.SEASONAL_MIGRANT.value).mean()), 4),
    )
    return population
