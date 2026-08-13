"""Shared fixtures.

The heavier fixtures (a simulated population, a trained model) are session
scoped: they cost seconds to build and are read-only for every test that uses
them.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from creditscore.config import AppConfig
from creditscore.data.base import BasePopulation, build_base_population
from creditscore.data.simulator import simulate_population
from creditscore.data.splits import Dataset, make_splits
from creditscore.features.definitions import MODEL_COLUMNS
from creditscore.schemas import (
    ApplicantRecord,
    ConsentRecord,
    DataStream,
    Demographics,
    LocationSpell,
    RechargeEvent,
    UtilityBillEvent,
    WalletTransaction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_POPULATION = 3000


@pytest.fixture(scope="session")
def config() -> AppConfig:
    """Test configuration: small, fast, and never touching a real dataset."""
    cfg = AppConfig.load(REPO_ROOT / "conf" / "config.yaml")
    return cfg.model_copy(
        update={
            "data": cfg.data.model_copy(
                update={"n_applicants": SMALL_POPULATION, "gmsc_csv_path": None}
            ),
            "models": cfg.models.model_copy(
                update={
                    "logistic_regression": cfg.models.logistic_regression.model_copy(
                        update={"grid": {"C": [1.0], "solver": ["lbfgs"], "max_iter": [500]}}
                    ),
                    "random_forest": cfg.models.random_forest.model_copy(
                        update={
                            "grid": {
                                "n_estimators": [60],
                                "max_depth": [8],
                                "min_samples_leaf": [20],
                            }
                        }
                    ),
                    "xgboost": cfg.models.xgboost.model_copy(
                        update={
                            "grid": {
                                "n_estimators": [200],
                                "max_depth": [4],
                                "learning_rate": [0.1],
                                "min_child_weight": [10],
                            }
                        }
                    ),
                }
            ),
        }
    )


@pytest.fixture(scope="session")
def population(config: AppConfig) -> BasePopulation:
    return build_base_population(config)


@pytest.fixture(scope="session")
def analysis_frame(population: BasePopulation, config: AppConfig) -> pd.DataFrame:
    return simulate_population(population, config, n_jobs=1)


@pytest.fixture(scope="session")
def dataset(analysis_frame: pd.DataFrame, config: AppConfig) -> Dataset:
    return make_splits(analysis_frame, config)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def feature_row() -> pd.DataFrame:
    """A single neutral-ish applicant in canonical column order."""
    from creditscore.features.definitions import neutral_vector

    values: dict[str, Any] = neutral_vector()
    values["wallet_data_missing"] = 0.0
    values["utility_data_missing"] = 0.0
    return pd.DataFrame([values]).loc[:, list(MODEL_COLUMNS)].astype(float)


@pytest.fixture
def applicant_record() -> ApplicantRecord:
    """A hand-built record with known, checkable feature values.

    Twelve monthly recharges of a rising amount, twelve utility cycles with one
    unpaid, a small wallet history, and a two-zone seasonal migration cycle.
    """
    as_of = date(2025, 12, 31)
    start = as_of - timedelta(days=360)

    consents = [
        ConsentRecord(stream=stream, granted=True, granted_on=start, reference=f"AA-{stream.value}")
        for stream in DataStream
    ]
    recharges = [
        RechargeEvent(event_date=start + timedelta(days=28 * i), amount_inr=199.0 + 10 * i)
        for i in range(12)
    ]
    bills: list[UtilityBillEvent] = []
    for i in range(12):
        bill_date = start + timedelta(days=30 * i)
        due = bill_date + timedelta(days=15)
        bills.append(
            UtilityBillEvent(
                bill_date=bill_date,
                due_date=due,
                amount_inr=700.0 + 25 * (i % 3),
                paid_on=None if i == 4 else due + timedelta(days=max(6 - i // 2, 0)),
            )
        )
    txns = [
        WalletTransaction(
            txn_date=start + timedelta(days=6 * i),
            amount_inr=300.0 + 20 * (i % 5),
            direction="credit" if i % 3 == 0 else "debit",
            closing_balance_inr=2000.0 + 120 * ((i % 7) - 3),
        )
        for i in range(48)
    ]
    spells = [
        LocationSpell(zone_id="Z001", start_date=start, end_date=start + timedelta(days=164)),
        LocationSpell(
            zone_id="Z002",
            start_date=start + timedelta(days=165),
            end_date=start + timedelta(days=329),
        ),
        LocationSpell(zone_id="Z001", start_date=start + timedelta(days=330), end_date=as_of),
    ]
    return ApplicantRecord(
        applicant_id="TEST0001",
        as_of=as_of,
        observation_months=12,
        monthly_income_proxy_inr=14_000.0,
        consents=consents,
        recharges=recharges,
        utility_bills=bills,
        wallet_transactions=txns,
        location_spells=spells,
        demographics=Demographics(
            gender="female", area="rural", migrant_status="seasonal_migrant", age=34
        ),
    )
