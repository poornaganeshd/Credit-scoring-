"""Domain schemas.

These types describe the *consented raw data* an applicant supplies, before any
feature engineering. They are the boundary contract shared by the simulator,
the feature engineer, the API and the dashboard.

Consent is modelled explicitly and per data type: the report's architecture
(§3.1) requires that a stream is only ingested when the applicant has granted
consent for that specific stream, which is also what the RBI Account Aggregator
framework mandates.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from creditscore.features.definitions import FEATURE_NAMES, MISSING_INDICATORS

NonNegFloat = Annotated[float, Field(ge=0)]


class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"


class Area(str, Enum):
    RURAL = "rural"
    URBAN = "urban"


class MigrantStatus(str, Enum):
    SETTLED = "settled"
    SEASONAL_MIGRANT = "seasonal_migrant"


class DataStream(str, Enum):
    RECHARGE = "recharge"
    UTILITY = "utility"
    WALLET = "wallet"
    LOCATION = "location"


# --------------------------------------------------------------------------- #
# Consent
# --------------------------------------------------------------------------- #


class ConsentRecord(BaseModel):
    """Per-stream consent artefact.

    ``reference`` carries the Account Aggregator consent handle (or the
    equivalent BBPS / telecom consent id) so a decision can be tied back to the
    artefact that authorised the data pull.
    """

    model_config = ConfigDict(extra="forbid")

    stream: DataStream
    granted: bool
    granted_on: date | None = None
    expires_on: date | None = None
    purpose: str = "credit_assessment"
    reference: str | None = None

    @model_validator(mode="after")
    def _granted_needs_date(self) -> ConsentRecord:
        if self.granted and self.granted_on is None:
            raise ValueError("granted consent must carry granted_on")
        if self.granted_on and self.expires_on and self.expires_on < self.granted_on:
            raise ValueError("expires_on precedes granted_on")
        return self

    def is_valid_on(self, as_of: date) -> bool:
        if not self.granted or self.granted_on is None:
            return False
        if as_of < self.granted_on:
            return False
        return not (self.expires_on and as_of > self.expires_on)


# --------------------------------------------------------------------------- #
# Raw events
# --------------------------------------------------------------------------- #


class RechargeEvent(BaseModel):
    """One prepaid mobile recharge."""

    model_config = ConfigDict(extra="forbid")

    event_date: date
    amount_inr: float = Field(gt=0, le=10_000)
    validity_days: int | None = Field(default=None, gt=0, le=400)


class UtilityBillEvent(BaseModel):
    """One utility billing cycle (electricity, water, gas, broadband).

    ``paid_on`` is ``None`` when the cycle closed unpaid, which is what
    :func:`creditscore.features.engineering.engineer_features` counts as a
    missed payment. It is distinct from the stream being absent entirely.
    """

    model_config = ConfigDict(extra="forbid")

    bill_date: date
    due_date: date
    amount_inr: float = Field(gt=0, le=200_000)
    paid_on: date | None = None
    utility_type: Literal["electricity", "water", "gas", "broadband", "other"] = "electricity"

    @model_validator(mode="after")
    def _dates_ordered(self) -> UtilityBillEvent:
        if self.due_date < self.bill_date:
            raise ValueError("due_date precedes bill_date")
        return self

    @property
    def days_late(self) -> float | None:
        if self.paid_on is None:
            return None
        return float((self.paid_on - self.due_date).days)


class WalletTransaction(BaseModel):
    """One UPI / prepaid-wallet transaction."""

    model_config = ConfigDict(extra="forbid")

    txn_date: date
    amount_inr: float = Field(gt=0, le=1_000_000)
    direction: Literal["credit", "debit"]
    channel: Literal["p2p", "p2m", "bill", "other"] = "p2m"
    closing_balance_inr: float | None = Field(default=None, ge=0)


class LocationSpell(BaseModel):
    """A continuous stay in one district-level zone.

    Zones are coarse administrative areas, never coordinates (report §3.1).
    """

    model_config = ConfigDict(extra="forbid")

    zone_id: str
    start_date: date
    end_date: date

    @model_validator(mode="after")
    def _ordered(self) -> LocationSpell:
        if self.end_date < self.start_date:
            raise ValueError("end_date precedes start_date")
        return self

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1


# --------------------------------------------------------------------------- #
# Applicant
# --------------------------------------------------------------------------- #


class Demographics(BaseModel):
    """Protected attributes.

    Collected *for auditing only*. They are never members of the model matrix;
    :func:`creditscore.features.engineering.build_feature_frame` enforces this.
    """

    model_config = ConfigDict(extra="forbid")

    gender: Gender | None = None
    area: Area | None = None
    migrant_status: MigrantStatus | None = None
    age: int | None = Field(default=None, ge=18, le=100)


class ApplicantRecord(BaseModel):
    """A complete, consent-bounded applicant submission."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str = Field(min_length=1, max_length=64)
    as_of: date
    observation_months: int = Field(default=12, ge=3, le=36)
    monthly_income_proxy_inr: float = Field(gt=0, le=10_000_000)

    consents: list[ConsentRecord] = Field(default_factory=list)
    recharges: list[RechargeEvent] = Field(default_factory=list)
    utility_bills: list[UtilityBillEvent] = Field(default_factory=list)
    wallet_transactions: list[WalletTransaction] = Field(default_factory=list)
    location_spells: list[LocationSpell] = Field(default_factory=list)

    demographics: Demographics = Field(default_factory=Demographics)

    def consented(self, stream: DataStream) -> bool:
        """True when a valid consent exists for ``stream`` as of ``as_of``."""
        return any(c.stream is stream and c.is_valid_on(self.as_of) for c in self.consents)

    @model_validator(mode="after")
    def _no_data_without_consent(self) -> ApplicantRecord:
        """Refuse to accept data for a stream that was not consented.

        Failing closed here means an un-consented stream can never reach the
        feature engineer, regardless of what an upstream caller sends.
        """
        populated = {
            DataStream.RECHARGE: bool(self.recharges),
            DataStream.UTILITY: bool(self.utility_bills),
            DataStream.WALLET: bool(self.wallet_transactions),
            DataStream.LOCATION: bool(self.location_spells),
        }
        offenders = [s.value for s, has in populated.items() if has and not self.consented(s)]
        if offenders:
            raise ValueError(
                "data supplied for stream(s) without valid consent: " + ", ".join(sorted(offenders))
            )
        return self


class FeatureVector(BaseModel):
    """The engineered fourteen features plus missingness indicators."""

    model_config = ConfigDict(extra="forbid")

    recharge_frequency: float
    recharge_interval_cv: float
    recharge_amount_trend: float
    recharge_to_income_ratio: float
    avg_days_late: float
    missed_payment_count: float
    payment_trend: float
    bill_amount_volatility: float
    wallet_txn_frequency: float
    avg_txn_size: float
    inflow_outflow_ratio: float
    balance_volatility: float
    address_change_count: float
    primary_zone_dwell_days: float
    wallet_data_missing: float = 0.0
    utility_data_missing: float = 0.0

    def as_ordered_list(self) -> list[float]:
        """Values in canonical model-matrix order."""
        return [getattr(self, name) for name in (*FEATURE_NAMES, *MISSING_INDICATORS)]


# Fail fast at import time if the schema and the feature contract drift apart.
_declared = set(FeatureVector.model_fields)
_expected = set(FEATURE_NAMES) | set(MISSING_INDICATORS)
if _declared != _expected:  # pragma: no cover - guards a developer mistake
    raise RuntimeError(
        "FeatureVector is out of sync with features.definitions: "
        f"missing={sorted(_expected - _declared)} extra={sorted(_declared - _expected)}"
    )
