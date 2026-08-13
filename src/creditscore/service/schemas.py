"""Request and response models for the HTTP API.

Kept separate from :mod:`creditscore.schemas` (the domain layer) so the wire
format can evolve — added fields, deprecations, versioned paths — without
touching the feature contract the models were trained against.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from creditscore.schemas import ApplicantRecord, FeatureVector


class ScoreFromFeaturesRequest(BaseModel):
    """Score a pre-engineered feature vector."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str = Field(min_length=1, max_length=64)
    features: FeatureVector
    monthly_income_inr: float = Field(gt=0, le=10_000_000)
    existing_monthly_obligations_inr: float = Field(default=0.0, ge=0)
    explain: bool = True


class ScoreFromRecordRequest(BaseModel):
    """Score raw consented events; the service engineers the features."""

    model_config = ConfigDict(extra="forbid")

    record: ApplicantRecord
    existing_monthly_obligations_inr: float = Field(default=0.0, ge=0)
    explain: bool = True


class BatchScoreRequest(BaseModel):
    """Score many feature vectors at once. No explanations, for throughput."""

    model_config = ConfigDict(extra="forbid")

    items: list[ScoreFromFeaturesRequest] = Field(min_length=1)


class ContributionOut(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: str
    effect: Literal["reduces_risk", "increases_risk"]


class ExplanationOut(BaseModel):
    base_value: float
    margin: float
    contributions: list[ContributionOut]


class RecommendationOut(BaseModel):
    feature: str
    label: str
    action: str
    current_value: float
    target_value: float
    current_percentile_band: str
    estimated_score_gain: int
    shap_contribution: float


class OfferOut(BaseModel):
    eligible_amount_inr: float
    tenure_months: int
    indicative_annual_rate: float
    estimated_emi_inr: float
    foir_after_offer: float
    binding_constraint: str


class ModelRef(BaseModel):
    kind: str
    version: str


class AssessmentResponse(BaseModel):
    """The complete assessment returned for one applicant."""

    model_config = ConfigDict(extra="forbid")

    applicant_id: str
    score: int = Field(ge=0, le=1000)
    probability_of_default: float = Field(ge=0.0, le=1.0)
    risk_tier: str
    decision: Literal["APPROVE", "REFER", "DECLINE"]
    offer: OfferOut | None
    reasons: list[str]
    adverse_action_reasons: list[str]
    recommendations: list[RecommendationOut]
    explanation: ExplanationOut | None
    features: dict[str, float]
    data_streams_available: list[str]
    fairness_advisory: str | None
    policy_version: str
    model: ModelRef
    request_id: str | None = None


class BatchScoreItem(BaseModel):
    applicant_id: str
    score: int
    probability_of_default: float
    risk_tier: str


class BatchScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    items: list[BatchScoreItem]
    request_id: str | None = None


class ModelInfoResponse(BaseModel):
    """What is currently deployed, and how it performed when it was built."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_kind: str
    display_name: str
    created_at: str
    project_version: str
    config_fingerprint: str
    git_commit: str | None
    calibrated: bool
    decision_threshold: float
    training_rows: int
    training_default_rate: float
    data_source: str
    feature_names: list[str]
    metrics: dict[str, Any]
    fairness: dict[str, Any]
    mitigation: dict[str, Any]
    package_versions: dict[str, str]
    notes: str


class FeatureSpecOut(BaseModel):
    name: str
    label: str
    group: str
    direction: str
    unit: str
    description: str
    lo: float
    hi: float
    neutral: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
