"""HTTP routes.

Versioned under ``/v1``. Everything that issues a credit decision goes through
:class:`~creditscore.scoring.engine.ScoringEngine`, records an audit entry and
increments the decision counters, so no endpoint can quietly decide something
that is not observable and not journalled.
"""

from __future__ import annotations

from typing import Any, cast

from fastapi import APIRouter, HTTPException, Request, status

from creditscore.features.definitions import FEATURE_SPECS
from creditscore.logging import get_logger
from creditscore.scoring.engine import Assessment, ScoringEngine
from creditscore.service.dependencies import AuthDep, EngineDep, StateDep
from creditscore.service.middleware import metrics_response, observe_decision
from creditscore.service.schemas import (
    AssessmentResponse,
    BatchScoreItem,
    BatchScoreRequest,
    BatchScoreResponse,
    FeatureSpecOut,
    HealthResponse,
    ModelInfoResponse,
    ScoreFromFeaturesRequest,
    ScoreFromRecordRequest,
)

log = get_logger(__name__)

router = APIRouter()
v1 = APIRouter(prefix="/v1", tags=["scoring"])


# --------------------------------------------------------------------------- #
# Operational
# --------------------------------------------------------------------------- #


@router.get("/health", response_model=HealthResponse, tags=["operations"])
def health(state: StateDep) -> HealthResponse:
    """Liveness. Reports ``degraded`` when no model artefact could be loaded."""
    return HealthResponse(
        status="ok" if state.model_loaded else "degraded",
        version=state.config.project.version,
        model_loaded=state.model_loaded,
    )


@router.get("/ready", tags=["operations"])
def ready(state: StateDep) -> dict[str, Any]:
    """Readiness. Fails while no model is loaded so a load balancer holds traffic."""
    if not state.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=state.load_error or "model not loaded",
        )
    return {"status": "ready"}


@router.get("/metrics", tags=["operations"], include_in_schema=False)
def metrics() -> Any:
    return metrics_response()


# --------------------------------------------------------------------------- #
# Model introspection
# --------------------------------------------------------------------------- #


@v1.get("/model", response_model=ModelInfoResponse)
def model_info(engine: EngineDep, _: AuthDep = None) -> ModelInfoResponse:
    """What is deployed, and how it performed when it was built."""
    meta = engine.artifact.metadata
    return ModelInfoResponse(
        model_kind=meta.model_kind,
        display_name=meta.display_name,
        created_at=meta.created_at,
        project_version=meta.project_version,
        config_fingerprint=meta.config_fingerprint,
        git_commit=meta.git_commit,
        calibrated=meta.calibrated,
        decision_threshold=meta.decision_threshold,
        training_rows=meta.training_rows,
        training_default_rate=meta.training_default_rate,
        data_source=meta.data_source,
        feature_names=list(meta.feature_names),
        metrics=meta.metrics,
        fairness=meta.fairness,
        mitigation=meta.mitigation,
        package_versions=meta.package_versions,
        notes=meta.notes,
    )


@v1.get("/features", response_model=list[FeatureSpecOut])
def feature_catalogue(_: AuthDep = None) -> list[FeatureSpecOut]:
    """The feature contract: what each input means and its expected range."""
    return [
        FeatureSpecOut(
            name=spec.name,
            label=spec.label,
            group=spec.group.value,
            direction=spec.direction.value,
            unit=spec.unit,
            description=spec.description,
            lo=spec.lo,
            hi=spec.hi,
            neutral=spec.neutral,
        )
        for spec in FEATURE_SPECS
    ]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _respond(
    assessment: Assessment,
    engine: ScoringEngine,
    state: StateDep,
    request_id: str | None,
) -> AssessmentResponse:
    """Journal the decision, record metrics, and shape the response."""
    outcome = assessment.outcome
    meta = engine.artifact.metadata

    state.audit.record(
        applicant_id=assessment.applicant_id,
        request_id=request_id,
        features=assessment.features.model_dump(),
        score=outcome.score,
        probability_of_default=outcome.probability_of_default,
        risk_tier=outcome.risk_tier,
        decision=outcome.decision.value,
        reasons=[*outcome.reasons, *assessment.adverse_action_reasons],
        model_kind=meta.model_kind,
        model_created_at=meta.created_at,
        config_fingerprint=meta.config_fingerprint,
        policy_version=outcome.policy_version,
    )
    observe_decision(outcome.decision.value, outcome.risk_tier, outcome.score)

    payload = assessment.to_dict()
    payload["request_id"] = request_id
    return AssessmentResponse.model_validate(payload)


@v1.post("/score", response_model=AssessmentResponse)
def score_features(
    payload: ScoreFromFeaturesRequest,
    request: Request,
    engine: EngineDep,
    state: StateDep,
    _: AuthDep = None,
) -> AssessmentResponse:
    """Score a pre-engineered feature vector."""
    assessment = engine.assess_features(
        payload.features,
        applicant_id=payload.applicant_id,
        monthly_income_inr=payload.monthly_income_inr,
        existing_monthly_obligations_inr=payload.existing_monthly_obligations_inr,
        explain=payload.explain,
    )
    return _respond(assessment, engine, state, getattr(request.state, "request_id", None))


@v1.post("/score/record", response_model=AssessmentResponse)
def score_record(
    payload: ScoreFromRecordRequest,
    request: Request,
    engine: EngineDep,
    state: StateDep,
    _: AuthDep = None,
) -> AssessmentResponse:
    """Engineer features from raw consented events, then score.

    Rejects any stream supplied without a valid consent artefact — the
    validation lives on :class:`~creditscore.schemas.ApplicantRecord`, so the
    refusal happens before the data can reach the feature engineer.
    """
    assessment = engine.assess_record(
        payload.record,
        existing_monthly_obligations_inr=payload.existing_monthly_obligations_inr,
        explain=payload.explain,
    )
    return _respond(assessment, engine, state, getattr(request.state, "request_id", None))


@v1.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(
    payload: BatchScoreRequest,
    request: Request,
    engine: EngineDep,
    state: StateDep,
    _: AuthDep = None,
) -> BatchScoreResponse:
    """Score many applicants. Returns score and tier only, without explanations."""
    limit = state.config.service.max_batch_size
    if len(payload.items) > limit:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"batch of {len(payload.items)} exceeds the limit of {limit}",
        )

    scored = engine.score_batch([item.features for item in payload.items])
    items = [
        BatchScoreItem(
            applicant_id=item.applicant_id,
            score=int(cast(int, row.score)),
            probability_of_default=float(cast(float, row.probability_of_default)),
            risk_tier=str(row.risk_tier),
        )
        for item, row in zip(payload.items, scored.itertuples(index=False), strict=True)
    ]
    for entry in items:
        observe_decision("BATCH", entry.risk_tier, entry.score)

    return BatchScoreResponse(
        count=len(items),
        items=items,
        request_id=getattr(request.state, "request_id", None),
    )


router.include_router(v1)
