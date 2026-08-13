"""The runtime scoring engine.

One object that turns a consented applicant record — or a pre-engineered
feature vector — into the complete assessment: probability of default, score,
risk tier, decision, indicative offer, SHAP explanation, improvement roadmap
and the fairness advisory attached to the applicant's demographic group.

Both the API and the dashboard hold an instance of this class, so the two
surfaces cannot disagree about what an applicant's score is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from creditscore.config import AppConfig
from creditscore.explainability.recommendations import (
    Recommendation,
    adverse_action_reasons,
    generate_recommendations,
)
from creditscore.explainability.shap_engine import LocalExplanation, ShapEngine
from creditscore.features.definitions import MODEL_COLUMNS
from creditscore.features.engineering import engineer_features
from creditscore.logging import get_logger
from creditscore.models.registry import ModelArtifact
from creditscore.schemas import ApplicantRecord, FeatureVector
from creditscore.scoring.policy import Decision, LendingPolicy, PolicyOutcome
from creditscore.scoring.scorecard import Scorecard

log = get_logger(__name__)


@dataclass(slots=True)
class Assessment:
    """Everything the system has to say about one applicant."""

    applicant_id: str
    features: FeatureVector
    outcome: PolicyOutcome
    explanation: LocalExplanation | None
    recommendations: list[Recommendation] = field(default_factory=list)
    adverse_action_reasons: list[str] = field(default_factory=list)
    data_streams_available: list[str] = field(default_factory=list)
    fairness_advisory: str | None = None
    model_kind: str = ""
    model_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "applicant_id": self.applicant_id,
            "features": self.features.model_dump(),
            **self.outcome.to_dict(),
            "explanation": self.explanation.to_dict() if self.explanation else None,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "adverse_action_reasons": list(self.adverse_action_reasons),
            "data_streams_available": list(self.data_streams_available),
            "fairness_advisory": self.fairness_advisory,
            "model": {"kind": self.model_kind, "version": self.model_version},
        }


class ScoringEngine:
    """Stateless-per-request scorer built on a loaded model artefact."""

    def __init__(self, artifact: ModelArtifact, cfg: AppConfig) -> None:
        self.artifact = artifact
        self.cfg = cfg
        self.scorecard = Scorecard.from_config(cfg.scorecard)
        self.policy = LendingPolicy(cfg.policy, self.scorecard, version=cfg.project.version)
        self._shap: ShapEngine | None = None
        self._reference = artifact.feature_reference
        self._fairness_flags = self._build_fairness_flags()

    # -------------------------------------------------------------- loading --

    @classmethod
    def from_path(cls, path: Path | str, cfg: AppConfig) -> ScoringEngine:
        return cls(ModelArtifact.load(Path(path)), cfg)

    @property
    def shap(self) -> ShapEngine | None:
        """Lazily construct the explainer; explanations are optional per call."""
        if self._shap is None and self.artifact.background is not None:
            self._shap = ShapEngine(self.artifact.raw_estimator, self.artifact.background)
        return self._shap

    def _build_fairness_flags(self) -> dict[tuple[str, str], str]:
        """Group-level advisories drawn from the artefact's own audit.

        Raised on **either** failing test. A model whose four-fifths ratio holds
        while its errors land unevenly across groups has still failed the
        applicant in front of the loan officer, and telling them only about
        disparate impact would hide the breach that actually occurred.
        """
        flags: dict[tuple[str, str], str] = {}
        for attribute, payload in (self.artifact.metadata.fairness or {}).items():
            if not isinstance(payload, dict):
                continue
            unprivileged = payload.get("unprivileged")
            if unprivileged is None:
                continue

            breaches: list[str] = []
            di = payload.get("disparate_impact")
            floor = float(payload.get("floor", self.cfg.fairness.disparate_impact_floor))
            if di is not None and np.isfinite(float(di)) and float(di) < floor:
                breaches.append(
                    f"a disparate impact ratio of {float(di):.2f}, below the "
                    f"{floor:.2f} threshold"
                )

            odds = payload.get("equalized_odds_difference")
            tolerance = float(
                payload.get("tolerance", self.cfg.fairness.equalized_odds_tolerance)
            )
            if odds is not None and np.isfinite(float(odds)) and abs(float(odds)) > tolerance:
                breaches.append(
                    f"an equalised-odds difference of {abs(float(odds)):.2f}, above the "
                    f"{tolerance:.2f} tolerance"
                )

            if breaches:
                flags[(attribute, str(unprivileged))] = (
                    f"This applicant belongs to a group ({attribute}={unprivileged}) for which "
                    f"the most recent fairness audit measured {' and '.join(breaches)}. Apply "
                    "additional human review before acting on an unfavourable outcome."
                )
        return flags

    def _advisory_for(self, record: ApplicantRecord | None) -> str | None:
        if record is None or not self._fairness_flags:
            return None
        demographics = record.demographics
        for attribute, value in (
            ("gender", demographics.gender),
            ("area", demographics.area),
            ("migrant_status", demographics.migrant_status),
        ):
            if value is None:
                continue
            message = self._fairness_flags.get((attribute, value.value))
            if message:
                return message
        return None

    # -------------------------------------------------------------- scoring --

    def _frame(self, vectors: list[FeatureVector]) -> pd.DataFrame:
        return (
            pd.DataFrame([v.model_dump() for v in vectors])
            .loc[:, list(MODEL_COLUMNS)]
            .astype("float64")
        )

    def predict_pd(self, features: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default."""
        ordered = features.loc[:, list(MODEL_COLUMNS)].astype("float64")
        return np.asarray(self.artifact.estimator.predict_proba(ordered))[:, 1]

    def assess_features(
        self,
        features: FeatureVector,
        *,
        applicant_id: str,
        monthly_income_inr: float,
        existing_monthly_obligations_inr: float = 0.0,
        explain: bool = True,
        record: ApplicantRecord | None = None,
    ) -> Assessment:
        """Score a pre-engineered feature vector."""
        frame = self._frame([features])
        probability = float(self.predict_pd(frame)[0])

        streams = self._streams_available(features)
        outcome = self.policy.decide(
            probability,
            monthly_income_inr=monthly_income_inr,
            existing_monthly_obligations_inr=existing_monthly_obligations_inr,
            data_sufficient=len(streams) >= 2,
        )

        explanation: LocalExplanation | None = None
        recommendations: list[Recommendation] = []
        reasons: list[str] = []
        if explain and self.shap is not None:
            explanation = self.shap.explain_local(frame)[0]
            if self._reference is not None:
                recommendations = generate_recommendations(
                    frame,
                    explanation,
                    self.artifact.estimator,
                    self.scorecard,
                    self._reference,
                    self.cfg,
                )
            if outcome.decision is not Decision.APPROVE:
                reasons = adverse_action_reasons(explanation)

        return Assessment(
            applicant_id=applicant_id,
            features=features,
            outcome=outcome,
            explanation=explanation,
            recommendations=recommendations,
            adverse_action_reasons=reasons,
            data_streams_available=streams,
            fairness_advisory=self._advisory_for(record),
            model_kind=self.artifact.metadata.model_kind,
            model_version=self.artifact.metadata.created_at,
        )

    def assess_record(
        self,
        record: ApplicantRecord,
        *,
        existing_monthly_obligations_inr: float = 0.0,
        explain: bool = True,
    ) -> Assessment:
        """Engineer features from raw consented events, then score."""
        features = engineer_features(record)
        return self.assess_features(
            features,
            applicant_id=record.applicant_id,
            monthly_income_inr=record.monthly_income_proxy_inr,
            existing_monthly_obligations_inr=existing_monthly_obligations_inr,
            explain=explain,
            record=record,
        )

    def score_batch(self, vectors: list[FeatureVector]) -> pd.DataFrame:
        """Vectorised scoring for a batch, without explanations."""
        frame = self._frame(vectors)
        probability = self.predict_pd(frame)
        scores = self.scorecard.score(probability)
        return pd.DataFrame(
            {
                "probability_of_default": probability,
                "score": scores,
                "risk_tier": [self.policy.tier_for(int(s)) for s in scores],
            }
        )

    # -------------------------------------------------------------- helpers --

    @staticmethod
    def _streams_available(features: FeatureVector) -> list[str]:
        streams = ["recharge", "location"]
        if features.wallet_data_missing < 0.5:
            streams.append("wallet")
        if features.utility_data_missing < 0.5:
            streams.append("utility")
        return sorted(streams)
