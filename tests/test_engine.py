"""The runtime scoring engine — the object the API and the dashboard share."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from creditscore.config import AppConfig
from creditscore.data.simulator import simulate_applicant_record
from creditscore.data.splits import Dataset
from creditscore.explainability.shap_engine import build_background, build_feature_reference
from creditscore.features.definitions import MODEL_COLUMNS, neutral_vector
from creditscore.models.registry import ModelArtifact, metadata_from_run
from creditscore.models.train import train_model
from creditscore.schemas import DataStream, FeatureVector
from creditscore.scoring.engine import ScoringEngine
from creditscore.scoring.policy import Decision

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def engine(
    dataset: Dataset, config: AppConfig, tmp_path_factory: pytest.TempPathFactory
) -> ScoringEngine:
    model = train_model("xgboost", dataset, config)
    artifact = ModelArtifact(
        estimator=model.estimator,
        raw_estimator=model.raw_estimator,
        metadata=metadata_from_run(
            config,
            model_kind=model.kind,
            display_name=model.display_name,
            best_params=model.best_params,
            calibrated=model.calibrated,
            decision_threshold=config.policy.approval_max_pd,
            training_rows=len(dataset.train),
            training_default_rate=dataset.train.default_rate,
            data_source="test-fixture",
            metrics={},
            fairness={
                "area": {
                    "disparate_impact": 0.68,
                    "floor": 0.80,
                    "privileged": "urban",
                    "unprivileged": "rural",
                },
                "gender": {
                    "disparate_impact": 0.94,
                    "floor": 0.80,
                    "privileged": "male",
                    "unprivileged": "female",
                },
            },
            mitigation={},
        ),
        background=build_background(dataset.train.X, config),
        feature_reference=build_feature_reference(dataset.train.X),
    )
    path = artifact.save(tmp_path_factory.mktemp("engine") / "champion.joblib")
    return ScoringEngine.from_path(path, config)


@pytest.fixture
def neutral_features() -> FeatureVector:
    return FeatureVector(**neutral_vector(), wallet_data_missing=0.0, utility_data_missing=0.0)


class TestScoring:
    def test_assessment_is_internally_consistent(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        assessment = engine.assess_features(
            neutral_features, applicant_id="A1", monthly_income_inr=15_000.0
        )
        outcome = assessment.outcome
        assert 0 <= outcome.score <= 1000
        assert 0.0 <= outcome.probability_of_default <= 1.0
        # The score must be exactly what the scorecard makes of the probability.
        assert outcome.score == engine.scorecard.score_one(outcome.probability_of_default)
        assert outcome.risk_tier == engine.policy.tier_for(outcome.score)

    def test_lower_risk_applicants_score_higher(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        good = engine.assess_record(simulate_applicant_record(config, discipline=2.0, seed=1))
        poor = engine.assess_record(simulate_applicant_record(config, discipline=-2.0, seed=1))
        assert good.outcome.score > poor.outcome.score
        assert good.outcome.probability_of_default < poor.outcome.probability_of_default

    def test_batch_agrees_with_single_scoring(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        single = engine.assess_features(
            neutral_features, applicant_id="A1", monthly_income_inr=12_000.0, explain=False
        )
        batch = engine.score_batch([neutral_features])
        assert int(batch.iloc[0]["score"]) == single.outcome.score
        assert batch.iloc[0]["probability_of_default"] == pytest.approx(
            single.outcome.probability_of_default
        )

    def test_predict_pd_reorders_columns_defensively(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        import pandas as pd

        ordered = pd.DataFrame([neutral_features.model_dump()])[list(MODEL_COLUMNS)]
        shuffled = ordered[list(reversed(MODEL_COLUMNS))]
        np.testing.assert_allclose(engine.predict_pd(ordered), engine.predict_pd(shuffled))


class TestStreamAvailability:
    def test_all_four_streams_are_reported(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        assessment = engine.assess_features(
            neutral_features, applicant_id="A1", monthly_income_inr=12_000.0, explain=False
        )
        assert assessment.data_streams_available == [
            "location",
            "recharge",
            "utility",
            "wallet",
        ]

    def test_thin_file_is_referred_never_auto_approved(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        thin = neutral_features.model_copy(
            update={"wallet_data_missing": 1.0, "utility_data_missing": 1.0}
        )
        assessment = engine.assess_features(
            thin, applicant_id="THIN", monthly_income_inr=9_000.0, explain=False
        )
        assert assessment.data_streams_available == ["location", "recharge"]
        assert assessment.outcome.decision is not Decision.APPROVE

    def test_missing_streams_do_not_by_themselves_cause_a_decline(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        """The paper's core claim: absence of data is never itself a penalty."""
        full = engine.assess_features(
            neutral_features, applicant_id="FULL", monthly_income_inr=12_000.0, explain=False
        )
        thin = engine.assess_features(
            neutral_features.model_copy(update={"wallet_data_missing": 1.0}),
            applicant_id="THIN",
            monthly_income_inr=12_000.0,
            explain=False,
        )
        # A thin file may be referred rather than approved, but must not be
        # pushed into the decline band by missingness alone.
        assert (
            thin.outcome.decision is not Decision.DECLINE
            or full.outcome.decision is Decision.DECLINE
        )


class TestExplanationsAndRoadmap:
    def test_explanation_is_present_and_additive(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        assessment = engine.assess_record(
            simulate_applicant_record(config, discipline=-1.0, seed=4)
        )
        assert assessment.explanation is not None
        total = sum(c.shap_value for c in assessment.explanation.contributions)
        assert assessment.explanation.margin == pytest.approx(
            assessment.explanation.base_value + total, abs=1e-6
        )

    def test_explanations_can_be_disabled(self, engine: ScoringEngine, config: AppConfig) -> None:
        assessment = engine.assess_record(simulate_applicant_record(config, seed=5), explain=False)
        assert assessment.explanation is None
        assert assessment.recommendations == []

    def test_adverse_reasons_appear_only_on_unfavourable_outcomes(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        for discipline in (-2.5, -1.0, 0.0, 1.5, 2.5):
            assessment = engine.assess_record(
                simulate_applicant_record(config, discipline=discipline, seed=6)
            )
            if assessment.outcome.decision is Decision.APPROVE:
                assert assessment.adverse_action_reasons == []
            else:
                assert assessment.adverse_action_reasons


class TestFairnessAdvisory:
    def test_breached_group_receives_an_advisory(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        record = simulate_applicant_record(config, area="rural", seed=7)
        assessment = engine.assess_record(record, explain=False)
        assert assessment.fairness_advisory is not None
        assert "rural" in assessment.fairness_advisory
        assert "0.68" in assessment.fairness_advisory

    def test_unbreached_group_receives_none(self, engine: ScoringEngine, config: AppConfig) -> None:
        record = simulate_applicant_record(
            config, area="urban", gender="male", migrant_status="settled", seed=8
        )
        assessment = engine.assess_record(record, explain=False)
        assert assessment.fairness_advisory is None

    def test_advisory_is_absent_without_demographics(
        self, engine: ScoringEngine, neutral_features: FeatureVector
    ) -> None:
        assessment = engine.assess_features(
            neutral_features, applicant_id="A1", monthly_income_inr=12_000.0, explain=False
        )
        assert assessment.fairness_advisory is None


class TestConsentAtScoringTime:
    def test_withdrawing_consent_changes_the_features(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        record = simulate_applicant_record(config, seed=9)
        stripped = record.model_copy(
            update={
                "consents": [c for c in record.consents if c.stream is not DataStream.UTILITY],
                "utility_bills": [],
            }
        )
        assert engine.assess_record(record, explain=False).features.utility_data_missing == 0.0
        assert engine.assess_record(stripped, explain=False).features.utility_data_missing == 1.0


class TestSerialisation:
    def test_assessment_serialises_completely(
        self, engine: ScoringEngine, config: AppConfig
    ) -> None:
        payload = engine.assess_record(simulate_applicant_record(config, seed=10)).to_dict()
        expected = {
            "applicant_id",
            "features",
            "score",
            "probability_of_default",
            "risk_tier",
            "decision",
            "offer",
            "reasons",
            "explanation",
            "recommendations",
            "adverse_action_reasons",
            "data_streams_available",
            "fairness_advisory",
            "model",
            "policy_version",
        }
        assert expected <= set(payload)


def test_engine_reports_a_missing_artefact_clearly(config: AppConfig, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="creditscore train"):
        ScoringEngine.from_path(tmp_path / "absent.joblib", config)
