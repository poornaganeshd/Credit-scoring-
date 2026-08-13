"""SHAP explanations and the improvement roadmap."""

from __future__ import annotations

import numpy as np
import pytest

from creditscore.config import AppConfig
from creditscore.data.splits import Dataset
from creditscore.explainability.recommendations import (
    ACTION_CATALOGUE,
    adverse_action_reasons,
    generate_recommendations,
)
from creditscore.explainability.shap_engine import (
    ShapEngine,
    build_background,
    build_feature_reference,
)
from creditscore.features.definitions import FEATURE_NAMES, MODEL_COLUMNS
from creditscore.models.train import TrainedModel, train_model
from creditscore.scoring.scorecard import Scorecard


@pytest.fixture(scope="module")
def trained(dataset: Dataset, config: AppConfig) -> TrainedModel:
    return train_model("xgboost", dataset, config)


@pytest.fixture(scope="module")
def engine(trained: TrainedModel, dataset: Dataset, config: AppConfig) -> ShapEngine:
    return ShapEngine(trained.raw_estimator, build_background(dataset.train.X, config))


class TestActionCatalogue:
    def test_every_feature_has_applicant_facing_guidance(self) -> None:
        assert set(ACTION_CATALOGUE) == set(FEATURE_NAMES)

    def test_guidance_is_written_for_a_person_not_a_model(self) -> None:
        for name, action in ACTION_CATALOGUE.items():
            assert len(action) > 60, name
            # No feature identifiers leaking into applicant-facing text.
            assert "_" not in action.replace("UPI", ""), name


@pytest.mark.slow
class TestShapEngine:
    def test_local_explanations_are_additive(self, engine: ShapEngine, dataset: Dataset) -> None:
        """The additivity guarantee is what makes an adverse-action notice defensible."""
        rows = dataset.test.X.head(20)
        raw = np.asarray(engine._explainer.shap_values(rows))
        explanations = engine.explain_local(rows)
        for explanation in explanations:
            total = sum(c.shap_value for c in explanation.contributions)
            assert explanation.margin == pytest.approx(explanation.base_value + total, abs=1e-6)
        assert raw.shape[0] == len(rows)

    def test_one_contribution_per_model_column(self, engine: ShapEngine, dataset: Dataset) -> None:
        explanation = engine.explain_local(dataset.test.X.head(1))[0]
        assert [c.feature for c in explanation.contributions] == list(MODEL_COLUMNS)

    def test_top_filters_by_direction_of_effect(self, engine: ShapEngine, dataset: Dataset) -> None:
        explanation = engine.explain_local(dataset.test.X.head(1))[0]
        assert all(c.shap_value > 0 for c in explanation.top(5, risk_increasing=True))
        assert all(c.shap_value < 0 for c in explanation.top(5, risk_increasing=False))

    def test_top_is_ordered_by_absolute_pull(self, engine: ShapEngine, dataset: Dataset) -> None:
        top = engine.explain_local(dataset.test.X.head(1))[0].top(6)
        magnitudes = [abs(c.shap_value) for c in top]
        assert magnitudes == sorted(magnitudes, reverse=True)

    def test_global_ranking_covers_every_column(self, engine: ShapEngine, dataset: Dataset) -> None:
        importance = engine.explain_global(dataset.test.X, sample=400)
        assert set(importance.mean_abs_shap) == set(MODEL_COLUMNS)
        ranking = importance.ranking()
        assert [v for _, v in ranking] == sorted([v for _, v in ranking], reverse=True)

    def test_global_importance_serialises_with_ranks(
        self, engine: ShapEngine, dataset: Dataset
    ) -> None:
        payload = engine.explain_global(dataset.test.X, sample=300).to_dict()
        assert payload["ranking"][0]["rank"] == 1
        assert "direction_matches_prior" in payload["ranking"][0]

    def test_linear_models_are_explained_through_their_scaler(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        """The pipeline's scaler must be applied before the linear explainer."""
        model = train_model("logistic_regression", dataset, config)
        engine = ShapEngine(model.raw_estimator, build_background(dataset.train.X, config))
        explanation = engine.explain_local(dataset.test.X.head(1))[0]
        assert len(explanation.contributions) == len(MODEL_COLUMNS)
        assert np.isfinite(explanation.margin)


class TestFeatureReference:
    def test_reference_holds_the_expected_percentiles(self, dataset: Dataset) -> None:
        reference = build_feature_reference(dataset.train.X)
        assert set(reference.index) >= {"p10", "p25", "p50", "p75", "p90"}
        assert list(reference.columns) == list(MODEL_COLUMNS)

    def test_percentiles_are_monotone(self, dataset: Dataset) -> None:
        reference = build_feature_reference(dataset.train.X)
        for column in FEATURE_NAMES:
            values = [reference.loc[key, column] for key in ("p10", "p25", "p50", "p75", "p90")]
            assert values == sorted(values), column


@pytest.mark.slow
class TestRecommendations:
    def test_recommendations_report_a_real_modelled_gain(
        self, trained: TrainedModel, engine: ShapEngine, dataset: Dataset, config: AppConfig
    ) -> None:
        scorecard = Scorecard.from_config(config.scorecard)
        reference = build_feature_reference(dataset.train.X)

        # Pick the riskiest applicant, who has the most to gain.
        probabilities = trained.predict_proba(dataset.test.X)
        row = dataset.test.X.iloc[[int(np.argmax(probabilities))]]
        explanation = engine.explain_local(row)[0]

        recommendations = generate_recommendations(
            row, explanation, trained.estimator, scorecard, reference, config
        )
        assert recommendations, "a high-risk applicant should have some route forward"
        for rec in recommendations:
            assert rec.estimated_score_gain > 0
            assert rec.action == ACTION_CATALOGUE[rec.feature]
            assert rec.current_percentile_band

        # Verify the headline claim rather than trusting it.
        best = recommendations[0]
        counterfactual = row.copy()
        counterfactual.loc[counterfactual.index[0], best.feature] = best.target_value
        base = scorecard.score_one(float(trained.estimator.predict_proba(row)[0, 1]))
        moved = scorecard.score_one(float(trained.estimator.predict_proba(counterfactual)[0, 1]))
        assert moved - base == best.estimated_score_gain

    def test_ordered_by_impact_and_capped(
        self, trained: TrainedModel, engine: ShapEngine, dataset: Dataset, config: AppConfig
    ) -> None:
        scorecard = Scorecard.from_config(config.scorecard)
        reference = build_feature_reference(dataset.train.X)
        probabilities = trained.predict_proba(dataset.test.X)
        row = dataset.test.X.iloc[[int(np.argmax(probabilities))]]
        explanation = engine.explain_local(row)[0]
        recs = generate_recommendations(
            row, explanation, trained.estimator, scorecard, reference, config
        )
        gains = [r.estimated_score_gain for r in recs]
        assert gains == sorted(gains, reverse=True)
        assert len(recs) <= config.explainability.max_recommendations

    def test_never_recommends_a_missingness_indicator(
        self, trained: TrainedModel, engine: ShapEngine, dataset: Dataset, config: AppConfig
    ) -> None:
        """ "Have more data" is not an action an applicant can take."""
        scorecard = Scorecard.from_config(config.scorecard)
        reference = build_feature_reference(dataset.train.X)
        for i in range(min(30, len(dataset.test.X))):
            row = dataset.test.X.iloc[[i]]
            recs = generate_recommendations(
                row,
                engine.explain_local(row)[0],
                trained.estimator,
                scorecard,
                reference,
                config,
            )
            assert all(r.feature in FEATURE_NAMES for r in recs)
            assert all("missing" not in r.feature for r in recs)

    def test_rejects_a_multi_row_frame(
        self, trained: TrainedModel, engine: ShapEngine, dataset: Dataset, config: AppConfig
    ) -> None:
        rows = dataset.test.X.head(2)
        with pytest.raises(ValueError, match="one applicant at a time"):
            generate_recommendations(
                rows,
                engine.explain_local(rows)[0],
                trained.estimator,
                Scorecard.from_config(config.scorecard),
                build_feature_reference(dataset.train.X),
                config,
            )


@pytest.mark.slow
class TestAdverseAction:
    def test_reasons_are_ordered_and_human_readable(
        self, engine: ShapEngine, dataset: Dataset
    ) -> None:
        explanation = engine.explain_local(dataset.test.X.head(1))[0]
        reasons = adverse_action_reasons(explanation, k=3)
        assert len(reasons) <= 3
        for reason in reasons:
            assert reason.endswith(".")
            assert "than expected" in reason

    def test_reasons_come_only_from_risk_increasing_features(
        self, engine: ShapEngine, dataset: Dataset
    ) -> None:
        from creditscore.features.definitions import SPEC_BY_NAME

        explanation = engine.explain_local(dataset.test.X.head(1))[0]
        risky = {c.feature for c in explanation.top(4, risk_increasing=True)}
        labels = {SPEC_BY_NAME[f].label for f in risky if f in SPEC_BY_NAME}
        for reason in adverse_action_reasons(explanation, k=4):
            assert any(reason.startswith(label) for label in labels)
