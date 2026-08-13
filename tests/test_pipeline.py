"""Data generation, splitting, training and the end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from creditscore.config import AppConfig
from creditscore.data.base import BasePopulation, build_base_population
from creditscore.data.latent import (
    FEATURE_LOADINGS,
    LOADING_ORDER,
    draw_signals,
    nonlinear_risk,
    solve_intercept,
)
from creditscore.data.simulator import sample_wallet_amounts, simulate_applicant_record
from creditscore.data.splits import Dataset, make_splits, resample_training
from creditscore.features.definitions import FEATURE_NAMES, MODEL_COLUMNS
from creditscore.features.engineering import engineer_features
from creditscore.models.registry import ModelArtifact
from creditscore.models.train import select_champion, train_model


class TestLatentStructure:
    def test_every_feature_has_a_loading(self) -> None:
        assert set(FEATURE_LOADINGS) == set(FEATURE_NAMES)
        assert len(LOADING_ORDER) == 14

    def test_signals_have_the_requested_correlation(self) -> None:
        rng = np.random.default_rng(0)
        discipline = rng.normal(0, 1, 60_000)
        snr = 0.6
        signals = draw_signals(rng, discipline, snr)
        for j, name in enumerate(LOADING_ORDER):
            observed = float(np.corrcoef(discipline, signals[:, j])[0, 1])
            assert observed == pytest.approx(snr * FEATURE_LOADINGS[name], abs=0.02), name

    def test_signals_are_standardised(self) -> None:
        rng = np.random.default_rng(1)
        signals = draw_signals(rng, rng.normal(0, 1, 40_000), 0.6)
        assert signals.mean(axis=0) == pytest.approx(np.zeros(14), abs=0.03)
        assert signals.std(axis=0) == pytest.approx(np.ones(14), abs=0.03)

    def test_nonlinear_risk_is_not_linearly_recoverable(self) -> None:
        """If a linear fit explained it, the tree/linear comparison would be empty."""
        rng = np.random.default_rng(2)
        signals = draw_signals(rng, rng.normal(0, 1, 20_000), 0.6)
        target = nonlinear_risk(signals)
        coefficients, *_ = np.linalg.lstsq(
            np.column_stack([signals, np.ones(len(signals))]), target, rcond=None
        )
        residual = target - np.column_stack([signals, np.ones(len(signals))]) @ coefficients
        r_squared = 1.0 - residual.var() / target.var()
        assert r_squared < 0.85

    def test_intercept_solver_hits_the_target_rate(self) -> None:
        rng = np.random.default_rng(3)
        index = rng.normal(0, 1.5, 50_000)
        for target in (0.02, 0.078, 0.30):
            intercept = solve_intercept(index, target)
            realised = float((1 / (1 + np.exp(-(intercept + index)))).mean())
            assert realised == pytest.approx(target, abs=1e-4)

    def test_intercept_solver_rejects_impossible_targets(self) -> None:
        with pytest.raises(ValueError, match="strictly inside"):
            solve_intercept(np.zeros(10), 0.0)


class TestBasePopulation:
    def test_default_rate_matches_the_configuration(
        self, population: BasePopulation, config: AppConfig
    ) -> None:
        assert float(population.default.mean()) == pytest.approx(config.data.default_rate, abs=0.02)

    def test_discipline_predicts_default(self, population: BasePopulation) -> None:
        defaulters = population.discipline[population.default == 1]
        payers = population.discipline[population.default == 0]
        assert defaulters.mean() < payers.mean()

    def test_protected_attributes_do_not_shift_the_base_rate(
        self, population: BasePopulation
    ) -> None:
        """The whole audit rests on this: no group is genuinely riskier."""
        frame = population.to_frame()
        for attribute in ("gender", "area", "migrant_status"):
            rates = frame.groupby(attribute)["default"].mean()
            assert rates.max() - rates.min() < 0.03, attribute

    def test_generation_is_reproducible(self, config: AppConfig) -> None:
        first = build_base_population(config)
        second = build_base_population(config)
        np.testing.assert_array_equal(first.default, second.default)
        np.testing.assert_allclose(first.discipline, second.discipline)


class TestSimulator:
    def test_wallet_amounts_match_the_published_npci_moments(self, config: AppConfig) -> None:
        rng = np.random.default_rng(0)
        amounts, is_p2m = sample_wallet_amounts(rng, 400_000, config)
        overall_mean = float(amounts.mean())
        p2m_under_500 = float((amounts[is_p2m] < 500).mean())
        # NPCI H1-2025: ~INR 1,348 average ticket, ~86% of P2M under INR 500.
        assert overall_mean == pytest.approx(config.simulation.wallet.avg_ticket_inr, rel=0.30)
        assert p2m_under_500 == pytest.approx(
            config.simulation.wallet.p2m_under_500_share, abs=0.06
        )

    def test_analysis_frame_has_the_full_contract(self, analysis_frame: pd.DataFrame) -> None:
        expected = set(MODEL_COLUMNS) | {
            "applicant_id",
            "gender",
            "area",
            "migrant_status",
            "age",
            "monthly_income_inr",
            "default",
        }
        assert expected <= set(analysis_frame.columns)

    def test_features_are_finite_and_within_range(self, analysis_frame: pd.DataFrame) -> None:
        from creditscore.features.definitions import SPEC_BY_NAME

        for name in FEATURE_NAMES:
            column = analysis_frame[name]
            assert np.isfinite(column).all(), name
            assert column.min() >= SPEC_BY_NAME[name].lo - 1e-9, name
            assert column.max() <= SPEC_BY_NAME[name].hi + 1e-9, name

    def test_features_carry_signal_about_the_outcome(self, analysis_frame: pd.DataFrame) -> None:
        correlations = {
            name: abs(float(analysis_frame[name].corr(analysis_frame["default"])))
            for name in FEATURE_NAMES
        }
        assert max(correlations.values()) > 0.05

    def test_disparity_lands_on_availability_not_on_outcome(
        self, analysis_frame: pd.DataFrame
    ) -> None:
        rural = analysis_frame["area"] == "rural"
        # Rural applicants have thinner records...
        assert (
            analysis_frame.loc[rural, "utility_data_missing"].mean()
            > analysis_frame.loc[~rural, "utility_data_missing"].mean()
        )
        # ...but they are not genuinely riskier.
        gap = abs(
            analysis_frame.loc[rural, "default"].mean()
            - analysis_frame.loc[~rural, "default"].mean()
        )
        assert gap < 0.03

    def test_simulated_record_round_trips_through_the_serving_path(self, config: AppConfig) -> None:
        """The batch path and the API path must agree on what a feature means."""
        record = simulate_applicant_record(config, discipline=0.8, seed=3)
        features = engineer_features(record)
        assert features.wallet_data_missing == 0.0
        assert features.utility_data_missing == 0.0
        assert 0.0 <= features.recharge_frequency <= 8.0

    def test_migrant_record_reads_as_stable(self, config: AppConfig) -> None:
        record = simulate_applicant_record(config, migrant_status="seasonal_migrant", seed=11)
        features = engineer_features(record)
        assert features.address_change_count < 1.0
        assert features.primary_zone_dwell_days > 100


class TestSplits:
    def test_folds_are_disjoint_and_complete(
        self, dataset: Dataset, analysis_frame: pd.DataFrame
    ) -> None:
        total = len(dataset.train) + len(dataset.validation) + len(dataset.test)
        assert total == len(analysis_frame)
        indices = [set(f.index) for f in (dataset.train, dataset.validation, dataset.test)]
        assert not indices[0] & indices[1]
        assert not indices[0] & indices[2]
        assert not indices[1] & indices[2]

    def test_stratification_preserves_the_default_rate(self, dataset: Dataset) -> None:
        rates = [f.default_rate for f in (dataset.train, dataset.validation, dataset.test)]
        assert max(rates) - min(rates) < 0.01

    def test_fold_proportions_match_the_configuration(
        self, dataset: Dataset, config: AppConfig, analysis_frame: pd.DataFrame
    ) -> None:
        n = len(analysis_frame)
        assert len(dataset.train) / n == pytest.approx(config.data.splits.train, abs=0.01)
        assert len(dataset.validation) / n == pytest.approx(config.data.splits.validation, abs=0.01)

    def test_feature_matrix_excludes_protected_attributes(self, dataset: Dataset) -> None:
        for fold in (dataset.train, dataset.validation, dataset.test):
            assert list(fold.X.columns) == list(MODEL_COLUMNS)
            assert not {"gender", "area", "migrant_status"} & set(fold.X.columns)

    def test_missing_columns_are_reported(self, config: AppConfig) -> None:
        with pytest.raises(ValueError, match="missing columns"):
            make_splits(pd.DataFrame({"default": [0, 1]}), config)


class TestResampling:
    def test_smote_only_touches_the_training_fold(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        X, y, weights = resample_training(dataset.train.X, dataset.train.y, config)
        assert len(X) >= len(dataset.train.X)
        assert float(y.mean()) > dataset.train.default_rate
        assert weights is None
        # Validation and test are untouched by construction.
        assert len(dataset.validation.X) == len(dataset.validation.y)

    def test_supplied_weights_suppress_resampling(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        """Synthesising rows would fabricate weights for applicants who never existed."""
        supplied = np.ones(len(dataset.train.X))
        X, _y, weights = resample_training(dataset.train.X, dataset.train.y, config, supplied)
        assert len(X) == len(dataset.train.X)
        assert weights is not None


@pytest.mark.slow
class TestTraining:
    def test_each_family_trains_and_beats_chance(self, dataset: Dataset, config: AppConfig) -> None:
        for kind in ("logistic_regression", "random_forest", "xgboost"):
            model = train_model(kind, dataset, config)
            assert model.validation_metrics.roc_auc > 0.55, kind
            assert model.calibrated

    def test_champion_selection_picks_the_best_validation_auc(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        models = {
            kind: train_model(kind, dataset, config) for kind in ("logistic_regression", "xgboost")
        }
        champion = select_champion(models, config)
        assert champion.validation_metrics.roc_auc == max(
            m.validation_metrics.roc_auc for m in models.values()
        )

    def test_explicit_champion_overrides_auto_selection(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        pinned = config.model_copy(
            update={"models": config.models.model_copy(update={"champion": "logistic_regression"})}
        )
        models = {"logistic_regression": train_model("logistic_regression", dataset, pinned)}
        assert select_champion(models, pinned).kind == "logistic_regression"

    def test_unknown_champion_is_an_error(self, dataset: Dataset, config: AppConfig) -> None:
        pinned = config.model_copy(
            update={"models": config.models.model_copy(update={"champion": "neural_net"})}
        )
        with pytest.raises(ValueError, match="was not trained"):
            select_champion({"xgboost": train_model("xgboost", dataset, pinned)}, pinned)

    def test_calibration_actually_calibrates(self, dataset: Dataset, config: AppConfig) -> None:
        """SMOTE inflates raw probabilities; the calibrator must undo that."""
        model = train_model("xgboost", dataset, config)
        raw = model.raw_predict_proba(dataset.test.X).mean()
        calibrated = model.predict_proba(dataset.test.X).mean()
        observed = dataset.test.default_rate
        assert abs(calibrated - observed) < abs(raw - observed)


@pytest.mark.slow
class TestArtifact:
    def test_round_trip_preserves_predictions(
        self, dataset: Dataset, config: AppConfig, tmp_path: Path
    ) -> None:
        from creditscore.models.registry import metadata_from_run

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
                decision_threshold=0.06,
                training_rows=len(dataset.train),
                training_default_rate=dataset.train.default_rate,
                data_source="test",
                metrics={},
                fairness={},
                mitigation={},
            ),
            background=dataset.train.X.head(50),
        )
        path = artifact.save(tmp_path / "champion.joblib")
        assert path.with_suffix(".metadata.json").exists()
        assert path.with_suffix(path.suffix + ".sha256").exists()

        reloaded = ModelArtifact.load(path)
        np.testing.assert_allclose(
            reloaded.estimator.predict_proba(dataset.test.X)[:, 1],
            model.predict_proba(dataset.test.X),
        )

    def test_a_tampered_artefact_is_refused(
        self, dataset: Dataset, config: AppConfig, tmp_path: Path
    ) -> None:
        from creditscore.models.registry import ModelMetadata

        artifact = ModelArtifact(
            estimator=train_model("logistic_regression", dataset, config).estimator,
            raw_estimator=train_model("logistic_regression", dataset, config).raw_estimator,
            metadata=ModelMetadata(model_kind="logistic_regression", display_name="LR"),
        )
        path = artifact.save(tmp_path / "champion.joblib")
        with path.open("ab") as fh:
            fh.write(b"\x00")
        with pytest.raises(RuntimeError, match="digest mismatch"):
            ModelArtifact.load(path)

    def test_a_missing_artefact_names_the_fix(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="creditscore train"):
            ModelArtifact.load(tmp_path / "absent.joblib")

    def test_feature_contract_drift_is_caught(
        self, dataset: Dataset, config: AppConfig, tmp_path: Path
    ) -> None:
        import joblib

        from creditscore.models.registry import ModelMetadata

        model = train_model("logistic_regression", dataset, config)
        metadata = ModelMetadata(model_kind="lr", display_name="LR")
        metadata.feature_names = ["a", "b"]
        path = tmp_path / "stale.joblib"
        joblib.dump(
            {
                "estimator": model.estimator,
                "raw_estimator": model.raw_estimator,
                "metadata": metadata.to_dict(),
                "background": None,
                "feature_reference": None,
            },
            path,
        )
        with pytest.raises(RuntimeError, match="feature contract mismatch"):
            ModelArtifact.load(path, verify=False)


@pytest.mark.slow
class TestChampionSelectionStability:
    """A selection rule that flips on numerical noise deploys a different model
    from identical inputs. Ties are broken toward the simpler family."""

    def test_indistinguishable_models_resolve_to_the_simpler_one(
        self, dataset: Dataset, config: AppConfig
    ) -> None:
        from creditscore.models.train import select_champion

        simple = train_model("logistic_regression", dataset, config)
        complex_ = train_model("xgboost", dataset, config)
        # Force a near-tie by declaring a tolerance wider than the real gap.
        gap = abs(simple.validation_metrics.roc_auc - complex_.validation_metrics.roc_auc)
        tolerant = config.model_copy(
            update={"models": config.models.model_copy(update={"selection_tolerance": gap + 0.01})}
        )
        champion = select_champion({"logistic_regression": simple, "xgboost": complex_}, tolerant)
        assert champion.kind == "logistic_regression"

    def test_a_clear_winner_still_wins(self, dataset: Dataset, config: AppConfig) -> None:
        from creditscore.models.train import select_champion

        strict = config.model_copy(
            update={"models": config.models.model_copy(update={"selection_tolerance": 0.0})}
        )
        models = {
            "logistic_regression": train_model("logistic_regression", dataset, strict),
            "xgboost": train_model("xgboost", dataset, strict),
        }
        champion = select_champion(models, strict)
        assert champion.validation_metrics.roc_auc == max(
            m.validation_metrics.roc_auc for m in models.values()
        )
