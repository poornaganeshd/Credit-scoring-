"""Evaluation metrics, checked against closed-form cases rather than snapshots."""

from __future__ import annotations

import numpy as np
import pytest

from creditscore.evaluation.metrics import (
    calibration_table,
    compute_metrics,
    decile_lift_table,
    gini_coefficient,
    ks_statistic,
    population_stability_index,
)


@pytest.fixture
def separable() -> tuple[np.ndarray, np.ndarray]:
    """A perfectly rankable problem: every defaulter scores above every payer."""
    y = np.array([0] * 50 + [1] * 50)
    scores = np.concatenate([np.linspace(0.01, 0.40, 50), np.linspace(0.60, 0.99, 50)])
    return y, scores


class TestKS:
    def test_perfect_separation_gives_one(self, separable: tuple[np.ndarray, np.ndarray]) -> None:
        y, scores = separable
        value, threshold = ks_statistic(y, scores)
        assert value == pytest.approx(1.0)
        assert 0.40 < threshold <= 0.60

    def test_random_scores_give_near_zero(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 4000)
        value, _ = ks_statistic(y, rng.random(4000))
        assert value < 0.10

    def test_single_class_is_undefined_not_a_crash(self) -> None:
        value, threshold = ks_statistic(np.zeros(10, dtype=int), np.random.random(10))
        assert value == 0.0
        assert np.isnan(threshold)


class TestGini:
    @pytest.mark.parametrize(
        ("auc", "expected"), [(1.0, 1.0), (0.5, 0.0), (0.81, 0.62), (0.0, -1.0)]
    )
    def test_matches_the_accuracy_ratio_identity(self, auc: float, expected: float) -> None:
        assert gini_coefficient(auc) == pytest.approx(expected)


class TestComputeMetrics:
    def test_confusion_counts_sum_to_the_sample(
        self, separable: tuple[np.ndarray, np.ndarray]
    ) -> None:
        y, scores = separable
        m = compute_metrics(y, scores, threshold=0.5)
        total = m.true_negatives + m.false_positives + m.false_negatives + m.true_positives
        assert total == m.n == len(y)

    def test_perfect_model_at_the_right_threshold(
        self, separable: tuple[np.ndarray, np.ndarray]
    ) -> None:
        y, scores = separable
        m = compute_metrics(y, scores, threshold=0.5)
        assert m.roc_auc == pytest.approx(1.0)
        assert m.precision == pytest.approx(1.0)
        assert m.recall == pytest.approx(1.0)
        assert m.false_positives == 0

    def test_defaults_to_the_ks_optimal_threshold(
        self, separable: tuple[np.ndarray, np.ndarray]
    ) -> None:
        y, scores = separable
        assert compute_metrics(y, scores).threshold == pytest.approx(
            compute_metrics(y, scores).ks_threshold
        )

    def test_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            compute_metrics(np.array([0, 1]), np.array([0.5]))

    def test_rejects_an_empty_sample(self) -> None:
        with pytest.raises(ValueError, match="empty sample"):
            compute_metrics(np.array([]), np.array([]))

    def test_headline_is_the_three_credit_metrics(
        self, separable: tuple[np.ndarray, np.ndarray]
    ) -> None:
        y, scores = separable
        assert set(compute_metrics(y, scores).headline()) == {
            "roc_auc",
            "ks_statistic",
            "gini",
        }


class TestLiftTable:
    def test_bands_partition_the_sample(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.binomial(1, 0.08, 2000)
        rows = decile_lift_table(y, rng.random(2000), bins=10)
        assert len(rows) == 10
        assert sum(r["n"] for r in rows) == 2000

    def test_capture_reaches_everything_by_the_last_band(self) -> None:
        rng = np.random.default_rng(2)
        y = rng.binomial(1, 0.10, 3000)
        rows = decile_lift_table(y, rng.random(3000))
        assert rows[-1]["cumulative_capture"] == pytest.approx(1.0)

    def test_a_good_model_puts_the_defaults_in_the_first_band(
        self, separable: tuple[np.ndarray, np.ndarray]
    ) -> None:
        y, scores = separable
        rows = decile_lift_table(y, scores, bins=10)
        assert rows[0]["lift"] > rows[-1]["lift"]
        assert rows[0]["default_rate"] == pytest.approx(1.0)


class TestCalibration:
    def test_a_calibrated_model_sits_on_the_diagonal(self) -> None:
        rng = np.random.default_rng(3)
        probs = rng.uniform(0.01, 0.5, 20_000)
        y = rng.binomial(1, probs)
        for row in calibration_table(y, probs, bins=10):
            assert abs(row["gap"]) < 0.03

    def test_a_degenerate_distribution_returns_nothing(self) -> None:
        assert calibration_table(np.zeros(10, dtype=int), np.full(10, 0.1)) == []


class TestPSI:
    def test_identical_distributions_score_zero(self) -> None:
        rng = np.random.default_rng(4)
        sample = rng.normal(600, 60, 5000)
        assert population_stability_index(sample, sample) < 1e-6

    def test_a_shifted_distribution_breaches_the_rebuild_threshold(self) -> None:
        rng = np.random.default_rng(5)
        reference = rng.normal(600, 60, 10_000)
        shifted = rng.normal(500, 60, 10_000)
        assert population_stability_index(reference, shifted) > 0.25

    def test_a_mild_shift_lands_in_the_investigate_band(self) -> None:
        rng = np.random.default_rng(6)
        reference = rng.normal(600, 60, 20_000)
        drifted = rng.normal(615, 60, 20_000)
        psi = population_stability_index(reference, drifted)
        assert 0.0 < psi < 0.25
