"""Fairness metrics and reweighing mitigation.

The favourable outcome is *approval*, which is a **negative** prediction in the
default-detection framing. Getting that inversion wrong silently flips every
number in the audit, so it is pinned down explicitly here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditscore.config import FairnessConfig, ProtectedAttributeConfig
from creditscore.fairness.metrics import audit_all, audit_attribute, breaching_attributes
from creditscore.fairness.mitigation import (
    ProxyNeutralizer,
    compute_reweighing,
    proxy_associations,
    select_proxy_features,
    verify_independence,
)


@pytest.fixture
def fairness_config() -> FairnessConfig:
    return FairnessConfig(
        attributes={
            "gender": ProtectedAttributeConfig(privileged="male", unprivileged="female"),
            "area": ProtectedAttributeConfig(privileged="urban", unprivileged="rural"),
        }
    )


def _biased_population(
    n: int = 4000, penalty: float = 0.18, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """A population where the unprivileged group is scored worse than it is.

    Both groups share the same true default rate; the model simply adds a
    constant to the unprivileged group's predicted risk. That is disparate
    impact with no underlying difference in behaviour — the exact condition the
    audit must detect.
    """
    rng = np.random.default_rng(seed)
    female = rng.random(n) < 0.5
    rural = rng.random(n) < 0.6
    true_risk = rng.uniform(0.01, 0.35, n)
    y = rng.binomial(1, true_risk)
    scores = np.clip(true_risk + np.where(female | rural, penalty, 0.0), 0.0, 1.0)
    attributes = pd.DataFrame(
        {
            "gender": np.where(female, "female", "male"),
            "area": np.where(rural, "rural", "urban"),
        }
    )
    return y, scores, attributes


class TestAuditDirection:
    def test_approval_means_predicted_risk_below_the_threshold(self) -> None:
        y = np.array([0, 0, 1, 1])
        # Two low scores (approved) and two high (declined), one group each.
        scores = np.array([0.01, 0.90, 0.02, 0.95])
        groups = pd.Series(["male", "male", "female", "female"])
        result = audit_attribute(
            y,
            scores,
            groups,
            attribute="gender",
            privileged="male",
            unprivileged="female",
            threshold=0.5,
        )
        assert result.groups["male"].approval_rate == pytest.approx(0.5)
        assert result.groups["female"].approval_rate == pytest.approx(0.5)
        assert result.disparate_impact == pytest.approx(1.0)

    def test_an_unbiased_model_scores_near_parity(self) -> None:
        rng = np.random.default_rng(11)
        n = 6000
        scores = rng.uniform(0, 0.4, n)
        y = rng.binomial(1, scores)
        groups = pd.Series(rng.choice(["male", "female"], n))
        result = audit_attribute(
            y,
            scores,
            groups,
            attribute="gender",
            privileged="male",
            unprivileged="female",
            threshold=0.2,
        )
        assert result.disparate_impact == pytest.approx(1.0, abs=0.06)
        assert result.passes_disparate_impact

    def test_a_penalised_group_breaches_the_eighty_percent_rule(self) -> None:
        y, scores, attributes = _biased_population(penalty=0.25)
        result = audit_attribute(
            y,
            scores,
            attributes["gender"],
            attribute="gender",
            privileged="male",
            unprivileged="female",
            threshold=0.20,
        )
        assert result.disparate_impact < 0.80
        assert not result.passes_disparate_impact
        assert result.statistical_parity_difference < 0


class TestAuditMechanics:
    def test_empty_group_is_an_error_not_a_nan(self) -> None:
        with pytest.raises(ValueError, match="empty group"):
            audit_attribute(
                np.array([0, 1]),
                np.array([0.1, 0.9]),
                pd.Series(["male", "male"]),
                attribute="gender",
                privileged="male",
                unprivileged="female",
                threshold=0.5,
            )

    def test_audit_all_covers_every_configured_dimension(
        self, fairness_config: FairnessConfig
    ) -> None:
        y, scores, attributes = _biased_population()
        results = audit_all(y, scores, attributes, fairness_config, threshold=0.20)
        assert set(results) == {"gender", "area"}

    def test_absent_attribute_is_skipped_rather_than_fatal(
        self, fairness_config: FairnessConfig
    ) -> None:
        y, scores, attributes = _biased_population()
        results = audit_all(
            y, scores, attributes.drop(columns=["area"]), fairness_config, threshold=0.20
        )
        assert set(results) == {"gender"}

    def test_breaching_attributes_lists_only_failures(
        self, fairness_config: FairnessConfig
    ) -> None:
        y, scores, attributes = _biased_population(penalty=0.25)
        results = audit_all(y, scores, attributes, fairness_config, threshold=0.20)
        assert breaching_attributes(results) == sorted(
            name for name, r in results.items() if r.disparate_impact < 0.80
        )

    def test_result_serialises_with_its_verdicts(self, fairness_config: FairnessConfig) -> None:
        y, scores, attributes = _biased_population()
        payload = audit_all(y, scores, attributes, fairness_config, threshold=0.2)[
            "gender"
        ].to_dict()
        assert {"disparate_impact", "passes", "groups", "floor"} <= set(payload)
        assert set(payload["groups"]) == {"male", "female"}


class TestReweighing:
    def test_weights_make_group_and_outcome_independent(self) -> None:
        y, _, attributes = _biased_population(seed=3)
        # Induce a genuine base-rate difference so the weights have work to do.
        rng = np.random.default_rng(3)
        rural = attributes["area"].to_numpy() == "rural"
        y = np.where(rural & (rng.random(y.size) < 0.10), 1, y)

        result = compute_reweighing(y, attributes, ["area"])
        weighted = verify_independence(y, attributes, ("area",), result.weights)
        assert max(weighted.values()) - min(weighted.values()) < 1e-9

    def test_weights_are_normalised_to_mean_one(self) -> None:
        y, _, attributes = _biased_population(seed=4)
        result = compute_reweighing(y, attributes, ["gender", "area"])
        assert result.weights.mean() == pytest.approx(1.0)
        assert (result.weights > 0).all()

    def test_joint_reweighing_covers_the_intersection(self) -> None:
        """A rural woman sits in both breached groups; margins alone under-correct."""
        y, _, attributes = _biased_population(seed=5)
        result = compute_reweighing(y, attributes, ["gender", "area"])
        # 2 genders x 2 areas x 2 outcomes.
        assert len(result.cell_weights) == 8

    def test_effective_sample_size_stays_reasonable(self) -> None:
        y, _, attributes = _biased_population(seed=6)
        result = compute_reweighing(y, attributes, ["gender", "area"])
        stats = result.describe()
        assert stats["effective_sample_size"] > 0.5 * y.size

    def test_unknown_attribute_is_rejected(self) -> None:
        y, _, attributes = _biased_population()
        with pytest.raises(ValueError, match="not found"):
            compute_reweighing(y, attributes, ["caste"])

    def test_empty_attribute_list_is_rejected(self) -> None:
        y, _, attributes = _biased_population()
        with pytest.raises(ValueError, match="at least one"):
            compute_reweighing(y, attributes, [])

    def test_misaligned_inputs_are_rejected(self) -> None:
        y, _, attributes = _biased_population()
        with pytest.raises(ValueError, match="align"):
            compute_reweighing(y[:100], attributes, ["gender"])


def _proxy_population(
    n: int = 12_000, seed: int = 21
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """A population whose disparity comes from measurement, not from repayment.

    One honest feature and one that is degraded for the rural group in a way
    entirely unrelated to their risk — the shared-handset mechanism in
    miniature. Both groups default at the same rate, so nothing about their
    repayment differs; only the evidence does.
    """
    rng = np.random.default_rng(seed)
    rural = rng.random(n) < 0.6
    discipline = rng.normal(0, 1, n)
    honest = discipline + rng.normal(0, 0.6, n)
    degraded = discipline - np.where(rural, 1.4, 0.0) + rng.normal(0, 0.6, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-2.4 - 0.9 * discipline))))
    X = pd.DataFrame({"honest": honest, "degraded": degraded})
    attributes = pd.DataFrame({"area": np.where(rural, "rural", "urban")})
    return y, X, attributes


class TestReweighingScope:
    """Reweighing corrects base-rate imbalance — and only base-rate imbalance.

    This is the precondition that is easy to miss, and getting it wrong means
    shipping a mitigation stage that silently does nothing. It is pinned here
    so the limitation stays visible.
    """

    def test_equal_base_rates_produce_unit_weights(self) -> None:
        y, _, attributes = _proxy_population()
        weights = compute_reweighing(y, attributes, ["area"]).weights
        # Groups default at the same rate, so there is nothing to reweight.
        assert weights.min() == pytest.approx(1.0, abs=0.05)
        assert weights.max() == pytest.approx(1.0, abs=0.05)

    def test_unequal_base_rates_produce_corrective_weights(self) -> None:
        rng = np.random.default_rng(31)
        y, _, attributes = _proxy_population(seed=31)
        rural = attributes["area"].to_numpy() == "rural"
        y = np.where(rural & (rng.random(y.size) < 0.15), 1, y)
        weights = compute_reweighing(y, attributes, ["area"]).weights
        assert weights.max() - weights.min() > 0.20

    def test_reweighing_alone_cannot_fix_a_measurement_disparity(self) -> None:
        """The finding that motivates the second mitigation stage."""
        from sklearn.linear_model import LogisticRegression

        y, X, attributes = _proxy_population()
        weights = compute_reweighing(y, attributes, ["area"]).weights

        def audit(model: object) -> float:
            return audit_attribute(
                y,
                model.predict_proba(X)[:, 1],  # type: ignore[attr-defined]
                attributes["area"],
                attribute="area",
                privileged="urban",
                unprivileged="rural",
                threshold=0.10,
            ).disparate_impact

        before = audit(LogisticRegression(max_iter=1000).fit(X, y))
        after = audit(LogisticRegression(max_iter=1000).fit(X, y, sample_weight=weights))
        assert before < 0.80, "the setup must actually breach, or the test proves nothing"
        assert abs(after - before) < 0.05, "reweighing should barely move a measurement disparity"


class TestProxySuppression:
    """Stage two: close the channel the disparity is travelling through."""

    def test_association_finds_the_degraded_feature(self) -> None:
        _, X, attributes = _proxy_population()
        associations = proxy_associations(X, attributes, ["area"])
        assert associations["degraded"] > associations["honest"]
        assert associations["degraded"] > 0.3

    def test_selection_is_ordered_worst_first_and_capped(self) -> None:
        associations = {"a": 0.9, "b": 0.4, "c": 0.05, "d": 0.6}
        assert select_proxy_features(associations, 0.2) == ["a", "d", "b"]
        assert select_proxy_features(associations, 0.2, max_features=2) == ["a", "d"]

    def test_nothing_selected_below_threshold(self) -> None:
        assert select_proxy_features({"a": 0.1, "b": 0.05}, 0.5) == []

    def test_neutraliser_replaces_a_column_with_a_constant(self) -> None:
        _, X, _ = _proxy_population(n=500)
        neutraliser = ProxyNeutralizer(["degraded"]).fit(X)
        transformed = neutraliser.transform(X)
        assert transformed["degraded"].nunique() == 1
        # Everything else is untouched.
        pd.testing.assert_series_equal(transformed["honest"], X["honest"])

    def test_neutraliser_preserves_the_column_contract(self) -> None:
        """Shape-preserving, so the artefact stays loadable and servable."""
        _, X, _ = _proxy_population(n=500)
        transformed = ProxyNeutralizer(["degraded"]).fit(X).transform(X)
        assert list(transformed.columns) == list(X.columns)
        assert len(transformed) == len(X)

    def test_neutraliser_rejects_an_unknown_column(self) -> None:
        _, X, _ = _proxy_population(n=200)
        with pytest.raises(ValueError, match="unknown features"):
            ProxyNeutralizer(["not_a_feature"]).fit(X)

    def test_neutraliser_uses_the_training_constant_at_serve_time(self) -> None:
        """The fill value must come from training, not from the scoring batch."""
        _, X, _ = _proxy_population(n=2000)
        neutraliser = ProxyNeutralizer(["degraded"]).fit(X)
        expected = float(X["degraded"].median())
        shifted = X.head(10).copy()
        shifted["degraded"] = shifted["degraded"] + 100.0
        assert neutraliser.transform(shifted)["degraded"].unique().tolist() == [expected]

    def test_suppressing_the_proxy_repairs_the_disparity(self) -> None:
        """End-to-end: the stage that reweighing could not deliver."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        y, X, attributes = _proxy_population()

        def audit(model: object) -> float:
            return audit_attribute(
                y,
                model.predict_proba(X)[:, 1],  # type: ignore[attr-defined]
                attributes["area"],
                attribute="area",
                privileged="urban",
                unprivileged="rural",
                threshold=0.10,
            ).disparate_impact

        baseline = LogisticRegression(max_iter=1000).fit(X, y)
        proxies = select_proxy_features(proxy_associations(X, attributes, ["area"]), 0.15)
        suppressed = Pipeline(
            [
                ("proxy_neutraliser", ProxyNeutralizer(proxies)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ).fit(X, y)

        before, after = audit(baseline), audit(suppressed)
        assert before < 0.80
        assert after > before + 0.10
        assert after >= 0.80
