"""Scorecard mathematics and lending policy.

These are the parts a credit committee will read line by line, so they are
tested against the closed-form properties of the points-to-double-the-odds
scale rather than against remembered outputs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from creditscore.config import PolicyConfig, ScorecardConfig, TierConfig
from creditscore.scoring.policy import Decision, LendingPolicy, emi, max_principal_for_emi
from creditscore.scoring.scorecard import Scorecard


@pytest.fixture
def scorecard() -> Scorecard:
    return Scorecard.from_config(ScorecardConfig())


@pytest.fixture
def policy(scorecard: Scorecard) -> LendingPolicy:
    return LendingPolicy(
        PolicyConfig(
            tiers=[
                TierConfig(name="LOW", min_score=700),
                TierConfig(name="MEDIUM", min_score=550),
                TierConfig(name="HIGH", min_score=0),
            ],
            approval_max_pd=0.06,
            referral_max_pd=0.12,
            multiple_of_monthly_income={"LOW": 4.0, "MEDIUM": 2.0, "HIGH": 0.75},
            absolute_cap_inr=200_000,
            absolute_floor_inr=5_000,
            max_foir=0.50,
            indicative_tenure_months=12,
            indicative_annual_rate={"LOW": 0.16, "MEDIUM": 0.22, "HIGH": 0.28},
        ),
        scorecard,
    )


class TestScorecard:
    def test_base_odds_maps_to_the_base_score(self, scorecard: Scorecard) -> None:
        # 20:1 good:bad odds means PD = 1/21.
        assert scorecard.score_one(1 / 21) == pytest.approx(scorecard.base_score, abs=1)

    def test_pdo_points_double_the_odds(self, scorecard: Scorecard) -> None:
        pd_at_base = 1 / 21
        pd_at_double = 1 / 41  # odds 40:1
        gain = scorecard.score_one(pd_at_double) - scorecard.score_one(pd_at_base)
        assert gain == pytest.approx(scorecard.pdo, abs=1)

    def test_the_mapping_is_strictly_decreasing_in_risk(self, scorecard: Scorecard) -> None:
        probabilities = np.linspace(0.001, 0.9, 300)
        scores = scorecard.score(probabilities)
        assert (np.diff(scores) <= 0).all()

    def test_scores_stay_inside_the_configured_rails(self, scorecard: Scorecard) -> None:
        scores = scorecard.score(np.array([1e-12, 0.5, 1.0 - 1e-12]))
        assert scores.min() >= scorecard.min_score
        assert scores.max() <= scorecard.max_score

    def test_degenerate_probabilities_do_not_produce_infinities(self, scorecard: Scorecard) -> None:
        assert np.isfinite(scorecard.score(np.array([0.0, 1.0]))).all()

    def test_inverse_round_trips_inside_the_unclipped_range(self, scorecard: Scorecard) -> None:
        for probability in (0.02, 0.08, 0.25, 0.45):
            score = scorecard.score_one(probability)
            assert scorecard.probability(score) == pytest.approx(probability, rel=0.02)

    def test_points_for_an_odds_ratio_matches_the_pdo_definition(
        self, scorecard: Scorecard
    ) -> None:
        assert scorecard.points_for_odds_ratio(2.0) == pytest.approx(scorecard.pdo)
        assert scorecard.points_for_odds_ratio(4.0) == pytest.approx(2 * scorecard.pdo)

    def test_rejects_a_non_positive_odds_ratio(self, scorecard: Scorecard) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            scorecard.points_for_odds_ratio(0.0)

    def test_factor_and_offset_follow_the_standard_formulas(self, scorecard: Scorecard) -> None:
        assert scorecard.factor == pytest.approx(scorecard.pdo / math.log(2))
        assert scorecard.offset == pytest.approx(
            scorecard.base_score - scorecard.factor * math.log(scorecard.base_odds)
        )


class TestAmortisation:
    def test_emi_matches_the_standard_annuity_formula(self) -> None:
        principal, rate, months = 100_000.0, 0.12, 12
        r = rate / 12
        expected = principal * r * (1 + r) ** months / ((1 + r) ** months - 1)
        assert emi(principal, rate, months) == pytest.approx(expected)

    def test_zero_rate_amortises_linearly(self) -> None:
        assert emi(12_000.0, 0.0, 12) == pytest.approx(1000.0)

    def test_principal_and_emi_are_mutual_inverses(self) -> None:
        instalment = emi(80_000.0, 0.22, 12)
        assert max_principal_for_emi(instalment, 0.22, 12) == pytest.approx(80_000.0, rel=1e-6)

    def test_rejects_a_non_positive_tenure(self) -> None:
        with pytest.raises(ValueError, match="tenure must be positive"):
            emi(1000.0, 0.1, 0)


class TestPolicy:
    def test_tiering_follows_the_configured_cutoffs(self, policy: LendingPolicy) -> None:
        assert policy.tier_for(900) == "LOW"
        assert policy.tier_for(700) == "LOW"
        assert policy.tier_for(699) == "MEDIUM"
        assert policy.tier_for(550) == "MEDIUM"
        assert policy.tier_for(549) == "HIGH"
        assert policy.tier_for(0) == "HIGH"

    def test_low_risk_is_approved_with_an_offer(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(0.02, monthly_income_inr=20_000.0)
        assert outcome.decision is Decision.APPROVE
        assert outcome.offer is not None
        assert outcome.offer.eligible_amount_inr > 0

    def test_the_middle_band_is_referred_not_decided(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(0.09, monthly_income_inr=20_000.0)
        assert outcome.decision is Decision.REFER
        assert outcome.offer is not None

    def test_high_risk_is_declined_without_an_offer(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(0.40, monthly_income_inr=20_000.0)
        assert outcome.decision is Decision.DECLINE
        assert outcome.offer is None

    def test_thin_files_are_never_auto_approved(self, policy: LendingPolicy) -> None:
        """Too little evidence is a reason to look, never a reason to auto-decide."""
        outcome = policy.decide(0.01, monthly_income_inr=20_000.0, data_sufficient=False)
        assert outcome.decision is Decision.REFER
        assert any("limited evidence" in reason for reason in outcome.reasons)

    def test_thin_files_are_not_penalised_into_a_decline(self, policy: LendingPolicy) -> None:
        thin = policy.decide(0.01, monthly_income_inr=20_000.0, data_sufficient=False)
        assert thin.decision is not Decision.DECLINE
        # The score itself is unchanged; only the decision route differs.
        assert thin.score == policy.decide(0.01, monthly_income_inr=20_000.0).score

    def test_every_outcome_carries_a_reason(self, policy: LendingPolicy) -> None:
        for probability in (0.01, 0.09, 0.5):
            assert policy.decide(probability, monthly_income_inr=20_000.0).reasons

    def test_affordability_binds_when_obligations_are_high(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(
            0.02, monthly_income_inr=20_000.0, existing_monthly_obligations_inr=9_000.0
        )
        assert outcome.offer is not None
        assert outcome.offer.binding_constraint == "affordability_foir"
        assert outcome.offer.foir_after_offer <= 0.51

    def test_the_portfolio_cap_binds_for_high_earners(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(0.01, monthly_income_inr=500_000.0)
        assert outcome.offer is not None
        assert outcome.offer.binding_constraint == "portfolio_cap"
        assert outcome.offer.eligible_amount_inr <= 200_000

    def test_no_offer_below_the_origination_floor(self, policy: LendingPolicy) -> None:
        """Not worth originating is not the same as declined on risk."""
        outcome = policy.decide(
            0.02, monthly_income_inr=3_100.0, existing_monthly_obligations_inr=1_500.0
        )
        assert outcome.decision is Decision.APPROVE
        assert outcome.offer is None

    def test_amount_is_rounded_to_a_sane_increment(self, policy: LendingPolicy) -> None:
        outcome = policy.decide(0.02, monthly_income_inr=17_345.0)
        assert outcome.offer is not None
        assert outcome.offer.eligible_amount_inr % 500 == 0

    def test_rejects_an_out_of_range_probability(self, policy: LendingPolicy) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            policy.decide(1.5, monthly_income_inr=20_000.0)

    def test_rejects_a_non_positive_income(self, policy: LendingPolicy) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            policy.decide(0.05, monthly_income_inr=0.0)

    def test_riskier_tiers_are_offered_less(self, policy: LendingPolicy) -> None:
        low = policy.decide(0.005, monthly_income_inr=20_000.0)
        medium = policy.decide(0.05, monthly_income_inr=20_000.0)
        assert low.offer is not None and medium.offer is not None
        assert low.offer.eligible_amount_inr >= medium.offer.eligible_amount_inr
        assert low.offer.indicative_annual_rate <= medium.offer.indicative_annual_rate

    def test_outcome_serialises_completely(self, policy: LendingPolicy) -> None:
        payload = policy.decide(0.02, monthly_income_inr=20_000.0).to_dict()
        assert {"score", "risk_tier", "decision", "offer", "reasons", "policy_version"} <= set(
            payload
        )


class TestPolicyConfigValidation:
    def test_referral_band_must_not_sit_below_approval(self) -> None:
        with pytest.raises(ValueError, match="referral_max_pd"):
            PolicyConfig(
                tiers=[TierConfig(name="LOW", min_score=0)],
                approval_max_pd=0.20,
                referral_max_pd=0.10,
                multiple_of_monthly_income={"LOW": 1.0},
                absolute_cap_inr=1000,
                absolute_floor_inr=100,
                max_foir=0.5,
                indicative_tenure_months=12,
                indicative_annual_rate={"LOW": 0.2},
            )

    def test_every_tier_needs_sizing_and_pricing(self) -> None:
        with pytest.raises(ValueError, match="missing tiers"):
            PolicyConfig(
                tiers=[TierConfig(name="LOW", min_score=700), TierConfig(name="HIGH", min_score=0)],
                approval_max_pd=0.06,
                referral_max_pd=0.12,
                multiple_of_monthly_income={"LOW": 1.0},
                indicative_annual_rate={"LOW": 0.2, "HIGH": 0.3},
                absolute_cap_inr=1000,
                absolute_floor_inr=100,
                max_foir=0.5,
                indicative_tenure_months=12,
            )

    def test_scorecard_rejects_a_base_score_outside_its_own_range(self) -> None:
        with pytest.raises(ValueError, match="base_score"):
            ScorecardConfig(base_score=1200, min_score=0, max_score=1000)
