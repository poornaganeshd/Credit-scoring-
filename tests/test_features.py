"""Feature engineering: the contract, the primitives, and the two policies
that carry the paper's claims — missing data is never a penalty, and
predictable movement is stability."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from creditscore.features.definitions import (
    FEATURE_NAMES,
    FEATURE_SPECS,
    MISSING_INDICATORS,
    MODEL_COLUMNS,
    Direction,
    neutral_vector,
    spec,
)
from creditscore.features.engineering import (
    assemble,
    build_feature_frame,
    coefficient_of_variation,
    cyclic_stability,
    effective_address_changes,
    engineer_features,
    ols_slope,
    primary_zone_dwell_days,
    recharge_features,
    relative_trend,
    utility_features,
    wallet_features,
)
from creditscore.schemas import ApplicantRecord, ConsentRecord, DataStream


class TestContract:
    def test_exactly_fourteen_behavioural_features(self) -> None:
        assert len(FEATURE_SPECS) == 14
        assert len(FEATURE_NAMES) == 14

    def test_model_columns_are_features_then_indicators(self) -> None:
        assert MODEL_COLUMNS == FEATURE_NAMES + MISSING_INDICATORS

    def test_every_spec_has_a_sane_range(self) -> None:
        for item in FEATURE_SPECS:
            assert item.lo < item.hi, item.name
            assert item.lo <= item.neutral <= item.hi, item.name
            assert item.description.strip()
            assert item.label.strip()

    def test_unknown_feature_raises_with_a_helpful_message(self) -> None:
        with pytest.raises(KeyError, match="unknown feature"):
            spec("recharge_frequancy")


class TestPrimitives:
    def test_cv_is_scale_free(self) -> None:
        base = np.array([10.0, 12.0, 14.0, 11.0])
        assert coefficient_of_variation(base) == pytest.approx(
            coefficient_of_variation(base * 100.0)
        )

    def test_cv_declines_to_answer_on_thin_data(self) -> None:
        assert coefficient_of_variation(np.array([5.0])) is None
        assert coefficient_of_variation(np.array([0.0, 0.0, 0.0])) is None

    def test_ols_slope_recovers_a_known_line(self) -> None:
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        assert ols_slope(y) == pytest.approx(2.0)

    def test_ols_declines_a_trend_from_two_points(self) -> None:
        # Two points always define a line exactly; that is not a trend.
        assert ols_slope(np.array([1.0, 9.0])) is None

    def test_relative_trend_is_invariant_to_level(self) -> None:
        small = np.array([100.0, 110.0, 120.0, 130.0])
        large = small * 10.0
        assert relative_trend(small) == pytest.approx(relative_trend(large))


class TestSeasonalMigration:
    """The report's central edge case: a migrant is stable, not unstable."""

    def test_regular_two_zone_cycle_scores_as_fully_stable(self) -> None:
        durations = np.array([165.0, 165.0, 30.0])
        zones = ["Z001", "Z002", "Z001"]
        assert cyclic_stability(durations, zones) == pytest.approx(1.0, abs=0.02)

    def test_regular_migrant_registers_near_zero_effective_moves(self) -> None:
        durations = np.array([165.0, 165.0, 30.0])
        zones = ["Z001", "Z002", "Z001"]
        assert effective_address_changes(durations, zones) < 0.1

    def test_erratic_relocation_registers_the_full_count(self) -> None:
        durations = np.array([40.0, 200.0, 60.0, 60.0])
        zones = ["Z001", "Z002", "Z003", "Z004"]
        # Four distinct zones, no revisit: drift, not a commute.
        assert effective_address_changes(durations, zones) == pytest.approx(3.0)

    def test_irregular_two_zone_movement_gets_only_partial_credit(self) -> None:
        durations = np.array([20.0, 250.0, 90.0])
        zones = ["Z001", "Z002", "Z001"]
        effective = effective_address_changes(durations, zones)
        assert 0.0 < effective < 2.0

    def test_settled_applicant_has_no_moves(self) -> None:
        assert effective_address_changes(np.array([360.0]), ["Z001"]) == 0.0

    def test_migrant_keeps_a_high_primary_dwell_time(self) -> None:
        durations = np.array([165.0, 165.0, 30.0])
        zones = ["Z001", "Z002", "Z001"]
        # Home zone accumulates across both of its spells.
        assert primary_zone_dwell_days(durations, zones) == pytest.approx(195.0)

    def test_censored_final_spell_does_not_break_regularity(self) -> None:
        """The window truncates the last leg; that is our artefact, not theirs."""
        durations = np.array([165.0, 165.0, 5.0])
        zones = ["Z001", "Z002", "Z001"]
        assert cyclic_stability(durations, zones) > 0.9


class TestMissingDataPolicy:
    def test_absent_wallet_takes_neutral_values_and_raises_the_flag(self) -> None:
        values = assemble(recharge=None, utility=None, wallet=None, location=None)
        assert values["wallet_data_missing"] == 1.0
        assert values["utility_data_missing"] == 1.0
        for name in ("wallet_txn_frequency", "avg_txn_size", "inflow_outflow_ratio"):
            assert values[name] == pytest.approx(spec(name).neutral)

    def test_present_streams_clear_the_flags(self) -> None:
        values = assemble(
            recharge=None,
            utility={"avg_days_late": 2.0},
            wallet={"avg_txn_size": 900.0},
            location=None,
        )
        assert values["wallet_data_missing"] == 0.0
        assert values["utility_data_missing"] == 0.0

    def test_unpaid_cycles_are_counted_once_not_twice(self) -> None:
        """A missed bill is a missed payment, not also an infinite lateness."""
        days_late = np.array([1.0, 2.0, np.nan, 3.0, np.nan])
        amounts = np.array([700.0, 720.0, 690.0, 710.0, 705.0])
        result = utility_features(days_late, amounts, months=5.0)
        assert result["missed_payment_count"] == 2.0
        assert result["avg_days_late"] == pytest.approx(2.0)

    def test_credits_without_debits_are_neutral_not_infinitely_good(self) -> None:
        result = wallet_features(
            np.array([100.0, 200.0, 300.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([100.0, 300.0, 600.0]),
            months=12.0,
        )
        assert result["inflow_outflow_ratio"] == pytest.approx(spec("inflow_outflow_ratio").neutral)

    def test_values_are_clipped_into_the_declared_range(self) -> None:
        values = assemble(
            recharge={"recharge_frequency": 999.0},
            utility=None,
            wallet=None,
            location=None,
        )
        assert values["recharge_frequency"] == spec("recharge_frequency").hi


class TestDirectionality:
    def test_improving_punctuality_produces_a_positive_payment_trend(self) -> None:
        improving = np.array([9.0, 7.0, 5.0, 3.0, 1.0])
        worsening = improving[::-1].copy()
        amounts = np.full(5, 700.0)
        assert utility_features(improving, amounts, months=5.0)["payment_trend"] > 0
        assert utility_features(worsening, amounts, months=5.0)["payment_trend"] < 0

    def test_regular_recharges_score_a_lower_cv_than_erratic_ones(self) -> None:
        regular = recharge_features(
            np.full(12, 199.0),
            np.arange(12) * 28.0,
            months=12.0,
            monthly_income_inr=12_000.0,
        )
        erratic = recharge_features(
            np.full(12, 199.0),
            np.array([0, 3, 40, 44, 90, 91, 150, 200, 205, 260, 330, 355], dtype=float),
            months=12.0,
            monthly_income_inr=12_000.0,
        )
        assert regular["recharge_interval_cv"] < erratic["recharge_interval_cv"]


class TestFrameAssembly:
    def test_protected_attributes_are_refused(self) -> None:
        row = {**neutral_vector(), "wallet_data_missing": 0.0, "utility_data_missing": 0.0}
        with pytest.raises(ValueError, match="protected attributes"):
            build_feature_frame([{**row, "gender": 1.0}])

    def test_missing_columns_are_reported_by_name(self) -> None:
        with pytest.raises(ValueError, match="missing columns"):
            build_feature_frame([{"recharge_frequency": 1.0}])

    def test_column_order_is_canonical(self) -> None:
        row = {**neutral_vector(), "wallet_data_missing": 0.0, "utility_data_missing": 0.0}
        shuffled = dict(reversed(list(row.items())))
        frame = build_feature_frame([shuffled])
        assert list(frame.columns) == list(MODEL_COLUMNS)


class TestEngineerFeatures:
    def test_end_to_end_on_a_known_record(self, applicant_record: ApplicantRecord) -> None:
        features = engineer_features(applicant_record)

        assert features.recharge_frequency == pytest.approx(1.0)
        assert features.missed_payment_count == 1.0
        assert features.wallet_data_missing == 0.0
        assert features.utility_data_missing == 0.0
        # Rising recharge amounts and improving punctuality.
        assert features.recharge_amount_trend > 0
        assert features.payment_trend > 0
        # A regular two-zone commute is not instability.
        assert features.address_change_count < 0.5

    def test_unconsented_streams_are_ignored(self, applicant_record: ApplicantRecord) -> None:
        """Withdrawing consent must change the score, not merely the paperwork."""
        without_wallet = applicant_record.model_copy(
            update={
                "consents": [
                    c for c in applicant_record.consents if c.stream is not DataStream.WALLET
                ],
                "wallet_transactions": [],
            }
        )
        features = engineer_features(without_wallet)
        assert features.wallet_data_missing == 1.0
        assert features.avg_txn_size == pytest.approx(spec("avg_txn_size").neutral)

    def test_expired_consent_is_not_valid_consent(self, applicant_record: ApplicantRecord) -> None:
        expired = [
            ConsentRecord(
                stream=c.stream,
                granted=True,
                granted_on=c.granted_on,
                expires_on=applicant_record.as_of - timedelta(days=1),
            )
            for c in applicant_record.consents
        ]
        record = applicant_record.model_copy(update={"consents": expired})
        features = engineer_features(record)
        assert features.wallet_data_missing == 1.0
        assert features.utility_data_missing == 1.0

    def test_vector_serialises_in_canonical_order(self, applicant_record: ApplicantRecord) -> None:
        features = engineer_features(applicant_record)
        values = features.as_ordered_list()
        assert len(values) == len(MODEL_COLUMNS)
        frame = pd.DataFrame([features.model_dump()])
        assert list(build_feature_frame([features.model_dump()]).columns) == list(MODEL_COLUMNS)
        assert frame.notna().all().all()


class TestConsentEnforcement:
    def test_data_without_consent_is_rejected_at_the_boundary(self) -> None:
        from creditscore.schemas import RechargeEvent

        with pytest.raises(ValueError, match="without valid consent"):
            ApplicantRecord(
                applicant_id="X",
                as_of=date(2025, 1, 1),
                monthly_income_proxy_inr=10_000.0,
                consents=[],
                recharges=[RechargeEvent(event_date=date(2024, 12, 1), amount_inr=199.0)],
            )

    def test_a_record_with_no_data_at_all_is_valid(self) -> None:
        record = ApplicantRecord(
            applicant_id="X",
            as_of=date(2025, 1, 1),
            monthly_income_proxy_inr=10_000.0,
        )
        features = engineer_features(record)
        assert features.wallet_data_missing == 1.0
        assert features.utility_data_missing == 1.0


def test_higher_is_better_features_are_labelled_consistently() -> None:
    """Guards against a sign flip in a spec, which would invert an explanation."""
    higher = {s.name for s in FEATURE_SPECS if s.direction is Direction.HIGHER_IS_BETTER}
    assert "payment_trend" in higher
    assert "inflow_outflow_ratio" in higher
    assert "avg_days_late" not in higher
    assert "missed_payment_count" not in higher
