"""Lending policy: score → risk tier → decision → indicative loan offer.

This layer is deliberately **rule-based and fully inspectable**. The RBI
(Digital Lending) Directions require that a regulated entity's underwriting is
its own and is explainable; a learned model may rank risk, but the credit
decision itself is a documented policy that a compliance officer can read,
version and defend.

The system is a **decision-support instrument**, never an autonomous approver:
:class:`Decision` includes an explicit ``REFER`` state for the band where the
model's confidence does not justify an automated outcome, and every response
carries the policy version that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from creditscore.config import PolicyConfig
from creditscore.scoring.scorecard import Scorecard


class Decision(str, Enum):
    APPROVE = "APPROVE"
    REFER = "REFER"
    DECLINE = "DECLINE"


@dataclass(frozen=True, slots=True)
class LoanOffer:
    """Indicative terms. Not a commitment — the lender's own limits apply."""

    eligible_amount_inr: float
    tenure_months: int
    indicative_annual_rate: float
    estimated_emi_inr: float
    foir_after_offer: float
    binding_constraint: str
    """Which rule set the amount: income multiple, affordability, or a cap."""

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PolicyOutcome:
    """The full decision record for one applicant."""

    score: int
    probability_of_default: float
    risk_tier: str
    decision: Decision
    offer: LoanOffer | None
    reasons: list[str]
    policy_version: str

    def to_dict(self) -> dict[str, object]:
        return {
            "score": self.score,
            "probability_of_default": self.probability_of_default,
            "risk_tier": self.risk_tier,
            "decision": self.decision.value,
            "offer": self.offer.to_dict() if self.offer else None,
            "reasons": list(self.reasons),
            "policy_version": self.policy_version,
        }


def emi(principal: float, annual_rate: float, months: int) -> float:
    """Equated monthly instalment under standard reducing-balance amortisation."""
    if months <= 0:
        raise ValueError("tenure must be positive")
    if principal <= 0:
        return 0.0
    r = annual_rate / 12.0
    if r <= 0:
        return principal / months
    factor = (1.0 + r) ** months
    return float(principal * r * factor / (factor - 1.0))


def max_principal_for_emi(target_emi: float, annual_rate: float, months: int) -> float:
    """Largest principal whose EMI does not exceed ``target_emi``."""
    if target_emi <= 0 or months <= 0:
        return 0.0
    r = annual_rate / 12.0
    if r <= 0:
        return float(target_emi * months)
    factor = (1.0 + r) ** months
    return float(target_emi * (factor - 1.0) / (r * factor))


class LendingPolicy:
    """Applies the configured tiering, decisioning and sizing rules."""

    def __init__(self, cfg: PolicyConfig, scorecard: Scorecard, version: str = "1.0.0") -> None:
        self._cfg = cfg
        self._scorecard = scorecard
        self.version = version

    # ------------------------------------------------------------------ api --

    def tier_for(self, score: int) -> str:
        for tier in self._cfg.sorted_tiers:
            if score >= tier.min_score:
                return tier.name
        return self._cfg.sorted_tiers[-1].name

    def decide(
        self,
        probability_of_default: float,
        *,
        monthly_income_inr: float,
        existing_monthly_obligations_inr: float = 0.0,
        data_sufficient: bool = True,
    ) -> PolicyOutcome:
        """Produce the score, tier, decision and indicative offer."""
        if not 0.0 <= probability_of_default <= 1.0:
            raise ValueError("probability_of_default must lie in [0, 1]")
        if monthly_income_inr <= 0:
            raise ValueError("monthly_income_inr must be positive")

        score = self._scorecard.score_one(probability_of_default)
        tier = self.tier_for(score)
        reasons: list[str] = []

        if probability_of_default <= self._cfg.approval_max_pd:
            decision = Decision.APPROVE
            reasons.append(
                f"Estimated default probability {probability_of_default:.1%} is within the "
                f"automated approval limit of {self._cfg.approval_max_pd:.0%}."
            )
        elif probability_of_default <= self._cfg.referral_max_pd:
            decision = Decision.REFER
            reasons.append(
                f"Estimated default probability {probability_of_default:.1%} falls in the manual "
                f"review band ({self._cfg.approval_max_pd:.0%}-{self._cfg.referral_max_pd:.0%})."
            )
        else:
            decision = Decision.DECLINE
            reasons.append(
                f"Estimated default probability {probability_of_default:.1%} exceeds the "
                f"maximum acceptable risk of {self._cfg.referral_max_pd:.0%}."
            )

        # Thin files are never auto-approved: too little evidence to carry an
        # automated decision, and never a reason to auto-decline either.
        if not data_sufficient and decision is Decision.APPROVE:
            decision = Decision.REFER
            reasons.append(
                "Referred for manual review: fewer than two behavioural data streams were "
                "available, so the assessment rests on limited evidence."
            )

        offer = (
            None
            if decision is Decision.DECLINE
            else self._size_offer(
                tier=tier,
                monthly_income_inr=monthly_income_inr,
                existing_obligations=existing_monthly_obligations_inr,
            )
        )
        if offer is not None:
            reasons.append(
                f"Indicative limit set by the {offer.binding_constraint.replace('_', ' ')} rule."
            )

        return PolicyOutcome(
            score=score,
            probability_of_default=float(probability_of_default),
            risk_tier=tier,
            decision=decision,
            offer=offer,
            reasons=reasons,
            policy_version=self.version,
        )

    # -------------------------------------------------------------- sizing --

    def _size_offer(
        self, *, tier: str, monthly_income_inr: float, existing_obligations: float
    ) -> LoanOffer | None:
        cfg = self._cfg
        rate = cfg.indicative_annual_rate[tier]
        months = cfg.indicative_tenure_months

        by_income = monthly_income_inr * cfg.multiple_of_monthly_income[tier]

        headroom = max(cfg.max_foir * monthly_income_inr - existing_obligations, 0.0)
        by_affordability = max_principal_for_emi(headroom, rate, months)

        candidates = {
            "income_multiple": by_income,
            "affordability_foir": by_affordability,
            "portfolio_cap": cfg.absolute_cap_inr,
        }
        binding = min(candidates, key=lambda k: candidates[k])
        amount = candidates[binding]

        if amount < cfg.absolute_floor_inr:
            # Below the floor the loan is not worth originating; the applicant
            # is not declined on risk, they are simply not offered this product.
            return None

        amount = float(round(min(amount, cfg.absolute_cap_inr) / 500.0) * 500.0)
        instalment = emi(amount, rate, months)
        foir_after = (existing_obligations + instalment) / monthly_income_inr

        return LoanOffer(
            eligible_amount_inr=amount,
            tenure_months=months,
            indicative_annual_rate=rate,
            estimated_emi_inr=round(instalment, 2),
            foir_after_offer=round(foir_after, 4),
            binding_constraint=binding,
        )
