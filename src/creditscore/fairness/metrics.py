"""Group-fairness metrics for lending decisions.

Three families, because they answer three different questions and a model can
satisfy one while badly failing another:

*Independence* — does the **decision** land equally often on each group?
    Disparate impact ratio, statistical parity difference. This is the test a
    regulator applies first, and the one behind the EEOC "four-fifths rule"
    that the paper adopts as its 0.80 floor.

*Separation* — conditional on the **outcome**, are errors equal?
    Equal-opportunity difference (TPR gap), average-odds difference, and
    equalised odds as the worst of the TPR/FPR gaps. This is the test that
    matters when base rates genuinely differ between groups.

*Sufficiency* — conditional on the **score**, is the outcome the same?
    Calibration gap. Reported because a system that is well calibrated within
    each group but fails independence has a different remedy from one that is
    miscalibrated.

The favourable outcome throughout is **approval**, i.e. a *negative* prediction
in the default-detection framing. Getting that inversion wrong silently flips
every number, so it is handled once, here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from creditscore.config import FairnessConfig
from creditscore.logging import get_logger

log = get_logger(__name__)

_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class GroupStats:
    """Per-group counts and rates."""

    group: str
    n: int
    base_rate: float
    """Observed default rate in the group."""
    approval_rate: float
    """Share of the group that receives the favourable decision."""
    true_positive_rate: float
    """Recall on defaulters — the share of true bad loans the model catches."""
    false_positive_rate: float
    """Share of good applicants wrongly declined."""
    mean_score: float

    def to_dict(self) -> dict[str, float | str | int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FairnessResult:
    """Audit of one protected dimension."""

    attribute: str
    privileged: str
    unprivileged: str
    disparate_impact: float
    statistical_parity_difference: float
    equal_opportunity_difference: float
    average_odds_difference: float
    equalized_odds_difference: float
    calibration_gap: float
    auc_gap: float
    threshold: float
    floor: float
    tolerance: float
    groups: dict[str, GroupStats] = field(default_factory=dict)

    @property
    def passes_disparate_impact(self) -> bool:
        return bool(np.isfinite(self.disparate_impact) and self.disparate_impact >= self.floor)

    @property
    def passes_equalized_odds(self) -> bool:
        return bool(abs(self.equalized_odds_difference) <= self.tolerance)

    @property
    def passes(self) -> bool:
        return self.passes_disparate_impact and self.passes_equalized_odds

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["groups"] = {k: v.to_dict() for k, v in self.groups.items()}
        payload["passes_disparate_impact"] = self.passes_disparate_impact
        payload["passes_equalized_odds"] = self.passes_equalized_odds
        payload["passes"] = self.passes
        return payload


def _rates(y_true: np.ndarray, approved: np.ndarray) -> tuple[float, float]:
    """(TPR, FPR) for *default detection*, i.e. on the declined side."""
    declined = ~approved
    positives = y_true == 1
    negatives = y_true == 0
    tpr = float(declined[positives].mean()) if positives.any() else float("nan")
    fpr = float(declined[negatives].mean()) if negatives.any() else float("nan")
    return tpr, fpr


def _group_stats(
    name: str, y_true: np.ndarray, y_score: np.ndarray, approved: np.ndarray
) -> GroupStats:
    tpr, fpr = _rates(y_true, approved)
    return GroupStats(
        group=name,
        n=int(y_true.size),
        base_rate=float(y_true.mean()) if y_true.size else float("nan"),
        approval_rate=float(approved.mean()) if approved.size else float("nan"),
        true_positive_rate=tpr,
        false_positive_rate=fpr,
        mean_score=float(y_score.mean()) if y_score.size else float("nan"),
    )


def audit_attribute(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: pd.Series,
    *,
    attribute: str,
    privileged: str,
    unprivileged: str,
    threshold: float,
    floor: float = 0.80,
    tolerance: float = 0.10,
) -> FairnessResult:
    """Audit one protected dimension at a fixed decision threshold.

    ``y_score`` is the predicted probability of *default*; an applicant is
    approved when it falls below ``threshold``.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    values = pd.Series(groups).to_numpy()
    approved = y_score < threshold

    priv_mask = values == privileged
    unpriv_mask = values == unprivileged
    if not priv_mask.any() or not unpriv_mask.any():
        raise ValueError(
            f"attribute {attribute!r} has an empty group "
            f"(privileged n={int(priv_mask.sum())}, unprivileged n={int(unpriv_mask.sum())})"
        )

    priv = _group_stats(privileged, y_true[priv_mask], y_score[priv_mask], approved[priv_mask])
    unpriv = _group_stats(
        unprivileged, y_true[unpriv_mask], y_score[unpriv_mask], approved[unpriv_mask]
    )

    di = unpriv.approval_rate / (priv.approval_rate + _EPS)
    spd = unpriv.approval_rate - priv.approval_rate
    eod = unpriv.true_positive_rate - priv.true_positive_rate
    fpr_gap = unpriv.false_positive_rate - priv.false_positive_rate
    aod = 0.5 * (eod + fpr_gap)
    eqodds = max(abs(eod), abs(fpr_gap))

    # Sufficiency: among applicants the model treats alike, do outcomes match?
    calib_gap = float((unpriv.base_rate - unpriv.mean_score) - (priv.base_rate - priv.mean_score))

    auc_gap = float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(y_true[priv_mask])) > 1 and len(np.unique(y_true[unpriv_mask])) > 1:
            auc_gap = float(
                roc_auc_score(y_true[unpriv_mask], y_score[unpriv_mask])
                - roc_auc_score(y_true[priv_mask], y_score[priv_mask])
            )
    except ValueError:  # pragma: no cover - degenerate subgroup
        pass

    result = FairnessResult(
        attribute=attribute,
        privileged=privileged,
        unprivileged=unprivileged,
        disparate_impact=float(di),
        statistical_parity_difference=float(spd),
        equal_opportunity_difference=float(eod),
        average_odds_difference=float(aod),
        equalized_odds_difference=float(eqodds),
        calibration_gap=calib_gap,
        auc_gap=auc_gap,
        threshold=float(threshold),
        floor=float(floor),
        tolerance=float(tolerance),
        groups={privileged: priv, unprivileged: unpriv},
    )
    log.info(
        "fairness.audited",
        attribute=attribute,
        disparate_impact=round(result.disparate_impact, 4),
        equalized_odds=round(result.equalized_odds_difference, 4),
        passes=result.passes,
    )
    return result


def audit_all(
    y_true: np.ndarray,
    y_score: np.ndarray,
    attributes: pd.DataFrame,
    cfg: FairnessConfig,
    *,
    threshold: float,
) -> dict[str, FairnessResult]:
    """Audit every configured protected dimension."""
    results: dict[str, FairnessResult] = {}
    for name, spec in cfg.attributes.items():
        if name not in attributes.columns:
            log.warning("fairness.attribute_absent", attribute=name)
            continue
        results[name] = audit_attribute(
            y_true,
            y_score,
            attributes[name],
            attribute=name,
            privileged=spec.privileged,
            unprivileged=spec.unprivileged,
            threshold=threshold,
            floor=cfg.disparate_impact_floor,
            tolerance=cfg.equalized_odds_tolerance,
        )
    return results


def breaching_attributes(
    results: dict[str, FairnessResult], *, criterion: str = "any"
) -> list[str]:
    """Dimensions that fail the audit, and therefore trigger mitigation.

    ``criterion``:

    ``"any"`` (default)
        Fail on either the disparate-impact floor (independence) or the
        equalised-odds tolerance (separation). A model can satisfy one and
        badly fail the other, and both are grounds for intervention: an
        equalised-odds breach means the *errors* land unevenly even where the
        approval rates look fair, which is not something a lender can defend
        merely because the four-fifths ratio held.
    ``"disparate_impact"``
        The narrow regulatory test only.
    ``"equalized_odds"``
        Separation only.
    """
    predicates = {
        "any": lambda r: not r.passes,
        "disparate_impact": lambda r: not r.passes_disparate_impact,
        "equalized_odds": lambda r: not r.passes_equalized_odds,
    }
    if criterion not in predicates:
        raise ValueError(f"unknown criterion {criterion!r}; expected one of {sorted(predicates)}")
    predicate = predicates[criterion]
    return sorted(name for name, res in results.items() if predicate(res))


def breach_summary(results: dict[str, FairnessResult]) -> dict[str, list[str]]:
    """Which test each failing dimension failed. Goes straight into the report."""
    summary: dict[str, list[str]] = {}
    for name, result in results.items():
        failed = []
        if not result.passes_disparate_impact:
            failed.append("disparate_impact")
        if not result.passes_equalized_odds:
            failed.append("equalized_odds")
        if failed:
            summary[name] = failed
    return summary
