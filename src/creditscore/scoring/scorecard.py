"""Probability of default → a 0-1000 credit score.

Uses the points-to-double-the-odds (PDO) scaling that retail credit has used
since the Fair Isaac scorecards, so the number a loan officer sees behaves the
way they already expect:

.. math::

    \\text{score} = \\text{offset} + \\text{factor} \\cdot \\ln(\\text{odds}),
    \\qquad
    \\text{factor} = \\frac{\\text{PDO}}{\\ln 2}

with ``odds = P(good) / P(bad)``. Every ``PDO`` points the odds of repayment
double. With the shipped defaults — 600 points at 20:1 odds, PDO 50 — a score
of 650 means 40:1 and 550 means 10:1.

The mapping is strictly monotone in the probability, so ranking metrics
computed on the probability (AUC, KS, Gini) transfer to the score unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from creditscore.config import ScorecardConfig

_EPS = 1e-9
#: Probabilities are clamped before the log-odds transform; without this a
#: single p=0 row would produce an infinite score.
_P_FLOOR = 1e-6
_P_CEIL = 1.0 - 1e-6


@dataclass(frozen=True, slots=True)
class Scorecard:
    """Monotone, invertible PD ↔ score mapping."""

    base_score: int
    base_odds: float
    pdo: int
    min_score: int
    max_score: int

    @classmethod
    def from_config(cls, cfg: ScorecardConfig) -> Scorecard:
        return cls(
            base_score=cfg.base_score,
            base_odds=cfg.base_odds,
            pdo=cfg.pdo,
            min_score=cfg.min_score,
            max_score=cfg.max_score,
        )

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2.0)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    # ------------------------------------------------------------------ map --

    def score(self, probability_of_default: float | np.ndarray) -> np.ndarray:
        """Map PD to a clipped integer score. Accepts a scalar or an array."""
        p = np.clip(np.asarray(probability_of_default, dtype=float), _P_FLOOR, _P_CEIL)
        odds = (1.0 - p) / p
        raw = self.offset + self.factor * np.log(odds)
        return np.clip(np.rint(raw), self.min_score, self.max_score).astype(int)

    def score_one(self, probability_of_default: float) -> int:
        return int(self.score(probability_of_default))

    def probability(self, score: float | np.ndarray) -> np.ndarray:
        """Inverse map, for reasoning about what a target score requires.

        Exact only inside the unclipped range; at the rails the inverse is the
        boundary probability, since clipping discards information.
        """
        s = np.asarray(score, dtype=float)
        log_odds = (s - self.offset) / self.factor
        # Numerically stable sigmoid of the negative log-odds.
        return np.asarray(1.0 / (1.0 + np.exp(np.clip(log_odds, -700, 700))), dtype=float)

    def points_for_odds_ratio(self, ratio: float) -> float:
        """Score points equivalent to multiplying the good:bad odds by ``ratio``."""
        if ratio <= 0:
            raise ValueError("odds ratio must be positive")
        return float(self.factor * math.log(ratio))

    def describe(self) -> dict[str, float]:
        return {
            "base_score": float(self.base_score),
            "base_odds": float(self.base_odds),
            "pdo": float(self.pdo),
            "factor": self.factor,
            "offset": self.offset,
            "min_score": float(self.min_score),
            "max_score": float(self.max_score),
            "score_at_pd_0.05": float(self.score_one(0.05)),
            "score_at_pd_0.20": float(self.score_one(0.20)),
            "score_at_pd_0.50": float(self.score_one(0.50)),
        }
