"""Credit-risk evaluation metrics.

Accuracy is deliberately absent from the headline set. At a ~7% default rate a
model that approves everyone scores 93% accuracy while being worthless, which
is why Indian credit-risk practice reports **AUC-ROC**, the **KS statistic**
and the **Gini coefficient** instead. Precision, recall, F1 and the Brier score
are reported alongside for completeness and calibration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Discrimination, calibration and operating-point metrics."""

    roc_auc: float
    ks_statistic: float
    ks_threshold: float
    gini: float
    average_precision: float
    brier_score: float
    precision: float
    recall: float
    f1: float
    threshold: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    n: int
    positive_rate: float
    extras: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, float | int | dict[str, float]]:
        return asdict(self)

    def headline(self) -> dict[str, float]:
        return {
            "roc_auc": self.roc_auc,
            "ks_statistic": self.ks_statistic,
            "gini": self.gini,
        }


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov separation and the score at which it is attained.

    KS is the maximum vertical distance between the cumulative distributions of
    defaulters and non-defaulters — ``max(TPR - FPR)`` over the ROC curve.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == y_true.size:
        return 0.0, float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    gaps = tpr - fpr
    best = int(np.argmax(gaps))
    return float(gaps[best]), float(thresholds[best])


def gini_coefficient(roc_auc: float) -> float:
    """Somers' D / accuracy ratio: ``2 * AUC - 1``."""
    return float(2.0 * roc_auc - 1.0)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float | None = None,
) -> ClassificationMetrics:
    """Full metric bundle at a given (or KS-optimal) decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size != y_score.size:
        raise ValueError("y_true and y_score must be the same length")
    if y_true.size == 0:
        raise ValueError("cannot evaluate an empty sample")

    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan")
    ks, ks_thr = ks_statistic(y_true, y_score)
    cut = float(threshold) if threshold is not None else (ks_thr if np.isfinite(ks_thr) else 0.5)

    y_pred = (y_score >= cut).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())

    return ClassificationMetrics(
        roc_auc=auc,
        ks_statistic=ks,
        ks_threshold=ks_thr,
        gini=gini_coefficient(auc),
        average_precision=float(average_precision_score(y_true, y_score)),
        brier_score=float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0))),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        threshold=cut,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        n=int(y_true.size),
        positive_rate=float(y_true.mean()),
    )


def decile_lift_table(
    y_true: np.ndarray, y_score: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    """Risk-band table: the artefact a credit committee actually reads.

    Applicants are ranked by predicted risk and cut into equal-sized bands; a
    usable model shows a monotone decline in the observed default rate from the
    riskiest band to the safest.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score)
    y_true, y_score = y_true[order], y_score[order]

    edges = np.linspace(0, y_true.size, bins + 1).astype(int)
    overall = float(y_true.mean()) or 1e-12
    rows: list[dict[str, float]] = []
    cumulative_bad = 0
    total_bad = max(int(y_true.sum()), 1)

    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        segment = y_true[lo:hi]
        bad = int(segment.sum())
        cumulative_bad += bad
        rows.append(
            {
                "band": float(i + 1),
                "n": float(segment.size),
                "min_score": float(y_score[hi - 1]),
                "max_score": float(y_score[lo]),
                "defaults": float(bad),
                "default_rate": float(segment.mean()),
                "lift": float(segment.mean() / overall),
                "cumulative_capture": float(cumulative_bad / total_bad),
            }
        )
    return rows


def calibration_table(
    y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    """Predicted vs observed default rate per probability bin.

    The scorecard and the affordability policy consume the probability
    directly, so calibration is a functional requirement, not a nicety.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    quantiles = np.unique(np.quantile(y_prob, np.linspace(0, 1, bins + 1)))
    if quantiles.size < 2:
        return []
    idx = np.clip(np.digitize(y_prob, quantiles[1:-1], right=True), 0, quantiles.size - 2)

    rows: list[dict[str, float]] = []
    for b in range(quantiles.size - 1):
        mask = idx == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": float(b + 1),
                "n": float(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()),
                "observed": float(y_true[mask].mean()),
                "gap": float(y_prob[mask].mean() - y_true[mask].mean()),
            }
        )
    return rows


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between a reference and a current score distribution.

    The standard drift monitor in retail credit: below 0.10 is stable, 0.10 to
    0.25 warrants investigation, above 0.25 means the model should be rebuilt.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_share = np.histogram(expected, bins=edges)[0] / max(expected.size, 1)
    act_share = np.histogram(actual, bins=edges)[0] / max(actual.size, 1)
    floor = 1e-6
    exp_share = np.clip(exp_share, floor, None)
    act_share = np.clip(act_share, floor, None)
    return float(((act_share - exp_share) * np.log(act_share / exp_share)).sum())
