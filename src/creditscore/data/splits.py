"""Deterministic, stratified train / validation / test splits.

The test fold is held out from *everything* — hyperparameter search, calibration
and the fairness-mitigation decision — and is touched exactly once, when the
final report is produced. Resampling (SMOTE) is applied to the training fold
only; oversampling before splitting leaks synthetic neighbours of test rows
into training and is the single most common way credit models are accidentally
inflated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from creditscore.config import AppConfig
from creditscore.features.definitions import MODEL_COLUMNS
from creditscore.logging import get_logger

log = get_logger(__name__)

TARGET = "default"
PROTECTED_COLUMNS = ("gender", "area", "migrant_status")


@dataclass(frozen=True, slots=True)
class Fold:
    """One split of the data, with features, target and audit attributes."""

    name: str
    X: pd.DataFrame
    y: pd.Series
    attributes: pd.DataFrame
    index: pd.Index

    def __len__(self) -> int:
        return len(self.X)

    @property
    def default_rate(self) -> float:
        return float(self.y.mean())


@dataclass(frozen=True, slots=True)
class Dataset:
    train: Fold
    validation: Fold
    test: Fold

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            fold.name: {"n": float(len(fold)), "default_rate": fold.default_rate}
            for fold in (self.train, self.validation, self.test)
        }


def _fold(name: str, frame: pd.DataFrame) -> Fold:
    return Fold(
        name=name,
        X=frame.loc[:, list(MODEL_COLUMNS)].astype("float64"),
        y=frame[TARGET].astype(int),
        attributes=frame.loc[:, [*PROTECTED_COLUMNS, "monthly_income_inr", "applicant_id"]].copy(),
        index=frame.index,
    )


def make_splits(frame: pd.DataFrame, cfg: AppConfig) -> Dataset:
    """Split into 70/15/15 folds, stratified on the target by default."""
    missing = set(MODEL_COLUMNS) | {TARGET, *PROTECTED_COLUMNS}
    absent = missing - set(frame.columns)
    if absent:
        raise ValueError(f"analysis frame is missing columns: {sorted(absent)}")

    splits = cfg.data.splits
    stratify = frame[TARGET] if splits.stratify else None

    train_frame, rest = train_test_split(
        frame,
        train_size=splits.train,
        random_state=cfg.project.random_state,
        stratify=stratify,
        shuffle=True,
    )
    # Rescale so validation and test keep their intended share of the whole.
    val_share = splits.validation / (splits.validation + splits.test)
    val_frame, test_frame = train_test_split(
        rest,
        train_size=val_share,
        random_state=cfg.project.random_state,
        stratify=rest[TARGET] if splits.stratify else None,
        shuffle=True,
    )

    dataset = Dataset(
        train=_fold("train", train_frame),
        validation=_fold("validation", val_frame),
        test=_fold("test", test_frame),
    )

    overlap = (
        set(dataset.train.index) & set(dataset.validation.index)
        | set(dataset.train.index) & set(dataset.test.index)
        | set(dataset.validation.index) & set(dataset.test.index)
    )
    if overlap:  # pragma: no cover - guards a catastrophic regression
        raise RuntimeError(f"folds overlap on {len(overlap)} rows")

    log.info("splits.built", **dataset.summary())
    return dataset


def resample_training(
    X: pd.DataFrame, y: pd.Series, cfg: AppConfig, sample_weight: np.ndarray | None = None
) -> tuple[pd.DataFrame, pd.Series, np.ndarray | None]:
    """Apply SMOTE to the training fold.

    When per-row weights are supplied (fairness reweighing), SMOTE is skipped:
    synthesising minority neighbours would fabricate weights for rows that never
    existed, and the reweighing scheme already rebalances the classes jointly
    with the protected attribute. Class imbalance is then handled by the
    estimator's own ``class_weight`` / ``scale_pos_weight``.
    """
    if sample_weight is not None:
        log.info("smote.skipped", reason="sample weights supplied by fairness mitigation")
        return X, y, sample_weight
    if not cfg.models.smote.enabled:
        return X, y, None

    from imblearn.over_sampling import SMOTE

    minority = int(y.sum())
    majority = len(y) - minority
    if minority < cfg.models.smote.k_neighbors + 1:
        log.warning("smote.skipped", reason="too few minority samples", minority=minority)
        return X, y, None
    if minority / max(majority, 1) >= cfg.models.smote.sampling_strategy:
        log.info("smote.skipped", reason="already above target ratio")
        return X, y, None

    smote = SMOTE(
        sampling_strategy=cfg.models.smote.sampling_strategy,
        k_neighbors=cfg.models.smote.k_neighbors,
        random_state=cfg.project.random_state,
    )
    X_res, y_res = smote.fit_resample(X, y)
    log.info(
        "smote.applied",
        before=len(X),
        after=len(X_res),
        before_rate=round(float(y.mean()), 5),
        after_rate=round(float(y_res.mean()), 5),
    )
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name), None
