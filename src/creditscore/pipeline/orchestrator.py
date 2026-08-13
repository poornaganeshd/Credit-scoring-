"""The end-to-end training run.

Stages, in order:

1. Build the base population (real GMSC file if present, generative otherwise).
2. Simulate consented behavioural streams and engineer the fourteen features.
3. Split 70/15/15, stratified, with the test fold sealed.
4. Train Logistic Regression, Random Forest and XGBoost; select a champion on
   validation AUC-ROC.
5. Audit fairness on **validation**. If a dimension breaches either the 80%
   rule or the equalised-odds tolerance, walk a two-stage mitigation ladder:
   Kamiran-Calders reweighing first, then proxy-feature suppression if the
   breach survives it.
6. Accept a stage only if the validation AUC cost stays inside the configured
   budget; otherwise keep the unmitigated model and record the breach rather
   than hiding it.
7. Evaluate everything once on the sealed test fold, compute SHAP, write the
   report and figures, and persist the champion artefact.

The ordering matters: **every decision is made on validation, every published
number comes from test.** Choosing the mitigated model on its test score would
be exactly the leak the held-out fold exists to prevent.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from creditscore.config import AppConfig
from creditscore.data.base import build_base_population
from creditscore.data.simulator import simulate_population
from creditscore.data.splits import Dataset, make_splits
from creditscore.evaluation import plots
from creditscore.evaluation.metrics import (
    ClassificationMetrics,
    calibration_table,
    compute_metrics,
    decile_lift_table,
)
from creditscore.evaluation.report import (
    RunReport,
    fairness_payload,
    metrics_payload,
    write_markdown,
)
from creditscore.explainability.shap_engine import (
    GlobalImportance,
    ShapEngine,
    build_background,
    build_feature_reference,
)
from creditscore.fairness.metrics import (
    FairnessResult,
    audit_all,
    breach_summary,
    breaching_attributes,
)
from creditscore.fairness.mitigation import (
    compute_reweighing,
    proxy_associations,
    select_proxy_features,
)
from creditscore.features.definitions import MODEL_COLUMNS, display_label
from creditscore.logging import get_logger
from creditscore.models.factory import DISPLAY_NAMES, MODEL_KINDS, ModelKind
from creditscore.models.registry import ModelArtifact, metadata_from_run
from creditscore.models.train import TrainedModel, select_champion, train_all, train_model
from creditscore.scoring.scorecard import Scorecard

log = get_logger(__name__)

ANALYSIS_FRAME = "analysis_frame.parquet"


@dataclass(slots=True)
class PipelineResult:
    """Handles to everything a run produced."""

    report: RunReport
    artifact: ModelArtifact
    artifact_path: Path
    dataset: Dataset
    models: dict[ModelKind, TrainedModel]
    champion: TrainedModel
    frame: pd.DataFrame


def build_analysis_frame(cfg: AppConfig, *, cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Build (or reuse) the engineered analysis frame.

    The cache is keyed on the configuration fingerprint, not merely on the row
    count: changing a calibration constant must produce different data, and a
    cache that silently survives that change would make every downstream metric
    a lie about the config that appears to have produced it.
    """
    cached = cfg.project.data_dir / "processed" / ANALYSIS_FRAME
    stamp = cached.with_suffix(".fingerprint")
    fingerprint = cfg.fingerprint()

    if cache and cached.exists() and stamp.exists():
        recorded, _, source = stamp.read_text().strip().partition(" ")
        if recorded == fingerprint:
            frame = pd.read_parquet(cached)
            log.info("analysis_frame.reused", path=str(cached), rows=len(frame))
            return frame, source or "cached"
        log.info("analysis_frame.cache_stale", reason="configuration fingerprint changed")

    population = build_base_population(cfg)
    frame = simulate_population(population, cfg)
    if cache:
        cached.parent.mkdir(parents=True, exist_ok=True)
        try:
            frame.to_parquet(cached, index=False)
            stamp.write_text(f"{fingerprint} {population.source}\n")
        except (ImportError, ValueError) as exc:  # pragma: no cover - no parquet engine
            log.warning("analysis_frame.cache_failed", error=str(exc))
    return frame, population.source


MITIGATED_SUFFIX = "__mitigated"


def _mitigated_key(kind: ModelKind) -> str:
    """Registry key for the reweighted variant of a model family."""
    return f"{kind}{MITIGATED_SUFFIX}"


def _display_name(kind: str) -> str:
    """Human-readable label for any registry key, mitigated variants included."""
    if kind.endswith(MITIGATED_SUFFIX):
        base = kind[: -len(MITIGATED_SUFFIX)]
        return f"{DISPLAY_NAMES.get(base, base)} (fairness-mitigated)"
    return DISPLAY_NAMES.get(kind, kind)


def _operating_threshold(cfg: AppConfig) -> float:
    """The probability cut-off the lending policy actually uses.

    Fairness must be audited at the threshold that decides real applications,
    not at an abstract 0.5 no product ever uses.
    """
    return float(cfg.policy.approval_max_pd)


def _evaluate(model: TrainedModel, dataset: Dataset, threshold: float) -> ClassificationMetrics:
    proba = model.predict_proba(dataset.test.X)
    return compute_metrics(dataset.test.y.to_numpy(), proba, threshold=threshold)


def _audit(
    model: TrainedModel, dataset: Dataset, cfg: AppConfig, fold: str
) -> dict[str, FairnessResult]:
    target = getattr(dataset, fold)
    proba = model.predict_proba(target.X)
    return audit_all(
        target.y.to_numpy(),
        proba,
        target.attributes,
        cfg.fairness,
        threshold=_operating_threshold(cfg),
    )


def _stage_outcome(
    baseline: TrainedModel,
    candidate: TrainedModel,
    dataset: Dataset,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Score one mitigation attempt on validation: fairness gain and AUC cost."""
    audit = _audit(candidate, dataset, cfg, "validation")
    before = baseline.validation_metrics.roc_auc
    after = candidate.validation_metrics.roc_auc
    degradation = before - after
    remaining = breaching_attributes(audit)
    return {
        "validation_auc_before": round(before, 5),
        "validation_auc_after": round(after, 5),
        "validation_auc_degradation": round(degradation, 5),
        "within_budget": degradation <= cfg.fairness.mitigation.max_auc_degradation,
        "remaining_breaches": remaining,
        "resolved": not remaining,
        "disparate_impact": {k: round(v.disparate_impact, 4) for k, v in audit.items()},
        "equalized_odds": {k: round(v.equalized_odds_difference, 4) for k, v in audit.items()},
    }


def _mitigate(
    champion: TrainedModel,
    dataset: Dataset,
    cfg: AppConfig,
    breaches: list[str],
) -> tuple[TrainedModel | None, dict[str, Any]]:
    """Two-stage mitigation ladder, each stage evaluated on validation.

    **Stage 1 — reweighing** (Kamiran & Calders). What the paper specifies, and
    the right tool when a group's disparity comes from a different base rate.

    **Stage 2 — proxy suppression.** Reweighing is a no-op when groups already
    default at the same rate: every cell weight is ~1.0 and the audit does not
    move. When stage 1 leaves the breach standing, the disparity is coming
    through the *features* — some of them encode group membership because that
    group's behaviour is measured worse — so the offending features are
    neutralised inside the pipeline and the model refitted.

    A stage is only adopted if it stays inside the AUC budget, and the ladder
    stops at the first stage that clears the audit. If none does, the best
    in-budget candidate is kept and the residual breach is reported.
    """
    budget = cfg.fairness.mitigation.max_auc_degradation
    summary: dict[str, Any] = {
        "method": cfg.fairness.mitigation.method,
        "attributes_targeted": breaches,
        "budget": budget,
        "stages": {},
    }

    # --- stage 1: reweighing ------------------------------------------------
    weights = compute_reweighing(dataset.train.y, dataset.train.attributes, breaches)
    reweighted = train_model(champion.kind, dataset, cfg, sample_weight=weights.weights)
    stage1 = _stage_outcome(champion, reweighted, dataset, cfg)
    stage1["weight_stats"] = weights.describe()
    summary["stages"]["reweighing"] = stage1
    log.info(
        "mitigation.stage",
        stage="reweighing",
        **{k: v for k, v in stage1.items() if k != "weight_stats"},
    )

    if stage1["resolved"] and stage1["within_budget"]:
        summary.update(
            {"accepted": True, "accepted_stage": "reweighing", "suppressed_features": []}
        )
        return reweighted, summary

    # --- stage 2: proxy suppression -----------------------------------------
    proxy_cfg = cfg.fairness.mitigation.proxy_suppression
    if not proxy_cfg.enabled:
        summary["reason"] = (
            "Reweighing did not clear the audit and proxy suppression is disabled; "
            "the residual breach is reported rather than hidden."
        )
    else:
        associations = proxy_associations(dataset.train.X, dataset.train.attributes, breaches)
        proxies = select_proxy_features(
            associations,
            proxy_cfg.association_threshold,
            max_features=proxy_cfg.max_features,
        )
        summary["proxy_associations"] = {
            k: round(v, 4) for k, v in sorted(associations.items(), key=lambda kv: -kv[1])
        }
        summary["proxy_features_identified"] = proxies

        if not proxies:
            summary["reason"] = (
                "Reweighing did not clear the audit and no feature exceeded the proxy "
                f"association threshold of {proxy_cfg.association_threshold}. The residual "
                "breach is reported rather than hidden."
            )
        else:
            suppressed = train_model(
                champion.kind,
                dataset,
                cfg,
                sample_weight=weights.weights,
                suppress_features=proxies,
            )
            stage2 = _stage_outcome(champion, suppressed, dataset, cfg)
            stage2["suppressed_features"] = proxies
            summary["stages"]["proxy_suppression"] = stage2
            log.info("mitigation.stage", stage="proxy_suppression", **stage2)

            if stage2["within_budget"]:
                summary.update(
                    {
                        "accepted": True,
                        "accepted_stage": "proxy_suppression",
                        "suppressed_features": proxies,
                    }
                )
                if not stage2["resolved"]:
                    summary["reason"] = (
                        "Proxy suppression reduced but did not eliminate the breach on "
                        f"{', '.join(stage2['remaining_breaches'])}. Adopted anyway: it is a "
                        "strict improvement within budget, and the residual gap is reported."
                    )
                return suppressed, summary
            summary["reason"] = (
                f"Proxy suppression cost {stage2['validation_auc_degradation']:.4f} AUC, above "
                f"the budget of {budget:.4f}."
            )

    # --- fall back on stage 1 if it was at least in budget --------------------
    if stage1["within_budget"]:
        summary.update(
            {
                "accepted": True,
                "accepted_stage": "reweighing",
                "suppressed_features": [],
                "reason": summary.get("reason", "")
                + " Retained the reweighted model, which stayed within budget but did not "
                "clear the audit.",
            }
        )
        return reweighted, summary

    summary["accepted"] = False
    summary["reason"] = (
        f"No mitigation stayed within the AUC budget of {budget:.4f}; the unmitigated model "
        "is retained and the breach is reported rather than hidden."
    )
    log.warning("mitigation.rejected", reason=summary["reason"])
    return None, summary


def _figures(
    cfg: AppConfig,
    dataset: Dataset,
    models: dict[ModelKind, TrainedModel],
    champion: TrainedModel,
    importance: GlobalImportance,
    fairness_before: dict[str, FairnessResult],
    fairness_after: dict[str, FairnessResult],
    lift: list[dict[str, float]],
    calibration: list[dict[str, float]],
) -> dict[str, str]:
    figures_dir = cfg.project.figures_dir
    figures: dict[str, str] = {}
    y_test = dataset.test.y.to_numpy()

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    aucs: dict[str, float] = {}
    # Only the three base families are plotted. A mitigated variant is the same
    # family refitted; drawing it as a fourth curve would imply a fourth model
    # and would also exceed this palette's colour-vision-safe series limit. The
    # mitigated model's effect is shown in the fairness figure, where it belongs.
    for kind in [k for k in MODEL_KINDS if k in models]:
        proba = models[kind].predict_proba(dataset.test.X)
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[DISPLAY_NAMES[kind]] = (fpr, tpr)
        aucs[DISPLAY_NAMES[kind]] = float(compute_metrics(y_test, proba).roc_auc)
    figures["roc_curves"] = str(plots.roc_curves(curves, aucs, figures_dir / "roc_curves.png"))

    champion_proba = champion.predict_proba(dataset.test.X)
    figures["ks_curve"] = str(
        plots.ks_curve(y_test, champion_proba, figures_dir / "ks_curve.png", champion.display_name)
    )
    figures["calibration"] = str(
        plots.calibration_curve(calibration, figures_dir / "calibration.png", champion.display_name)
    )
    figures["global_importance"] = str(
        plots.global_importance(
            importance.ranking(),
            {name: display_label(name) for name in MODEL_COLUMNS},
            figures_dir / "shap_global_importance.png",
        )
    )
    if fairness_before:
        dimensions = list(fairness_before)
        figures["fairness"] = str(
            plots.fairness_comparison(
                [d.replace("_", " ") for d in dimensions],
                [fairness_before[d].disparate_impact for d in dimensions],
                (
                    [fairness_after[d].disparate_impact for d in dimensions]
                    if fairness_after
                    else None
                ),
                cfg.fairness.disparate_impact_floor,
                figures_dir / "fairness_disparate_impact.png",
            )
        )

    scorecard = Scorecard.from_config(cfg.scorecard)
    figures["score_distribution"] = str(
        plots.score_distribution(
            scorecard.score(champion_proba), y_test, figures_dir / "score_distribution.png"
        )
    )
    figures["decile_lift"] = str(plots.decile_lift(lift, figures_dir / "risk_bands.png"))
    return figures


def run_pipeline(cfg: AppConfig, *, cache_data: bool = True) -> PipelineResult:
    """Execute the full training, evaluation, audit and packaging run."""
    started = time.perf_counter()
    cfg.ensure_dirs()
    run_id = uuid.uuid4().hex[:12]
    log.info("pipeline.start", run_id=run_id, fingerprint=cfg.fingerprint()[:16])

    frame, data_source = build_analysis_frame(cfg, cache=cache_data)
    dataset = make_splits(frame, cfg)
    threshold = _operating_threshold(cfg)

    models = train_all(dataset, cfg)
    champion = select_champion(models, cfg)

    # --- fairness: detect on validation, so the test fold stays sealed -------
    validation_audit = _audit(champion, dataset, cfg, "validation")
    breaches = breaching_attributes(validation_audit)
    mitigation_summary: dict[str, Any] = {
        "triggered": bool(breaches),
        "breaching_dimensions": breaches,
        "failed_tests": breach_summary(validation_audit),
        "detected_on": "validation",
    }
    unmitigated = champion
    if breaches and cfg.fairness.mitigation.enabled:
        mitigated, summary = _mitigate(champion, dataset, cfg, breaches)
        mitigation_summary.update(summary)
        if mitigated is not None:
            champion = mitigated
            models = {**models, _mitigated_key(mitigated.kind): mitigated}
    elif breaches:
        mitigation_summary["reason"] = "mitigation disabled in configuration"

    # --- sealed test fold, touched once -------------------------------------
    model_metrics = {
        _display_name(kind): metrics_payload(
            model.validation_metrics, _evaluate(model, dataset, threshold)
        )
        for kind, model in models.items()
    }
    champion_test = _evaluate(champion, dataset, threshold)
    champion_proba = champion.predict_proba(dataset.test.X)
    y_test = dataset.test.y.to_numpy()

    fairness_before = audit_all(
        y_test,
        unmitigated.predict_proba(dataset.test.X),
        dataset.test.attributes,
        cfg.fairness,
        threshold=threshold,
    )
    fairness_after: dict[str, FairnessResult] = {}
    if champion is not unmitigated:
        fairness_after = audit_all(
            y_test, champion_proba, dataset.test.attributes, cfg.fairness, threshold=threshold
        )

    # --- explainability ------------------------------------------------------
    background = build_background(dataset.train.X, cfg)
    reference = build_feature_reference(dataset.train.X)
    shap_engine = ShapEngine(champion.raw_estimator, background)
    importance = shap_engine.explain_global(dataset.test.X, sample=cfg.explainability.global_sample)

    # When mitigation changed the model, the *pre*-mitigation ranking is what
    # shows which features the disparity was travelling through. Reporting only
    # the post-mitigation ranking would hide the finding that motivated the
    # intervention.
    importance_unmitigated: dict[str, Any] = {}
    if champion is not unmitigated:
        importance_unmitigated = (
            ShapEngine(unmitigated.raw_estimator, background)
            .explain_global(dataset.test.X, sample=cfg.explainability.global_sample)
            .to_dict()
        )

    lift = decile_lift_table(y_test, champion_proba)
    calibration = calibration_table(y_test, champion_proba)

    figures = _figures(
        cfg,
        dataset,
        models,
        champion,
        importance,
        fairness_before,
        fairness_after,
        lift,
        calibration,
    )

    # --- persist -------------------------------------------------------------
    metadata = metadata_from_run(
        cfg,
        model_kind=champion.kind,
        display_name=champion.display_name,
        best_params=champion.best_params,
        calibrated=champion.calibrated,
        decision_threshold=threshold,
        training_rows=len(dataset.train),
        training_default_rate=dataset.train.default_rate,
        data_source=data_source,
        metrics=champion_test.to_dict(),
        fairness=fairness_payload(fairness_after or fairness_before),
        mitigation=mitigation_summary,
        notes=(
            "Behavioural features are simulated against published NPCI/RBI aggregate statistics. "
            "Decision support only; not an autonomous approval system."
        ),
    )
    artifact = ModelArtifact(
        estimator=champion.estimator,
        raw_estimator=champion.raw_estimator,
        metadata=metadata,
        background=background,
        feature_reference=reference,
    )
    artifact_path = artifact.save(cfg.project.models_dir / "champion.joblib")

    report = RunReport(
        run_id=run_id,
        config_fingerprint=cfg.fingerprint(),
        data_source=data_source,
        dataset_summary=dataset.summary(),
        model_metrics=model_metrics,
        champion=(
            _display_name(_mitigated_key(champion.kind))
            if champion is not unmitigated
            else champion.display_name
        ),
        champion_test_metrics=champion_test.to_dict(),
        global_importance=importance.to_dict(),
        global_importance_unmitigated=importance_unmitigated,
        fairness_before=fairness_payload(fairness_before),
        fairness_after=fairness_payload(fairness_after),
        mitigation=mitigation_summary,
        lift_table=lift,
        calibration_table=calibration,
        figures=figures,
        runtime_seconds=time.perf_counter() - started,
    )
    report.write_json(cfg.project.reports_dir / "run_report.json")
    write_markdown(report, cfg.project.reports_dir / "run_report.md")

    log.info(
        "pipeline.done",
        run_id=run_id,
        champion=champion.kind,
        **{k: round(v, 5) for k, v in champion_test.headline().items()},
        seconds=round(report.runtime_seconds, 1),
    )
    return PipelineResult(
        report=report,
        artifact=artifact,
        artifact_path=artifact_path,
        dataset=dataset,
        models=models,
        champion=champion,
        frame=frame,
    )


__all__ = ["MODEL_KINDS", "PipelineResult", "build_analysis_frame", "run_pipeline"]
