"""Run reports: a machine-readable JSON record and a human-readable Markdown one.

The JSON record is the audit artefact — it is what a model-risk reviewer diffs
between releases. The Markdown is what a person reads, and it is written to
mirror the structure of the paper (model comparison, SHAP ranking, fairness
audit before and after mitigation) so results can be checked against it
directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from creditscore.evaluation.metrics import ClassificationMetrics
from creditscore.fairness.metrics import FairnessResult
from creditscore.logging import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class RunReport:
    """Everything one end-to-end run produced."""

    run_id: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    config_fingerprint: str = ""
    data_source: str = ""
    dataset_summary: dict[str, Any] = field(default_factory=dict)
    model_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    champion: str = ""
    champion_test_metrics: dict[str, Any] = field(default_factory=dict)
    global_importance: dict[str, Any] = field(default_factory=dict)
    global_importance_unmitigated: dict[str, Any] = field(default_factory=dict)
    fairness_before: dict[str, Any] = field(default_factory=dict)
    fairness_after: dict[str, Any] = field(default_factory=dict)
    mitigation: dict[str, Any] = field(default_factory=dict)
    lift_table: list[dict[str, float]] = field(default_factory=list)
    calibration_table: list[dict[str, float]] = field(default_factory=list)
    figures: dict[str, str] = field(default_factory=dict)
    runtime_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "config_fingerprint": self.config_fingerprint,
            "data_source": self.data_source,
            "dataset_summary": self.dataset_summary,
            "model_metrics": self.model_metrics,
            "champion": self.champion,
            "champion_test_metrics": self.champion_test_metrics,
            "global_importance": self.global_importance,
            "global_importance_unmitigated": self.global_importance_unmitigated,
            "fairness_before": self.fairness_before,
            "fairness_after": self.fairness_after,
            "mitigation": self.mitigation,
            "lift_table": self.lift_table,
            "calibration_table": self.calibration_table,
            "figures": self.figures,
            "runtime_seconds": self.runtime_seconds,
        }

    def write_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        log.info("report.json_written", path=str(path))
        return path


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return "n/a" if value != value else f"{value:.{digits}f}"
    return str(value)


def _escape(cell: str) -> str:
    """Pipes inside a cell would end the column; Markdown needs them escaped."""
    return cell.replace("|", "\\|")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    headers = [_escape(h) for h in headers]
    rows = [[_escape(cell) for cell in row] for row in rows]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def render_markdown(report: RunReport) -> str:
    """Render the run report as Markdown."""
    parts: list[str] = []
    parts.append("# Behavioural Credit Scoring — run report\n")
    parts.append(
        f"- **Run id**: `{report.run_id}`\n"
        f"- **Generated**: {report.created_at}\n"
        f"- **Config fingerprint**: `{report.config_fingerprint[:16]}…`\n"
        f"- **Base data source**: `{report.data_source}`\n"
        f"- **Runtime**: {report.runtime_seconds:.1f}s\n"
    )

    if report.dataset_summary:
        rows = [
            [fold, _fmt(stats.get("n"), 0), _fmt(stats.get("default_rate"), 5)]
            for fold, stats in report.dataset_summary.items()
        ]
        parts.append("## Dataset\n")
        parts.append(_table(["Fold", "Rows", "Default rate"], rows) + "\n")

    if report.model_metrics:
        parts.append("## Table 1 — Model comparison (held-out test fold)\n")
        rows = []
        for name, payload in report.model_metrics.items():
            test = payload.get("test", {})
            rows.append(
                [
                    name,
                    _fmt(test.get("roc_auc")),
                    _fmt(test.get("ks_statistic")),
                    _fmt(test.get("gini")),
                    _fmt(test.get("average_precision")),
                    _fmt(test.get("brier_score"), 5),
                ]
            )
        parts.append(
            _table(
                ["Model", "AUC-ROC", "KS statistic", "Gini", "PR-AUC", "Brier"],
                rows,
            )
            + "\n"
        )
        parts.append(f"**Champion**: {report.champion}\n")

    if report.global_importance.get("ranking"):
        parts.append("## Global SHAP feature importance\n")
        rows = [
            [
                str(entry["rank"]),
                entry["label"],
                _fmt(entry["mean_abs_shap"], 5),
                "yes"
                if entry.get("direction_matches_prior")
                else ("—" if entry.get("direction_matches_prior") is None else "no"),
            ]
            for entry in report.global_importance["ranking"]
        ]
        parts.append(
            _table(["Rank", "Feature", "Mean |SHAP|", "Direction matches prior"], rows) + "\n"
        )

    if report.global_importance_unmitigated.get("ranking"):
        parts.append("### Global SHAP importance before mitigation\n")
        parts.append(
            "The ranking the mitigation was responding to. Features that rank highly here "
            "but are absent below are the proxy channels that were closed.\n"
        )
        rows = [
            [str(entry["rank"]), entry["label"], _fmt(entry["mean_abs_shap"], 5)]
            for entry in report.global_importance_unmitigated["ranking"][:10]
        ]
        parts.append(_table(["Rank", "Feature", "Mean |SHAP|"], rows) + "\n")

    if report.fairness_before:
        parts.append("## Table 2 — Fairness audit\n")
        rows = []
        for dimension, before in report.fairness_before.items():
            after = report.fairness_after.get(dimension, {})
            rows.append(
                [
                    dimension,
                    _fmt(before.get("disparate_impact"), 3),
                    _fmt(after.get("disparate_impact"), 3) if after else "—",
                    _fmt(before.get("equalized_odds_difference"), 3),
                    _fmt(after.get("equalized_odds_difference"), 3) if after else "—",
                    "pass" if before.get("passes_disparate_impact") else "FAIL",
                    ("pass" if after.get("passes_disparate_impact") else "FAIL") if after else "—",
                ]
            )
        parts.append(
            _table(
                [
                    "Dimension",
                    "DI before",
                    "DI after",
                    "Eq. odds before",
                    "Eq. odds after",
                    "80% rule before",
                    "80% rule after",
                ],
                rows,
            )
            + "\n"
        )

    if report.mitigation:
        parts.append("### Mitigation\n")
        for key, value in report.mitigation.items():
            parts.append(f"- **{key}**: {value}")
        parts.append("")

    if report.lift_table:
        parts.append("## Risk-band separation\n")
        rows = [
            [
                str(int(r["band"])),
                str(int(r["n"])),
                _fmt(r["default_rate"], 4),
                _fmt(r["lift"], 2),
                _fmt(r["cumulative_capture"], 3),
            ]
            for r in report.lift_table
        ]
        parts.append(
            _table(["Band", "n", "Default rate", "Lift", "Cumulative capture"], rows) + "\n"
        )

    if report.figures:
        parts.append("## Figures\n")
        for name, path in report.figures.items():
            parts.append(f"- `{name}`: `{path}`")
        parts.append("")

    parts.append(
        "---\n\n"
        "> Behavioural features in this run are simulated against published NPCI/RBI aggregate "
        "statistics; see `docs/data_card.md`. Metrics measure the pipeline's ability to recover "
        "signal from that generative process and are not evidence about real borrower "
        "populations. Replace the base dataset and behavioural streams with institutional data "
        "before drawing operational conclusions.\n"
    )
    return "\n".join(parts)


def write_markdown(report: RunReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report))
    log.info("report.markdown_written", path=str(path))
    return path


def metrics_payload(
    validation: ClassificationMetrics, test: ClassificationMetrics
) -> dict[str, Any]:
    return {"validation": validation.to_dict(), "test": test.to_dict()}


def fairness_payload(results: dict[str, FairnessResult]) -> dict[str, Any]:
    return {name: result.to_dict() for name, result in results.items()}
