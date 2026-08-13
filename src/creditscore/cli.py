"""Command line interface.

Every operation the project supports is reachable from here, so a run is always
reproducible from a shell history:

.. code-block:: console

    creditscore train                 # full pipeline: data, models, audit, artefact
    creditscore evaluate              # re-evaluate the saved champion
    creditscore score --demo          # score a simulated applicant end to end
    creditscore audit-fairness        # re-run the fairness audit on the test fold
    creditscore serve                 # start the scoring API
    creditscore dashboard             # start the Streamlit console
    creditscore config-show           # resolved configuration and its fingerprint
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from creditscore.config import AppConfig
from creditscore.logging import configure_logging, get_logger

app = typer.Typer(
    name="creditscore",
    help="Behavioural credit scoring for underbanked populations.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
log = get_logger(__name__)

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to config.yaml.", show_default=False),
]


def _load(config: Path | None) -> AppConfig:
    cfg = AppConfig.load(config)
    configure_logging(cfg.logging.level, cfg.logging.json_output)
    return cfg


def _metrics_table(title: str, rows: dict[str, dict[str, float]]) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("Model")
    for column in ("AUC-ROC", "KS", "Gini", "PR-AUC", "Brier"):
        table.add_column(column, justify="right")
    for name, metrics in rows.items():
        table.add_row(
            name,
            f"{metrics.get('roc_auc', float('nan')):.4f}",
            f"{metrics.get('ks_statistic', float('nan')):.4f}",
            f"{metrics.get('gini', float('nan')):.4f}",
            f"{metrics.get('average_precision', float('nan')):.4f}",
            f"{metrics.get('brier_score', float('nan')):.5f}",
        )
    return table


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def train(
    config: ConfigOption = None,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Regenerate the analysis frame from scratch.")
    ] = False,
    n_applicants: Annotated[
        int | None, typer.Option("--n", help="Override the simulated population size.")
    ] = None,
) -> None:
    """Run the full pipeline and persist the champion artefact."""
    from creditscore.pipeline.orchestrator import run_pipeline

    cfg = _load(config)
    if n_applicants is not None:
        cfg = cfg.model_copy(
            update={"data": cfg.data.model_copy(update={"n_applicants": n_applicants})}
        )

    result = run_pipeline(cfg, cache_data=not no_cache)
    report = result.report

    console.print(
        _metrics_table(
            "Table 1 — model comparison (held-out test fold)",
            {name: payload["test"] for name, payload in report.model_metrics.items()},
        )
    )

    if report.fairness_before:
        table = Table(title="Table 2 — fairness audit", title_justify="left", header_style="bold")
        table.add_column("Dimension")
        table.add_column("DI before", justify="right")
        table.add_column("DI after", justify="right")
        table.add_column("80% rule", justify="right")
        for dimension, before in report.fairness_before.items():
            after = report.fairness_after.get(dimension)
            final = after or before
            table.add_row(
                dimension,
                f"{before['disparate_impact']:.3f}",
                f"{after['disparate_impact']:.3f}" if after else "—",
                "[green]pass[/green]" if final["passes_disparate_impact"] else "[red]FAIL[/red]",
            )
        console.print(table)

    console.print(
        Panel(
            f"Champion: [bold]{report.champion}[/bold]\n"
            f"Artefact: {result.artifact_path}\n"
            f"Report:   {cfg.project.reports_dir / 'run_report.md'}\n"
            f"Figures:  {cfg.project.figures_dir}\n"
            f"Runtime:  {report.runtime_seconds:.1f}s",
            title="Done",
            border_style="green",
        )
    )


@app.command()
def evaluate(
    config: ConfigOption = None,
    model: Annotated[Path | None, typer.Option("--model", help="Artefact path.")] = None,
) -> None:
    """Print the metrics recorded in a saved artefact."""
    from creditscore.models.registry import ModelArtifact

    cfg = _load(config)
    artifact = ModelArtifact.load(model or cfg.service.model_path)
    meta = artifact.metadata

    console.print(
        _metrics_table(f"{meta.display_name} — test fold", {meta.display_name: meta.metrics})
    )
    console.print(
        Panel(
            f"Built:       {meta.created_at}\n"
            f"Git commit:  {meta.git_commit or 'unknown'}\n"
            f"Config hash: {meta.config_fingerprint[:16]}…\n"
            f"Data source: {meta.data_source}\n"
            f"Calibrated:  {meta.calibrated}\n"
            f"Threshold:   {meta.decision_threshold:.3f}",
            title="Artefact provenance",
            border_style="blue",
        )
    )


@app.command("audit-fairness")
def audit_fairness(
    config: ConfigOption = None,
    model: Annotated[Path | None, typer.Option("--model", help="Artefact path.")] = None,
) -> None:
    """Re-run the fairness audit on the held-out test fold."""
    from creditscore.data.splits import make_splits
    from creditscore.fairness.metrics import audit_all
    from creditscore.models.registry import ModelArtifact
    from creditscore.pipeline.orchestrator import build_analysis_frame

    cfg = _load(config)
    artifact = ModelArtifact.load(model or cfg.service.model_path)
    frame, _ = build_analysis_frame(cfg, cache=True)
    dataset = make_splits(frame, cfg)

    proba = artifact.estimator.predict_proba(dataset.test.X)[:, 1]
    results = audit_all(
        dataset.test.y.to_numpy(),
        proba,
        dataset.test.attributes,
        cfg.fairness,
        threshold=artifact.metadata.decision_threshold,
    )

    table = Table(title="Fairness audit — test fold", title_justify="left", header_style="bold")
    for column in ("Dimension", "DI", "SPD", "Equal opp.", "Eq. odds", "80% rule"):
        table.add_column(column, justify="left" if column == "Dimension" else "right")
    for name, result in results.items():
        table.add_row(
            name,
            f"{result.disparate_impact:.3f}",
            f"{result.statistical_parity_difference:+.3f}",
            f"{result.equal_opportunity_difference:+.3f}",
            f"{result.equalized_odds_difference:.3f}",
            "[green]pass[/green]" if result.passes_disparate_impact else "[red]FAIL[/red]",
        )
    console.print(table)
    raise typer.Exit(code=0 if all(r.passes_disparate_impact for r in results.values()) else 1)


@app.command()
def score(
    config: ConfigOption = None,
    model: Annotated[Path | None, typer.Option("--model", help="Artefact path.")] = None,
    demo: Annotated[bool, typer.Option("--demo", help="Score a simulated applicant.")] = False,
    input_file: Annotated[
        Path | None, typer.Option("--input", help="JSON file holding an ApplicantRecord.")
    ] = None,
    discipline: Annotated[
        float, typer.Option("--discipline", help="Demo applicant's latent discipline.")
    ] = 0.0,
    as_json: Annotated[bool, typer.Option("--json", help="Emit raw JSON.")] = False,
) -> None:
    """Score one applicant end to end, with explanation and recommendations."""
    from creditscore.data.simulator import simulate_applicant_record
    from creditscore.schemas import ApplicantRecord
    from creditscore.scoring.engine import ScoringEngine

    cfg = _load(config)
    engine = ScoringEngine.from_path(model or cfg.service.model_path, cfg)

    if input_file is not None:
        record = ApplicantRecord.model_validate_json(input_file.read_text())
    elif demo:
        record = simulate_applicant_record(cfg, discipline=discipline, seed=7)
    else:
        console.print("[red]Provide --demo or --input.[/red]")
        raise typer.Exit(code=2)

    assessment = engine.assess_record(record)
    if as_json:
        console.print_json(json.dumps(assessment.to_dict(), default=str))
        return

    outcome = assessment.outcome
    colour = {"APPROVE": "green", "REFER": "yellow", "DECLINE": "red"}[outcome.decision.value]
    console.print(
        Panel(
            f"Score        [bold]{outcome.score}[/bold] / 1000\n"
            f"Risk tier    {outcome.risk_tier}\n"
            f"P(default)   {outcome.probability_of_default:.2%}\n"
            f"Decision     [{colour}]{outcome.decision.value}[/{colour}]\n"
            f"Streams      {', '.join(assessment.data_streams_available)}",
            title=f"Applicant {assessment.applicant_id}",
            border_style=colour,
        )
    )
    if outcome.offer:
        console.print(
            f"  Offer: ₹{outcome.offer.eligible_amount_inr:,.0f} over "
            f"{outcome.offer.tenure_months} months at "
            f"{outcome.offer.indicative_annual_rate:.1%} "
            f"(EMI ₹{outcome.offer.estimated_emi_inr:,.0f}, "
            f"limited by {outcome.offer.binding_constraint.replace('_', ' ')})"
        )
    for reason in outcome.reasons:
        console.print(f"  • {reason}")

    if assessment.explanation:
        table = Table(title="Top contributions", title_justify="left", header_style="bold")
        table.add_column("Feature")
        table.add_column("Value", justify="right")
        table.add_column("SHAP", justify="right")
        table.add_column("Effect")
        for item in assessment.explanation.top(cfg.explainability.top_k_local):
            table.add_row(
                item.label,
                f"{item.value:.4g}",
                f"{item.shap_value:+.4f}",
                "[green]lowers risk[/green]" if item.helps else "[red]raises risk[/red]",
            )
        console.print(table)

    if assessment.adverse_action_reasons:
        console.print("\n[bold]Principal reasons for this outcome[/bold]")
        for reason in assessment.adverse_action_reasons:
            console.print(f"  • {reason}")

    if assessment.recommendations:
        console.print("\n[bold]How to improve this score[/bold]")
        for rec in assessment.recommendations:
            console.print(f"  [green]+{rec.estimated_score_gain}[/green] pts — {rec.label}")
            console.print(f"      {rec.action}")

    if assessment.fairness_advisory:
        console.print(f"\n[yellow]Fairness advisory:[/yellow] {assessment.fairness_advisory}")


@app.command()
def serve(
    config: ConfigOption = None,
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port")] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Auto-reload on code change.")] = False,
) -> None:
    """Start the scoring API."""
    import uvicorn

    cfg = _load(config)
    uvicorn.run(
        "creditscore.service.app:app",
        host=host or cfg.service.host,
        port=port or cfg.service.port,
        reload=reload,
        log_config=None,
    )


@app.command()
def dashboard(
    port: Annotated[int, typer.Option("--port")] = 8501,
) -> None:
    """Start the Streamlit loan-officer console."""
    target = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(target),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        check=False,
    )


@app.command("config-show")
def config_show(config: ConfigOption = None) -> None:
    """Print the resolved configuration and its fingerprint."""
    cfg = _load(config)
    console.print_json(json.dumps(cfg.model_dump(mode="json"), default=str))
    console.print(f"\n[bold]Fingerprint:[/bold] {cfg.fingerprint()}")


@app.command("simulate-data")
def simulate_data(
    config: ConfigOption = None,
    n: Annotated[int | None, typer.Option("--n", help="Population size.")] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Output parquet path.")] = None,
) -> None:
    """Generate the analysis frame without training anything."""
    from creditscore.data.base import build_base_population
    from creditscore.data.simulator import simulate_population

    cfg = _load(config)
    if n is not None:
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"n_applicants": n})})

    frame = simulate_population(build_base_population(cfg), cfg)
    destination = out or cfg.project.data_dir / "processed" / "analysis_frame.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
    console.print(f"Wrote {len(frame):,} rows to {destination}")


if __name__ == "__main__":  # pragma: no cover
    app()
