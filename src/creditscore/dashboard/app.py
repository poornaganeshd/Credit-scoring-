"""Loan-officer console.

Three views, each answering a question a different person actually asks:

* **Assess** — the loan officer: what is this applicant's score, why, and what
  would change it?
* **Model** — the model-risk reviewer: what is deployed, how does it perform,
  what did the fairness audit find?
* **Portfolio** — the credit committee: how does the book separate by risk band?

Run with ``creditscore dashboard`` (or ``streamlit run`` on this file).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from creditscore.config import AppConfig
from creditscore.data.simulator import simulate_applicant_record
from creditscore.features.definitions import FEATURE_SPECS, Direction
from creditscore.schemas import ApplicantRecord, FeatureVector
from creditscore.scoring.engine import Assessment, ScoringEngine

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
STATUS = {"APPROVE": "#0ca30c", "REFER": "#fab219", "DECLINE": "#d03b3b"}

st.set_page_config(
    page_title="Behavioural Credit Scoring",
    page_icon="◧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Resources
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner="Loading model artefact…")
def load_engine(model_path: str) -> ScoringEngine | None:
    cfg = AppConfig.load()
    try:
        return ScoringEngine.from_path(Path(model_path), cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        st.session_state["load_error"] = str(exc)
        return None


@st.cache_data(show_spinner=False)
def load_report(path: str) -> dict[str, Any] | None:
    report_path = Path(path)
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text())


@st.cache_data(show_spinner=False)
def load_config() -> AppConfig:
    return AppConfig.load()


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #


def render_decision(assessment: Assessment) -> None:
    outcome = assessment.outcome
    colour = STATUS[outcome.decision.value]

    left, mid, right = st.columns([1.2, 1, 1])
    left.markdown(
        f"<div style='font-size:0.85rem;color:#52514e'>Behavioural credit score</div>"
        f"<div style='font-size:3.4rem;font-weight:600;line-height:1.05'>{outcome.score}"
        f"<span style='font-size:1.1rem;color:#898781'> / 1000</span></div>",
        unsafe_allow_html=True,
    )
    mid.metric("Probability of default", f"{outcome.probability_of_default:.2%}")
    mid.metric("Risk tier", outcome.risk_tier)
    right.markdown(
        f"<div style='font-size:0.85rem;color:#52514e'>Decision</div>"
        f"<div style='font-size:1.9rem;font-weight:600;color:{colour}'>"
        f"{outcome.decision.value}</div>",
        unsafe_allow_html=True,
    )
    right.caption("Streams used: " + ", ".join(assessment.data_streams_available))

    if outcome.offer:
        offer = outcome.offer
        st.markdown("#### Indicative offer")
        cols = st.columns(4)
        cols[0].metric("Eligible amount", f"₹{offer.eligible_amount_inr:,.0f}")
        cols[1].metric("Tenure", f"{offer.tenure_months} months")
        cols[2].metric("Indicative rate", f"{offer.indicative_annual_rate:.1%} p.a.")
        cols[3].metric("Estimated EMI", f"₹{offer.estimated_emi_inr:,.0f}")
        st.caption(
            f"Limit set by the **{offer.binding_constraint.replace('_', ' ')}** rule. "
            f"FOIR after this offer: {offer.foir_after_offer:.0%}."
        )

    for reason in outcome.reasons:
        st.markdown(f"- {reason}")

    if assessment.fairness_advisory:
        st.warning(assessment.fairness_advisory, icon="⚠")

    if assessment.adverse_action_reasons:
        st.markdown("#### Principal reasons for this outcome")
        for reason in assessment.adverse_action_reasons:
            st.markdown(f"- {reason}")


def render_explanation(assessment: Assessment, top_k: int) -> None:
    if assessment.explanation is None:
        st.info("Explanations were not requested for this assessment.")
        return

    contributions = assessment.explanation.top(top_k)
    frame = pd.DataFrame(
        {
            "Feature": [c.label for c in contributions],
            "Value": [c.value for c in contributions],
            "Contribution": [c.shap_value for c in contributions],
            "Effect": ["Raises risk" if c.shap_value > 0 else "Lowers risk" for c in contributions],
        }
    )

    st.markdown("#### What drove this score")
    st.caption(
        "SHAP contributions in the model's log-odds space. Bars to the right raise "
        "assessed risk; bars to the left lower it. They sum, with the base value, to "
        "the model's output for this applicant."
    )
    chart = frame.set_index("Feature")["Contribution"]
    st.bar_chart(chart, horizontal=True, color=SERIES[0], height=max(240, 44 * len(frame)))
    st.dataframe(
        frame.style.format({"Value": "{:.4g}", "Contribution": "{:+.4f}"}),
        use_container_width=True,
        hide_index=True,
    )


def render_recommendations(assessment: Assessment) -> None:
    if not assessment.recommendations:
        st.success(
            "No improvement actions surfaced: nothing in this applicant's behaviour is "
            "currently pulling the score down enough to be worth acting on."
        )
        return

    st.markdown("#### How this applicant can improve their score")
    st.caption(
        "Each estimate comes from re-scoring the applicant with that one feature moved "
        "to a level comparable applicants already reach — it is the model's own answer, "
        "not an extrapolation."
    )
    for rec in assessment.recommendations:
        with st.container(border=True):
            head, body = st.columns([1, 5])
            head.markdown(
                f"<div style='font-size:1.7rem;font-weight:600;color:{STATUS['APPROVE']}'>"
                f"+{rec.estimated_score_gain}</div>"
                f"<div style='font-size:0.75rem;color:#898781'>points</div>",
                unsafe_allow_html=True,
            )
            body.markdown(f"**{rec.label}** — currently in the {rec.current_percentile_band}")
            body.markdown(rec.action)
            body.caption(f"Modelled move: {rec.current_value:.4g} → {rec.target_value:.4g}")


def assess_view(engine: ScoringEngine, cfg: AppConfig) -> None:
    st.markdown("### Applicant assessment")

    mode = st.radio(
        "Input mode",
        ["Simulated applicant", "Manual feature entry", "Upload applicant record (JSON)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    assessment: Assessment | None = None

    if mode == "Simulated applicant":
        with st.form("simulate"):
            cols = st.columns(4)
            discipline = cols[0].slider(
                "Latent financial discipline",
                -2.5,
                2.5,
                0.0,
                0.1,
                help="Ground truth in the simulation. Higher means genuinely lower risk.",
            )
            income = cols[1].number_input(
                "Monthly income proxy (₹)", 3_000, 500_000, 12_000, step=1_000
            )
            gender = cols[2].selectbox("Gender", ["female", "male"])
            area = cols[3].selectbox("Area", ["rural", "urban"])

            cols = st.columns(4)
            migrant = cols[0].selectbox("Migrant status", ["seasonal_migrant", "settled"])
            has_wallet = cols[1].toggle("Has wallet data", value=True)
            has_utility = cols[2].toggle("Has utility data", value=True)
            seed = cols[3].number_input("Seed", 0, 10_000, 7)

            submitted = st.form_submit_button("Assess applicant", type="primary")

        if submitted:
            record: ApplicantRecord = simulate_applicant_record(
                cfg,
                discipline=discipline,
                monthly_income_inr=float(income),
                gender=gender,
                area=area,
                migrant_status=migrant,
                has_wallet=has_wallet,
                has_utility=has_utility,
                seed=int(seed),
            )
            assessment = engine.assess_record(record)
            with st.expander("Raw consented events behind these features"):
                cols = st.columns(4)
                cols[0].metric("Recharges", len(record.recharges))
                cols[1].metric("Utility bills", len(record.utility_bills))
                cols[2].metric("Wallet transactions", len(record.wallet_transactions))
                cols[3].metric("Location spells", len(record.location_spells))
                st.caption(
                    "Zone-level location only — GPS coordinates are never collected, to "
                    "avoid indirectly encoding caste, religion or neighbourhood class."
                )

    elif mode == "Manual feature entry":
        with st.form("manual"):
            values: dict[str, float] = {}
            columns = st.columns(3)
            for i, spec in enumerate(FEATURE_SPECS):
                arrow = "↑ better" if spec.direction is Direction.HIGHER_IS_BETTER else "↓ better"
                values[spec.name] = columns[i % 3].number_input(
                    f"{spec.label} ({spec.unit}, {arrow})",
                    min_value=float(spec.lo),
                    max_value=float(spec.hi),
                    value=float(spec.neutral),
                    help=spec.description,
                )
            cols = st.columns(3)
            income = cols[0].number_input(
                "Monthly income proxy (₹)", 3_000, 500_000, 12_000, step=1_000
            )
            wallet_missing = cols[1].toggle("Wallet data unavailable", value=False)
            utility_missing = cols[2].toggle("Utility data unavailable", value=False)
            submitted = st.form_submit_button("Assess applicant", type="primary")

        if submitted:
            features = FeatureVector(
                **values,
                wallet_data_missing=float(wallet_missing),
                utility_data_missing=float(utility_missing),
            )
            assessment = engine.assess_features(
                features, applicant_id="MANUAL", monthly_income_inr=float(income)
            )

    else:
        upload = st.file_uploader("Applicant record", type=["json"])
        if upload is not None:
            try:
                record = ApplicantRecord.model_validate_json(upload.getvalue())
                assessment = engine.assess_record(record)
            except ValueError as exc:
                st.error(f"Could not read that record: {exc}")

    if assessment is not None:
        st.divider()
        render_decision(assessment)
        st.divider()
        left, right = st.columns([1.15, 1])
        with left:
            render_explanation(assessment, cfg.explainability.top_k_local)
        with right:
            render_recommendations(assessment)


def model_view(engine: ScoringEngine, report: dict[str, Any] | None) -> None:
    meta = engine.artifact.metadata
    st.markdown("### Deployed model")

    cols = st.columns(4)
    cols[0].metric("Model", meta.display_name)
    cols[1].metric("Test AUC-ROC", f"{meta.metrics.get('roc_auc', float('nan')):.4f}")
    cols[2].metric("KS statistic", f"{meta.metrics.get('ks_statistic', float('nan')):.4f}")
    cols[3].metric("Gini", f"{meta.metrics.get('gini', float('nan')):.4f}")

    st.caption(
        f"Built {meta.created_at} · config `{meta.config_fingerprint[:16]}…` · "
        f"commit `{(meta.git_commit or 'unknown')[:12]}` · base data `{meta.data_source}` · "
        f"calibrated: {meta.calibrated} · decision threshold PD < {meta.decision_threshold:.3f}"
    )

    if report and report.get("model_metrics"):
        st.markdown("#### Model comparison (held-out test fold)")
        rows = [
            {
                "Model": name,
                "AUC-ROC": payload["test"]["roc_auc"],
                "KS": payload["test"]["ks_statistic"],
                "Gini": payload["test"]["gini"],
                "PR-AUC": payload["test"]["average_precision"],
                "Brier": payload["test"]["brier_score"],
            }
            for name, payload in report["model_metrics"].items()
        ]
        st.dataframe(
            pd.DataFrame(rows).style.format(
                dict.fromkeys(("AUC-ROC", "KS", "Gini", "PR-AUC", "Brier"), "{:.4f}")
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Fairness audit")
    fairness = (report or {}).get("fairness_before") or meta.fairness
    after = (report or {}).get("fairness_after") or {}
    if fairness:
        rows = []
        for dimension, payload in fairness.items():
            post = after.get(dimension)
            rows.append(
                {
                    "Dimension": dimension,
                    "Unprivileged group": payload.get("unprivileged", ""),
                    "DI before": payload.get("disparate_impact"),
                    "DI after": (post or {}).get("disparate_impact"),
                    "Equalised odds": payload.get("equalized_odds_difference"),
                    "80% rule": "pass"
                    if (post or payload).get("passes_disparate_impact")
                    else "FAIL",
                }
            )
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {"DI before": "{:.3f}", "DI after": "{:.3f}", "Equalised odds": "{:+.3f}"},
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )
        mitigation = (report or {}).get("mitigation") or meta.mitigation
        if mitigation.get("triggered"):
            if mitigation.get("accepted"):
                st.success(
                    f"Reweighing applied to {', '.join(mitigation['attributes_reweighted'])}. "
                    f"Validation AUC moved {mitigation['validation_auc_before']:.4f} → "
                    f"{mitigation['validation_auc_after']:.4f} "
                    f"(cost {mitigation['validation_auc_degradation']:+.4f}, "
                    f"budget {mitigation['budget']:.3f}).",
                    icon="✓",
                )
            else:
                st.error(mitigation.get("reason", "Mitigation was rejected."), icon="⚠")
        else:
            st.info("No dimension breached the audit, so no mitigation was applied.", icon="✓")

    figures = (report or {}).get("figures", {})
    if figures:
        st.markdown("#### Run figures")
        names = [k for k, v in figures.items() if Path(v).exists()]
        if names:
            chosen = st.selectbox(
                "Figure", names, format_func=lambda s: s.replace("_", " ").title()
            )
            st.image(figures[chosen], use_container_width=True)

    with st.expander("Full artefact metadata"):
        st.json(meta.to_dict())


def portfolio_view(report: dict[str, Any] | None) -> None:
    st.markdown("### Portfolio view")
    if not report:
        st.info("No run report found. Run `creditscore train` to generate one.")
        return

    lift = report.get("lift_table") or []
    if lift:
        st.markdown("#### Risk-band separation")
        st.caption(
            "Applicants ranked by predicted risk and cut into equal bands. A usable model "
            "shows a monotone decline in observed default rate from band 1 to band 10."
        )
        frame = pd.DataFrame(lift)
        frame["Band"] = frame["band"].astype(int)
        st.bar_chart(
            frame.set_index("Band")["default_rate"],
            color=SERIES[1],
            height=320,
            y_label="Observed default rate",
        )
        st.dataframe(
            frame[["Band", "n", "default_rate", "lift", "cumulative_capture"]]
            .rename(
                columns={
                    "n": "Applicants",
                    "default_rate": "Default rate",
                    "lift": "Lift",
                    "cumulative_capture": "Cumulative capture",
                }
            )
            .style.format(
                {
                    "Applicants": "{:.0f}",
                    "Default rate": "{:.2%}",
                    "Lift": "{:.2f}x",
                    "Cumulative capture": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    calibration = report.get("calibration_table") or []
    if calibration:
        st.markdown("#### Calibration")
        st.caption(
            "Predicted against observed default rate per probability bin. The scorecard and "
            "the affordability check consume the probability directly, so this has to hold."
        )
        frame = pd.DataFrame(calibration)
        st.line_chart(
            frame.set_index("mean_predicted")[["observed"]],
            color=SERIES[0],
            height=300,
            y_label="Observed default rate",
        )

    importance = (report.get("global_importance") or {}).get("ranking") or []
    if importance:
        st.markdown("#### Global feature importance")
        frame = pd.DataFrame(importance)
        st.bar_chart(
            frame.set_index("label")["mean_abs_shap"],
            horizontal=True,
            color=SERIES[2],
            height=max(320, 30 * len(frame)),
            x_label="Mean |SHAP value|",
        )


# --------------------------------------------------------------------------- #
# Shell
# --------------------------------------------------------------------------- #


def main() -> None:
    cfg = load_config()

    st.sidebar.markdown("## Behavioural Credit Scoring")
    st.sidebar.caption(
        "Consent-based alternative data for applicants with no bureau file. "
        "Decision support — not an autonomous approver."
    )
    model_path = st.sidebar.text_input("Model artefact", str(cfg.service.model_path))
    engine = load_engine(model_path)
    report = load_report(str(cfg.project.reports_dir / "run_report.json"))

    if engine is None:
        st.error(
            "No scoring model is loaded.\n\n"
            f"`{st.session_state.get('load_error', 'unknown error')}`\n\n"
            "Run `creditscore train` to build one, then reload this page."
        )
        st.stop()

    st.sidebar.divider()
    st.sidebar.markdown(
        f"**Model** {engine.artifact.metadata.display_name}  \n"
        f"**Built** {engine.artifact.metadata.created_at[:19].replace('T', ' ')}  \n"
        f"**Config** `{engine.artifact.metadata.config_fingerprint[:12]}`"
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Protected attributes are never model inputs. They are collected for aggregate "
        "fairness auditing only."
    )

    assess, model, portfolio = st.tabs(["Assess", "Model", "Portfolio"])
    with assess:
        assess_view(engine, cfg)
    with model:
        model_view(engine, report)
    with portfolio:
        portfolio_view(report)


main()
