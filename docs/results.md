# Results

Produced by `creditscore train` on 150,000 simulated applicants (run
`7c0f1f51850f`, config `b9bff18f06891579`). Live numbers are regenerated into
`artifacts/reports/run_report.{md,json}` on every run; reproduce this summary
with `python scripts/summarise_run.py`.

Four of these findings depart from the paper's target values. Those departures
are the most interesting part of the run and get their own sections rather than
being smoothed over.

> **Read these as simulation results.** They measure whether the pipeline
> recovers signal from a known generative process. They are not evidence about
> real borrowers. See [data_card.md](data_card.md).

---

## Table 1 — Model comparison (held-out test fold)

| Model | AUC-ROC | KS | Gini | Brier | Paper target (AUC) |
|---|---|---|---|---|---|
| Logistic Regression | 0.8029 | 0.4772 | 0.6058 | 0.0595 | 0.68 |
| Random Forest | 0.8252 | 0.5125 | 0.6505 | 0.0571 | 0.79 |
| XGBoost | 0.8260 | 0.5066 | 0.6520 | 0.0567 | 0.81 |
| **Random Forest (fairness-mitigated)** — champion | 0.8225 | 0.4951 | 0.6449 | 0.0571 | — |

The ordering the paper predicts holds: both ensembles beat the linear baseline,
and the gradient-boosted model edges the forest. Absolute levels for the
ensembles land at or above the targets (0.825/0.826 against 0.79/0.81), and the
KS statistic (0.507 against a 0.44 target) and Gini (0.652 against 0.62) both
exceed them.

The champion is selected on **validation** AUC before mitigation, then mitigated,
which is why the deployed model is not simply the highest test-fold number. Test
is touched once, after every decision has been made.

Random Forest and XGBoost were separated by 0.001 on validation — inside
`models.selection_tolerance`. Multi-threaded tree fitting varies in the last few
decimal places between runs, and a strict argmax over that gap deployed a
different family on consecutive runs from identical inputs. Ties inside the
tolerance are therefore broken toward the **simpler** model, which is both a
stable rule and standard model-risk practice.

### Finding 1 — the logistic baseline is far stronger than predicted

The paper targets AUC 0.68 for logistic regression, implying a 0.13-point spread
to XGBoost. The measured spread is **0.023**.

A 0.13 gap between a linear model and a gradient-boosted one on the same feature
set is not a realistic expectation; published comparisons on tabular credit data
typically report 0.02–0.05. When a linear baseline is that far behind, the usual
cause is an unengineered feature set — raw counts and amounts — rather than a
limitation of linear models.

That is precisely what this feature set avoids. The fourteen features are
already *ratios, coefficients of variation and normalised slopes*:
`recharge_interval_cv` is scale-free, `payment_trend` is a normalised OLS slope,
`inflow_outflow_ratio` is a ratio. Most of the non-linearity a tree would
otherwise have to discover has been done by the feature engineering. What
remains for the ensembles is the genuine interaction structure — compounding
deterioration, buffer exhaustion, the non-monotone terms — and that is worth
about 0.023 AUC.

**This strengthens rather than weakens the paper's argument.** The claim that
matters is that behavioural features carry recoverable credit signal, and a
strong linear baseline says the *features* are doing the work, not the model
class. It also has a practical consequence: a lender who needs a fully
transparent, coefficient-level scorecard for regulatory reasons gives up only
0.023 AUC to have one.

---

## Table 2 — Fairness audit

Disparate impact and equalised odds at the live decision threshold (PD < 0.06),
on the sealed test fold, before and after the mitigation ladder.

| Dimension | DI before | DI after | Eq. odds before | Eq. odds after | Verdict after |
|---|---|---|---|---|---|
| Gender (female vs male) | 0.9453 | 0.9744 | 0.0399 | 0.0194 | passes |
| Area (rural vs urban) | 0.8293 | 0.8482 | 0.1322 | **0.1204** | fails equalised odds |
| Migrant status | 0.8863 | 0.8884 | 0.0815 | 0.0852 | passes |

The paper targets DI of 0.76 / 0.72 / 0.79 before mitigation, rising to
0.91 / 0.88 / 0.93 after. The measured values start higher and improve less.
Both differences trace to the same two causes.

Gender and rural-vs-urban improved on both metrics; migrant status improved on
disparate impact and moved 0.004 the wrong way on equalised odds, well inside
noise. The audit still fails on one dimension: rural-vs-urban equalised odds
sits at 0.120 against a 0.10 tolerance. That is
reported, not hidden — the artefact records the residual breach, and a rural
applicant's scoring response carries a fairness advisory because of it.

### Finding 2 — disparate impact is a property of the operating point

DI is not a property of the model alone. At a permissive threshold nearly
everyone is approved and the ratio compresses toward 1.0 however biased the
underlying ranking is; at a selective threshold the same model can breach badly.

Measured on this pipeline, same model, three thresholds:

| Approval threshold (PD <) | Approval rate | DI, rural vs urban |
|---|---|---|
| 0.18 | ~93% | 0.97 |
| 0.10 | ~78% | 0.90 |
| 0.06 | ~65% | 0.82 |

A fairness figure quoted without its threshold is not interpretable. Every
`FairnessResult` this system produces therefore carries the threshold it was
computed at, and the audit runs at `policy.approval_max_pd` — the cut-off that
decides real applications — rather than at an abstract 0.5 no product uses.

### Finding 3 — reweighing cannot fix a measurement disparity

This is the substantive methodological result, and it is the reason the pipeline
grew a second mitigation stage.

Kamiran–Calders reweighing assigns each (group, outcome) cell the weight
`P(A=a)·P(Y=y) / P(A=a,Y=y)`. It corrects **base-rate imbalance** — it works
when one group defaults more often and the model has learned to use group
membership as a shortcut.

In this population every protected group defaults at statistically the same rate,
by construction and asserted in the test suite. So `P(A=a,Y=y) ≈ P(A=a)·P(Y=y)`
already, every weight is ≈ 1.0, and reweighing changes almost nothing. Measured
across the training fold, weights ranged **0.975 to 1.018**. Its effect on the
validation audit:

Measured on the validation fold, where the mitigation decision is made:

| Stage | Validation AUC | DI gender | DI area | DI migrant |
|---|---|---|---|---|
| Unmitigated | 0.8174 | 0.9157 | 0.8205 | 0.8984 |
| Reweighing | 0.8268 | 0.9187 | 0.8273 | 0.9016 |
| Proxy suppression | 0.8166 | **0.9588** | **0.8576** | **0.9079** |

Reweighing moved disparate impact by 0.003 to 0.007 — inside run-to-run noise —
while nudging AUC up. Proxy suppression moved it by 0.010 to 0.043 across all
three dimensions, for an AUC cost of 0.0008.

The disparity here does not come from one group repaying less often. It comes
from one group's behaviour being **measured worse**: a shared household handset
makes an individual's recharge record look sparse and erratic, and an absent
utility connection sends the strongest trajectory features to their neutral
values. The model reads degraded measurement as elevated risk.

That is a *proxy channel*, and the remedy is to close it. Stage two scores every
feature for how strongly it encodes group membership, neutralises the worst
offenders inside the fitted pipeline, and refits. The features it identified,
ordered by association with rural residence:

1. `utility_data_missing`
2. `wallet_txn_frequency`
3. `recharge_interval_cv`
4. `missed_payment_count`

**Practical implication.** A fairness pipeline offering only reweighing will log
"mitigation applied" and ship a model exactly as unfair as before. Reweighing's
precondition — differing base rates — must be checked, not assumed. It is pinned
in `tests/test_fairness.py` so it cannot quietly stop holding.

---

## Finding 4 — data availability outranked behaviour

Global SHAP importance on the test fold, before and after mitigation:

| Rank | Before mitigation | Mean \|SHAP\| | | After mitigation | Mean \|SHAP\| |
|---|---|---|---|---|---|
| 1 | **Utility data unavailable** | 0.0811 | | Inflow to outflow ratio | 0.0659 |
| 2 | Recharge spend share of income | 0.0620 | | Average days late | 0.0607 |
| 3 | Average days late | 0.0520 | | Recharge spend share of income | 0.0475 |
| 4 | Recharge regularity | 0.0506 | | Payment punctuality trend | 0.0447 |
| 5 | Inflow to outflow ratio | 0.0504 | | Recharge amount trend | 0.0363 |
| 6 | Payment punctuality trend | 0.0455 | | Balance volatility | 0.0211 |

**In the unmitigated model, the single most important feature was the indicator
saying whether the applicant had utility data at all** — ahead of every
behavioural signal.

The reason is coverage. Roughly 45% of this population has no utility stream, so
for those applicants the two strongest trajectory features carry no information,
and the indicator that says so becomes the most discriminating column in the
matrix. The indicator exists for a good reason — it lets the model distinguish a
placeholder from evidence rather than treating an imputed value as real — but it
is one step from letting the model use *whether you have data* as a stand-in for
*who tends to have data*. The audit found exactly that: it was the strongest
proxy for rural residence in the model.

Two things follow.

**The paper's §5.2 claim needs a coverage qualifier.** "Directional improvement
is more predictive than current status" holds *among applicants for whom the
trajectory is observable*. Stated unconditionally over a population with 45%
utility coverage, it does not survive contact with the data — `payment_trend`
ranks fourth, not first.

**Suppressing the availability proxy fixed the ranking as a side effect.** After
mitigation the top four are all behavioural features and `payment_trend` rises
from sixth to fourth. That is a better-behaved model for a principled reason,
not a tuned one — and `artifacts/figures/shap_global_importance.png` shows the
four suppressed columns at exactly 0.0000, which is what a closed proxy channel
looks like.

---

## Risk-band separation

Test-fold applicants ranked by predicted risk and cut into ten equal bands:

| Band | Observed default rate | Lift | Cumulative capture |
|---|---|---|---|
| 1 (riskiest) | 37.4% | 4.77× | 47.7% |
| 10 (safest) | 1.0% | 0.13× | 100% |

Monotone across all ten bands. The riskiest decile carries ~4.8× the portfolio
default rate and captures **almost half of all defaults in 10% of the
population**. This is the artefact a credit committee actually reads, and the
shape is what a usable model looks like.

Calibration holds across the probability range (Brier 0.0571). The scorecard and
the FOIR affordability check consume the probability directly, so this is a
functional requirement, not a nicety.

---

## Comparison with a bureau-only baseline

The paper's §5.4 comparison is qualitative and remains so, because it is not a
metric comparison at all. A CIBIL-only process returns *"no file found"* for an
applicant with no formal borrowing history: **AUC is undefined, because there is
no score to evaluate.**

The measurable claim is coverage, not discrimination. Every applicant in this
population receives a score, a risk tier, an explanation, an improvement roadmap
and a fairness check from behavioural data alone. The comparison is between
0.82 AUC and *no assessment at all*.

---

## Migrant and missing-data handling

Both edge cases behave as the design requires, verified by unit tests rather than
by inspection:

**A regular two-zone migrant registers an effective address-change count below
0.1**, against a raw count of 2, and retains a high primary-zone dwell time
(~195 of 360 days). Erratic relocation across four distinct zones registers the
full count of 3. The discount comes from a cycle-detection measure that excludes
the right-censored final spell — that spell is truncated by the observation
window, not by the applicant's behaviour, and including it would make every
regular migrant look irregular.

**Missing data never penalises.** Absent wallet data takes population-neutral
values with an indicator raised, and a thin-file applicant routes to `REFER`
rather than `DECLINE` — too little evidence is a reason to look, never a reason
to auto-decide. An unpaid utility cycle is counted once, as a missed payment, and
excluded from the punctuality statistics rather than counted twice.

---

## Summary against the paper's targets

| Claim | Status |
|---|---|
| Ensembles beat the linear baseline | **Confirmed** — but by 0.023, not 0.13 |
| XGBoost reaches AUC ≈ 0.81 | **Confirmed** — 0.826 |
| KS ≈ 0.44, Gini ≈ 0.62 | **Exceeded** — 0.507 and 0.652 |
| `payment_trend` is the top SHAP feature | **Not reproduced** — rank 6 pre-mitigation, rank 4 after; availability ranked first |
| Fairness gaps appear pre-mitigation | **Confirmed** — one dimension fails equalised odds |
| DI ≈ 0.72–0.79 pre-mitigation | **Not reproduced** — 0.83–0.95, and threshold-dependent |
| Reweighing lifts DI to ≈ 0.90 | **Refuted** — a no-op at equal base rates |
| Mitigation carries an accuracy cost | **Confirmed** — 0.0008 AUC, far below the 0.05 budget |
| Fairness auditing must be mandatory, not optional | **Strongly confirmed** |
| Migrants classified as stable | **Confirmed** |
| Missing data never penalised | **Confirmed** |

The last four matter most. The paper's core methodological argument — that
fairness auditing belongs *inside* the pipeline rather than alongside it —
survives intact and is strengthened by the way it failed: a run that merely
reported "reweighing applied" would have shipped an unchanged model while
appearing to have fixed it. Only auditing *after* mitigation caught that.

---

## Reproducing

```bash
creditscore train                        # full run, ~4 minutes on 4 cores
python scripts/summarise_run.py          # the tables above
creditscore audit-fairness               # re-audit; non-zero exit on a breach
```

Every run writes `artifacts/reports/run_report.json` stamped with the config
fingerprint, git commit and package versions. The data cache is keyed on that
fingerprint, so changing a calibration constant regenerates the population
rather than silently reusing stale rows.
