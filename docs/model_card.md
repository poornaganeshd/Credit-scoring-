# Model card

Following the Mitchell et al. (2019) model-card framework.

---

## Model details

| | |
|---|---|
| **Name** | Behavioural Credit Scoring — champion model |
| **Version** | 1.0.0 |
| **Type** | Binary classifier (probability of default), isotonically calibrated |
| **Families compared** | Logistic Regression, Random Forest, XGBoost |
| **Champion selection** | Highest validation AUC-ROC (`models.champion: auto`) |
| **Inputs** | 14 behavioural features + 2 missingness indicators |
| **Output** | P(default within 2 years) → 0–1000 score → tier → decision |
| **Licence** | Apache 2.0 |

Every artefact records its own model kind, hyperparameters, config fingerprint,
git commit, package versions, test metrics and fairness audit. The live values
are in `artifacts/models/champion.metadata.json` and `GET /v1/model`.

---

## Intended use

**Intended.** Decision *support* for a regulated lender assessing an applicant
with no bureau file: producing a risk ranking, an explanation, an improvement
roadmap, and a fairness advisory where one applies. Research on alternative-data
credit scoring. A reference implementation for explainability and fairness
auditing in a lending pipeline.

**Not intended.** Autonomous approval or rejection without human oversight. Any
production credit decision — the model is trained on simulated behaviour and
must be refitted on institutional data first. Pricing or collections decisions.
Any use where an applicant cannot obtain the reasons for their outcome.

**Out of scope.** Populations outside India's informal economy. Secured lending,
business lending, and any product whose repayment dynamics differ from small
unsecured personal credit.

---

## Factors

**Groups evaluated.** Gender (male/female), area (urban/rural), migrant status
(settled/seasonal migrant). Held out of the feature matrix entirely — used for
aggregate auditing only, never as model inputs, and never written to the
decision journal per applicant.

**Instrumentation.** Feature quality depends directly on data availability, and
availability is not evenly distributed. Applicants with a shared household
handset, no billed utility connection in their own name, or a cash-dominant
local economy carry thinner records. This is the dominant driver of measured
disparity and is discussed in [fairness.md](fairness.md).

**Environment.** Twelve months of consented history. Shorter windows degrade the
trajectory features (`payment_trend`, `recharge_amount_trend`) most, since a
trend needs at least three observations to exist at all.

---

## Metrics

Reported on a sealed 15% test fold, touched once per run.

**Discrimination** — AUC-ROC, KS statistic, Gini. Accuracy is deliberately
excluded from the headline set: at a ~7.8% default rate, approving everyone
scores 93% accuracy while being worthless.

**Calibration** — Brier score and a decile calibration table. This is a
functional requirement, not a nicety: the scorecard and the FOIR affordability
check consume the probability directly.

**Operating** — precision, recall, F1 and the confusion matrix at the live
decision threshold, plus a risk-band lift table.

**Fairness** — disparate impact, statistical parity difference,
equal-opportunity difference, average-odds difference, equalised odds,
calibration gap and AUC gap, per protected dimension, at the threshold that
decides applications.

**Drift** — PSI is implemented for production monitoring (`<0.10` stable,
`0.10–0.25` investigate, `>0.25` rebuild), though this build has no time axis to
apply it to.

Current values: `artifacts/reports/run_report.md` and
[results.md](results.md).

---

## Training data

150,000 simulated applicants; 70/15/15 stratified split. SMOTE applied to the
training fold only, to a 0.35 minority ratio, and **skipped entirely** when
fairness reweighing supplies per-row weights — synthesising minority neighbours
would fabricate weights for applicants who never existed.

Full disclosure of what is real and what is generated: [data_card.md](data_card.md).

---

## Quantitative analyses

Results, including the departures from the paper's target values and why they
occur, are in [results.md](results.md). Two points belong here because they bear
on how the model should be read:

**The SHAP ranking is partly a property of the simulator.** Feature loadings
encode the paper's hypothesis that trajectory features outrank level features. A
recovered ranking that matches those loadings confirms the pipeline reads the
signal it was given — it is not independent evidence about real borrowers. Where
the recovered ranking *departs* from the loadings, that departure is the
informative part.

**Data availability was the single most predictive input, until it was
suppressed.** In the unmitigated model, `utility_data_missing` ranked **first**
in the global SHAP ranking, above every behavioural feature — a direct
consequence of roughly 45% of the population lacking a utility stream, which
makes the indicator the column that tells the model which other features are
real. The indicator is working as designed; the alternative is imputing silently
and letting the model treat a placeholder as evidence.

But it was also the strongest proxy for rural residence in the model, which is
exactly the failure a reviewer should be watching for: a model leaning on
*whether you have data* is one step from leaning on *who tends to have data*.
The fairness audit caught it, and stage two of the mitigation ladder neutralised
it. In the deployed model it contributes exactly zero, and the top four features
are all behavioural.

---

## Ethical considerations

**Financial exclusion is the harm being addressed.** The counterfactual is not a
fairer model; it is `"no file found"` and a moneylender at 36–60%.

**Wrong approvals harm applicants too.** Lending to someone who cannot repay is
not inclusion. The `REFER` band and the thin-file rule exist so that thin
evidence produces human review rather than either automated outcome.

**Behavioural data is intimate.** Recharge, utility, wallet and location traces
reveal a great deal. Mitigations: explicit per-stream consent enforced at the
type level; district-zone location only, never coordinates, to avoid indirectly
encoding caste, religion or neighbourhood class; protected attributes excluded
from the model and from the per-applicant journal; consent expiry honoured at
scoring time.

**Every applicant gets a route forward.** A score with no path to a better score
is a dead end, and for an applicant with no bureau file it is a permanent one.
Adverse-action reasons come from the SHAP decomposition, and improvement actions
are quantified by re-scoring the applicant — so the reasons given *are* the
reasons used.

**Feedback loops.** A deployed model shapes who gets credit, which shapes the
next training set. Declined applicants have no observed outcome, so retraining
on booked loans alone will drift. Reject-inference is not implemented here and
would be required in production.

---

## Caveats and recommendations

**Do not deploy this model.** It is fitted on simulated behaviour. Refit on
institutional data before any production use.

**Refit, do not transfer.** Coefficients, thresholds and the fairness audit are
specific to this population.

**Re-audit after every refit.** Fairness is a property of the model *and* its
operating point. Changing the approval threshold changes the audit result even
with the model untouched.

**Monitor drift.** UPI ticket sizes, recharge plan structures and utility
billing practices all move. PSI on the score distribution is the minimum.

**Retain the human.** Nothing here justifies removing a loan officer from the
loop, and the `REFER` outcome exists precisely so that the ambiguous cases reach
one.

**Watch the missingness indicators.** They are neutralised in the currently
deployed model precisely because one of them became a proxy. After any refit,
check where they land in both the global SHAP ranking and the proxy-association
ranking (`mitigation.proxy_associations` in the run report). A missingness
indicator climbing either list is the failure mode this design is most exposed
to, and it is the one the audit is most likely to catch late.
