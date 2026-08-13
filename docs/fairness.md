# Fairness

Fairness here is a **pipeline stage with the power to change the deployed
model**, not a report appended after the fact. A run that breaches the audit
retrains; a run that cannot fix the breach within budget says so, in the
artefact, rather than shipping quietly.

---

## What is measured, and why three families

A model can satisfy one fairness criterion while badly failing another. That is
not a flaw in the metrics — the criteria are mathematically incompatible except
in degenerate cases — so the audit reports all three and states which one
triggered any intervention.

### Independence — does the *decision* land equally?

**Disparate impact ratio**

```
DI = P(approve | unprivileged) / P(approve | privileged)
```

The regulator's first test, and the source of the conventional **80% rule**
(the EEOC four-fifths rule) adopted as `fairness.disparate_impact_floor`.

**Statistical parity difference** — the same comparison as a difference rather
than a ratio, reported because a ratio is unstable when approval rates are low.

### Separation — conditional on the *outcome*, are errors equal?

**Equal-opportunity difference** — the gap in true-positive rate (defaults
correctly declined). **Average-odds difference** — the mean of the TPR and FPR
gaps. **Equalised-odds difference** — the worse of the two, checked against
`fairness.equalized_odds_tolerance`.

This family matters when base rates genuinely differ between groups, where
independence alone would demand approving applicants a lender expects to lose
money on.

### Sufficiency — conditional on the *score*, is the outcome the same?

**Calibration gap** between groups. Reported because the remedy differs: a model
that is well calibrated within each group but fails independence has a threshold
problem, while a miscalibrated one has a modelling problem.

**AUC gap** is also reported — a model that ranks well for one group and poorly
for another is failing that group even if every rate looks acceptable.

---

## The favourable outcome is approval

Throughout the codebase, the favourable outcome is **approval**, which is a
*negative* prediction in the default-detection framing:

```python
approved = probability_of_default < threshold
```

Getting that inversion wrong silently flips every number in the audit while
producing entirely plausible-looking output. It is handled in exactly one place,
`fairness/metrics.py`, and pinned by an explicit test.

---

## Auditing at the threshold that decides applications

The audit runs at `policy.approval_max_pd` — the cut-off the lending policy
actually uses — not at an abstract 0.5.

This matters more than it sounds. Disparate impact is a property of the
*operating point*, not of the model alone. At a permissive threshold nearly
everyone is approved and DI compresses toward 1.0 regardless of how biased the
underlying ranking is; at a selective threshold the same model can breach the
floor badly. A fairness number quoted without its threshold is not
interpretable, so every `FairnessResult` carries the threshold it was computed
at.

---

## Where the disparity comes from

In this system's simulation, every protected group has statistically the **same
true default rate** — asserted in `tests/test_pipeline.py`. Demographics affect
only how much *evidence* exists about an applicant. Any disparity the audit
finds is therefore a measurement artefact rather than a difference in
repayment, which is precisely the proxy discrimination the audit exists to
catch.

Three channels, all documented in `docs/data_card.md`:

| Channel | Effect on features |
|---|---|
| **Shared handsets** — a household connection, not a personal one | Recharge record looks sparse and erratic; degrades exactly the regularity signals the model relies on most |
| **Thin utility coverage** — no billed connection in own name | Utility features fall back to neutral; the strongest trajectory signals go dark |
| **Lower wallet activity** — cash-dominant local economies | Lower transaction frequency reads as lower engagement |

None of these makes an applicant a worse borrower. All of them make an applicant
*look* like one.

---

## Mitigation: a two-stage ladder

### Stage 1 — reweighing

Kamiran & Calders (2012), pre-processing. Each (protected group, outcome) cell
gets the weight that would restore independence:

```
w(a, y) = P(A = a) · P(Y = y) / P(A = a, Y = y)
```

Weights are computed over the **joint** of all breaching attributes, not one
margin at a time: a rural seasonal-migrant woman sits in the intersection of
every breached dimension, and correcting each margin separately leaves that cell
under-corrected.

**Why this and not something else.** In-processing (adversarial debiasing) would
change the deployed object; reweighing leaves a plain classifier. Post-processing
(per-group thresholds) is disparate *treatment* — a far harder legal position
than correcting disparate *impact* during training — and would require the
protected attribute **at inference**, which is frequently unknown and whose
collection would itself be objectionable. Reweighing needs it only at training
time.

**Its precondition, which is easy to miss.** Reweighing corrects a *base-rate*
imbalance. If every group already defaults at the same rate, then
`P(A=a, Y=y) ≈ P(A=a)·P(Y=y)`, every weight is ≈ 1.0, and reweighing does
**nothing at all** — however severe the measured disparate impact.

That is exactly this system's situation. Measured across the full training fold,
the weight range was 0.975 to 1.018 and disparate impact moved 0.829 → 0.835.
A pipeline offering only this stage would log "mitigation applied" and ship a
model as unfair as the one it replaced. The precondition is pinned in
`tests/test_fairness.py` so it cannot quietly stop holding.

### Stage 2 — proxy suppression

Runs when stage 1 leaves a breach standing.

If groups repay identically but are still treated differently, the disparity is
travelling through the **features**: some of them encode group membership,
because that group's behaviour is *measured* worse. A shared household handset
makes a recharge record look erratic; an absent utility connection sends the
strongest trajectory features to neutral. The model reads degraded measurement
as elevated risk.

The remedy is to close the channel. Every feature is scored by its absolute
point-biserial correlation with a group indicator; those above
`association_threshold` are neutralised — replaced by a training-fold constant
for every applicant — and the model is refitted.

**Neutralising rather than dropping** keeps the feature contract, API schema and
artefact column order intact, and puts the transform *inside* the fitted
pipeline. Two consequences matter:

* it applies identically at serving time, with no separate code path, and
* it needs **no protected attribute at inference**. A repair that required
  knowing an applicant's gender in order to score them would be worse than the
  problem it solves.

**What it costs.** Suppressed features are unavailable to *every* applicant, not
only the affected group. That is a real accuracy cost paid deliberately, and the
AUC budget is what bounds it.

---

## The accept/reject gate

```
1. Audit the champion on the VALIDATION fold.
2. Any dimension failing the DI floor or the equalised-odds tolerance
   → stage 1: retrain with joint reweighing over the failing dimensions.
3. Still failing? → stage 2: neutralise the proxy features and refit.
4. Accept a stage only if validation AUC loss ≤ max_auc_degradation.
   Stop at the first stage that clears the audit.
5. Report before/after on the sealed TEST fold.
```

If no stage stays inside the budget, the unmitigated model is retained and the
artefact records the breach, the attempted stages and the reason each was
rejected. If a stage improves matters without fully clearing the audit, it is
adopted anyway — a strict improvement within budget is worth having — and the
residual gap is reported explicitly.

### Interaction with SMOTE

When mitigation weights are supplied, **SMOTE is skipped**. Synthesising
minority neighbours would fabricate weights for applicants who never existed,
and the reweighing scheme already rebalances class and group jointly. Class
imbalance then falls to the estimator's own `class_weight` /
`scale_pos_weight`. This is enforced in `data/splits.py`, not left to the caller.

Two things are deliberate.

**Detection and acceptance happen on validation.** Choosing the mitigated model
on its test score would be exactly the leak the held-out fold exists to prevent.
The published before/after table is on test; the *decision* to publish it is
not.

**A rejected mitigation is reported, not hidden.** If the AUC cost exceeds
budget, the unmitigated model is retained and the artefact records the breach,
the attempted mitigation and the reason it was rejected. Silently shipping the
unmitigated model with no record is the failure mode this guards against.

**Both criteria trigger.** Mitigation fires on a disparate-impact breach *or* an
equalised-odds breach. A model whose four-fifths ratio holds while its errors
land unevenly is not defensible merely because it passed the narrower test.

---

## What reaches the applicant

Where the most recent audit found a breach for an applicant's demographic group,
the scoring response carries a **fairness advisory** naming the dimension, the
measured ratio and the threshold, and directing that additional human review
occur before acting on an unfavourable outcome. The advisory is derived from the
artefact's own recorded audit, so it cannot drift from the model in production.

---

## Limitations

**Group fairness only.** Individual fairness — similar applicants receiving
similar scores — is not measured, and the two can conflict.

**Binary protected attributes.** Gender is audited as male/female; non-binary
applicants are not represented. Caste and religion are **not collected at all**,
which is why location is held at district-zone granularity — finer geography
would encode them indirectly.

**Fairness is measured on simulated demographics.** The 65% rural / 48% female /
14% migrant composition is an assumption. A real portfolio will differ and the
results will move with it.

**Reweighing is not a licence to deploy.** It corrects a training distribution.
It does not fix the underlying reason a group's data is thinner, and the honest
remedy for the shared-handset problem is better data collection, not a
better-weighted model.

**No intersectional reporting.** Weights are computed on the joint distribution,
but results are reported per dimension. A small intersectional cell can be
under-served while every margin looks acceptable.
