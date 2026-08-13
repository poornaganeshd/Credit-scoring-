# Data card

This document states plainly which parts of the data are real and which are
generated, because every metric this project reports depends on that
distinction.

---

## Summary

| | |
|---|---|
| **Population** | 150,000 synthetic applicants representing India's informal-economy borrowers |
| **Target** | `default` — serious delinquency within two years; base rate 7.8% (configurable) |
| **Features** | 14 behavioural features + 2 missingness indicators |
| **Observation window** | 12 months of consented event history |
| **Protected attributes** | gender, rural/urban, seasonal-migrant status — **audit only, never model inputs** |
| **Real data used** | Optional: the Kaggle *Give Me Some Credit* training file, if supplied |
| **Generated data** | All four behavioural event streams, in every mode |

---

## Two modes

### Generative mode (default)

No real dataset is present, so the entire population — outcomes and behaviour —
is generated. This is what runs out of the box and what produced the numbers in
`docs/results.md`.

### Augmentation mode

If the real *Give Me Some Credit* training file is placed at
`data/raw/cs-training.csv`, the pipeline switches automatically:

* the **default label** comes from the real file,
* a latent financial-discipline score is derived from the real bureau
  attributes by rank-normalising delinquency, utilisation, debt ratio and
  credit depth,
* only the **behavioural streams** are simulated, conditioned on that latent.

This is the mode described in the paper. The active mode is recorded as
`data_source` in the artefact metadata and in every run report, so no result is
ever ambiguous about which one produced it.

The dataset is **not redistributed** here — it is subject to Kaggle's terms.

> **Known discrepancy.** The paper states a 7.8% default rate for *Give Me Some
> Credit*. The published file's empirical rate is **6.684%** (10,026 of
> 150,000). The configured `data.default_rate` of 0.078 follows the paper and
> applies in generative mode only; in augmentation mode the real file's own rate
> is used verbatim and the config value is ignored.

---

## The generative model

The causal structure is deliberately explicit and lives in
`src/creditscore/data/latent.py`:

```
discipline  ~  N(0, 1)                          latent financial discipline
z_j         =  rho_j · discipline + noise_j     14 observable signals
risk        =  linear(discipline) + nonlinear(z) + age
default     ~  Bernoulli(sigmoid(a + risk))
events      =  f(z, income, data availability)  four raw streams
features    =  engineer(events)                 the same code the API runs
```

Four properties follow from it, and each one matters:

**No label leakage.** The signals never contain the outcome. Attainable AUC is
bounded by the noise level, controlled by a single interpretable dial,
`simulation.signal_to_noise`.

**Genuine interaction structure.** `nonlinear_risk` contains threshold,
compounding and *non-monotone* effects — an implausibly high inflow ratio is a
pass-through account rather than thrift; a very high recharge count alongside a
high telecom spend share is cash-flow stress rather than healthy cadence. These
are learnable from the features and invisible to an additive model, which is
what makes the linear-versus-ensemble comparison in Table 1 meaningful rather
than an artefact of model capacity.

**Protected attributes never touch risk.** They influence *data availability
only*. Every group has statistically the same true default rate — a property
asserted in `tests/test_pipeline.py`. Any disparity the audit finds is therefore
a measurement artefact of the pipeline, which is exactly the kind of proxy
discrimination the audit exists to catch.

**One feature implementation.** Events are reduced to features by the same
functions the live API calls. There is no fast path that could drift.

---

## Calibration anchors

Every constant below is in `conf/config.yaml`, not in code.

### Digital wallet — NPCI, H1 2025

| Quantity | Published | Implementation |
|---|---|---|
| UPI average ticket size | ₹1,348 | `wallet.avg_ticket_inr` |
| P2M average ticket | ₹627 | `wallet.p2m_avg_ticket_inr` |
| P2M share below ₹500 | 86% | `wallet.p2m_under_500_share` |
| P2M share of volume | ~75% | `wallet.p2m_share` |

A **two-component mixture within P2M** is used rather than a single log-normal.
Matching both the ₹627 mean and the 86%-below-₹500 share simultaneously forces a
distribution so skewed that a single log-normal implies a ~₹40 median, which is
not plausible. The mixture reproduces both moments with a realistic median.
`tests/test_pipeline.py` asserts both against the published figures.

### Mobile recharge

Denominations are drawn from published Indian prepaid plan prices
(₹19–₹999) with a ~28-day modal validity. Plan choice scales **sub-proportionally**
with income: a low-income applicant does not halve their plan when their income
halves, which is why telecom spend is a larger share of a smaller income.

### Location and seasonal migration

Zone granularity only — district level, never coordinates. Seasonal migration is
modelled as a regular cycle over a small zone set with a ~165-day leg, matching
agricultural and construction labour cycles. Roughly 14% of the population are
seasonal migrants, concentrated in rural origins.

### Demographic disparities in data availability

These are the mechanism that produces disparate impact. They are the most
consequential assumptions in the file and are stated here in full:

| Mechanism | Setting | Grounding |
|---|---|---|
| Lower wallet activity, women | ×0.55 | Gender gap in mobile-money usage |
| Lower wallet activity, rural | ×0.50 | Rural digital-payment penetration |
| Lower utility coverage, rural | ×0.50 | Fewer billed connections in own name |
| Lower utility coverage, migrants | ×0.38 | No connection at the work location |
| Shared handset, women | 40% | GSMA Mobile Gender Gap reporting |
| Shared handset, rural | 42% | Household-level connection sharing |
| Cash-only baseline | 22% | Segment outside digital payments entirely |

The **shared-handset effect** is the most important of these. Where a household
shares one connection, the recharge record describes the household rather than
the applicant, so it looks sparser and more erratic than that person's actual
payment behaviour. It degrades precisely the recharge-regularity signals the
model leans on most, with no corresponding difference in repayment — a textbook
proxy-discrimination channel, deliberately included so the audit has something
real to detect.

---

## Limitations

**These are simulation results, not empirical findings about borrowers.** The
metrics measure whether the pipeline recovers signal from a known generative
process. They say nothing about how any of these features behave for real
applicants.

**The SHAP ranking partly reflects the simulator's own assumptions.** Feature
loadings encode the paper's hypothesis that trajectory features outrank level
features. A SHAP ranking that recovers that order confirms the pipeline reads
the signal it was given; it is not independent evidence. Where the recovered
ranking *departs* from those loadings — as it does — that departure is the
informative part, and it is discussed in `docs/results.md`.

**Real streams will be messier.** Duplicate transactions, mis-attributed bills,
telecom number churn, joint accounts and inconsistent zone coding are all absent
here and all present in production.

**Demographic distributions are assumptions.** The 65% rural / 48% female /
14% migrant split approximates the target population; a real portfolio will
differ, and the fairness results will move with it.

**No temporal validation.** Everything is cross-sectional. A production system
needs out-of-time validation and ongoing PSI monitoring — the PSI implementation
is provided in `evaluation/metrics.py` but there is no time axis to apply it to.

---

## Provenance and reproducibility

Every run is reproducible from the config alone. The resolved configuration is
SHA-256 hashed and written into the model artefact, the run report and the
cached analysis frame; the cache is keyed on that fingerprint, so changing a
calibration constant invalidates it rather than silently reusing stale data.
Random draws derive from a single `SeedSequence`, so results are identical
regardless of worker count.

## Data handling

No real applicant data is stored in this repository. `data/` is git-ignored. The
decision journal at `audit/decisions.jsonl` records engineered features and
decisions but **never protected attributes** — see `docs/compliance.md`.
