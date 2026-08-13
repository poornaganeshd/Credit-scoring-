# Behavioural Credit Scoring for Underbanked Populations

Credit scoring for applicants who have **no bureau file** — built from four
consent-based alternative data streams, explained with SHAP, and audited for
demographic fairness before it is allowed to make a decision.

A Jan Dhan account holder with minimal transactions has no CIBIL score, no
salary slip, no ITR and no collateral. A traditional underwriting stack returns
*"no file found"* and the application ends there — which is how roughly 1.7
billion adults worldwide end up borrowing at 36–60% from moneylenders despite
demonstrable financial responsibility. This system asks a different question:
not *"what documents do you have?"* but *"what does your digital behaviour show
about financial discipline?"*

Reference implementation of *Alternative Credit Scoring for Underbanked
Populations Using Behavioral Signals with SHAP Explainability and Demographic
Fairness Auditing.*

---

## What it does

```
consented raw events  →  14 behavioural features  →  calibrated ensemble
                                                          │
                     ┌────────────────────────────────────┼──────────────────┐
                     ▼                                    ▼                  ▼
              score 0–1000                        SHAP attribution    fairness audit
              risk tier                           improvement roadmap  DI / equalised odds
              APPROVE / REFER / DECLINE           adverse-action       mitigation
              indicative offer                     reasons              ladder
```

| Stream | Source | Features |
|---|---|---|
| Mobile recharge | Telecom data-sharing | frequency, interval regularity, amount trend, spend share of income |
| Utility bills | BBPS | average days late, missed payments, punctuality trend, bill volatility |
| Digital wallet | RBI Account Aggregator | transaction frequency, average ticket, inflow/outflow ratio, balance volatility |
| Location | District zone only | effective address changes, primary-zone dwell time |

Three design decisions carry most of the weight:

**Missing data is never a penalty.** A cash-only applicant has no wallet trail.
Their wallet features take population-neutral values and a `wallet_data_missing`
flag is raised, so the model can learn that *absence* is uninformative while a
*missed bill* — a real event — is not. Absent utility data is flagged, never
silently imputed.

**Predictable movement is stability.** A seasonal migrant alternating between
two districts on a regular cycle scores a near-zero *effective* address-change
count; erratic relocation scores the full count. A naive "more moves = more
risk" rule misclassifies ~80 million seasonal migrant workers as high risk for
doing exactly what their income requires.

**Fairness is a pipeline stage, not a report.** The audit runs at the threshold
that decides real applications. A breach of the 80% rule or the equalised-odds
tolerance triggers a two-stage mitigation ladder — Kamiran–Calders reweighing,
then proxy-feature suppression — and a stage is accepted only if the AUC cost
stays inside a declared budget. When none does, the breach is reported rather
than hidden.

---

## Quick start

Requires **Python 3.11 or newer** — `shap` dropped 3.10 at 0.50, and the older
release that 3.10 permits cannot parse the models XGBoost 3.x produces.

```bash
git clone <this repo> && cd Credit-scoring-
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"

creditscore train           # data, models, audit, artefact, figures  (~3 min)
creditscore score --demo    # score one applicant, end to end
creditscore serve           # API at http://localhost:8000/docs
creditscore dashboard       # console at http://localhost:8501
```

Or with Docker:

```bash
docker compose up --build          # trains, then serves API + dashboard
```

### Every command

| Command | Purpose |
|---|---|
| `creditscore train` | Full pipeline: simulate, split, train three models, audit, mitigate, persist |
| `creditscore evaluate` | Metrics and provenance of the saved artefact |
| `creditscore audit-fairness` | Re-run the audit on the test fold; exits non-zero on a breach |
| `creditscore score --demo` | Score a simulated applicant with explanation and roadmap |
| `creditscore score --input applicant.json` | Score a real record |
| `creditscore serve` | FastAPI scoring service |
| `creditscore dashboard` | Streamlit loan-officer console |
| `creditscore simulate-data --n 50000` | Generate the analysis frame only |
| `creditscore config-show` | Resolved configuration and its fingerprint |

---

## Results

Produced by `creditscore train` on 150,000 applicants; the live numbers are in
`artifacts/reports/run_report.md`. See **[docs/results.md](docs/results.md)**
for the full discussion, including where these findings depart from the
paper's targets and why.

**Table 1 — model comparison (held-out test fold)**

| Model | AUC-ROC | KS | Gini |
|---|---|---|---|
| Logistic Regression | 0.803 | 0.477 | 0.606 |
| Random Forest | 0.825 | 0.513 | 0.651 |
| XGBoost | **0.826** | 0.507 | **0.652** |
| XGBoost (fairness-mitigated) — deployed | 0.825 | 0.502 | 0.650 |

**Table 2 — fairness audit** at the live decision threshold, before and after
the mitigation ladder:

| Dimension | DI before | DI after | Eq. odds before | Eq. odds after |
|---|---|---|---|---|
| Gender | 0.950 | 0.963 | 0.038 | 0.027 |
| Rural vs urban | 0.822 | 0.849 | 0.143 | **0.118** |
| Seasonal migrant | 0.878 | 0.886 | 0.091 | 0.086 |

Rural-vs-urban equalised odds still exceeds the 0.10 tolerance after mitigation.
That residual breach is recorded in the artefact and surfaced to affected
applicants rather than hidden.

Three results departed from the paper's targets, and the departures are the
interesting part:

* **The logistic baseline is far stronger than predicted** (0.803 against a 0.68
  target). The ensembles win by 0.023, not 0.13 — because these fourteen
  features are already ratios and normalised slopes, so the feature engineering
  has done most of the work a tree would otherwise have to do.
* **Reweighing did nothing.** Kamiran–Calders corrects base-rate imbalance; here
  every group defaults at the same rate, so every weight came out ≈ 1.0. The
  disparity runs through *measurement quality*, not base rates, which is why the
  pipeline has a second mitigation stage that suppresses proxy features.
* **The strongest single feature was `utility_data_missing`** — whether the
  applicant had utility data at all, ahead of every behavioural signal. It was
  also the strongest proxy for rural residence. Suppressing it put the four
  behavioural features back on top.

> **These are simulation results.** The behavioural streams are generated
> against published NPCI/RBI aggregate statistics because real streams require
> institutional partnerships. They measure whether the pipeline recovers signal
> from a known generative process — they are **not** evidence about real
> borrowers. `docs/data_card.md` states exactly what is real and what is not.

---

## Architecture

```
src/creditscore/
├── config.py            typed config; hashed into every artefact
├── schemas.py           consent-bounded applicant records; refuses un-consented data
├── features/
│   ├── definitions.py   the 14-feature contract — single source of truth
│   └── engineering.py   events → features; one implementation, batch and live
├── data/
│   ├── latent.py        shared generative structure for outcome and signals
│   ├── base.py          real GMSC file if present, calibrated marginals otherwise
│   ├── simulator.py     four event streams per applicant
│   └── splits.py        70/15/15 stratified; SMOTE on train only
├── models/              factory, training with early stopping, artefact registry
├── evaluation/          AUC / KS / Gini / PSI, lift tables, report, figures
├── explainability/      SHAP engine + counterfactual improvement roadmap
├── fairness/            DI, equalised odds, reweighing + proxy suppression
├── scoring/             PDO scorecard, lending policy, runtime engine
├── pipeline/            end-to-end orchestrator
├── service/             FastAPI: auth, audit journal, Prometheus metrics
└── dashboard/           Streamlit console
```

Full walkthrough in **[docs/architecture.md](docs/architecture.md)**.

### Methodology guardrails

* **Test fold sealed.** Hyperparameter search, calibration, early stopping and
  the mitigation accept/reject decision all run on training and validation. The
  test fold is touched once, when the report is written.
* **No train/serve skew.** The batch pipeline and the live API call the *same*
  feature functions. A feature cannot mean one thing offline and another online.
* **Resampling boundary is visible.** SMOTE is fitted on the training fold only.
  Early stopping uses a watch set carved from training *before* resampling.
* **Calibration is functional.** The scorecard and affordability check consume
  the probability directly, so isotonic calibration is fitted on un-resampled
  validation data — SMOTE-trained probabilities are badly biased upward.
* **Protected attributes never enter the model.** `build_feature_frame` raises
  if one appears. They exist for aggregate auditing only, and the decision
  journal never records them per applicant.

---

## API

```bash
curl -X POST localhost:8000/v1/score/record \
  -H 'Content-Type: application/json' \
  -d @applicant.json
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/score` | Score a pre-engineered feature vector |
| `POST /v1/score/record` | Score raw consented events (features engineered server-side) |
| `POST /v1/score/batch` | Batch scoring, no explanations |
| `GET /v1/model` | Deployed model: metrics, fairness audit, provenance |
| `GET /v1/features` | The feature contract |
| `GET /health` · `/ready` · `/metrics` | Liveness, readiness, Prometheus |

A response carries the score, tier, decision, indicative offer, the SHAP
decomposition, an improvement roadmap, adverse-action reasons and — where the
last audit found a breach for that applicant's group — a fairness advisory.
Details in **[docs/api.md](docs/api.md)**.

---

## Regulatory posture

Built on frameworks that already exist, so it needs no new approval: the RBI
**Account Aggregator** framework for consented wallet and bank data, **BBPS**
for utility records, and **DigiLocker** for identity.

This is a **decision-support instrument, not an autonomous approver.** Every
response can return `REFER`; thin-file applicants are never auto-approved; the
lending policy is rule-based and inspectable rather than learned; and every
decision is journalled with the model fingerprint, the reasons given and the
policy version, so it can be reconstructed years later. See
**[docs/compliance.md](docs/compliance.md)**.

---

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Component walkthrough and data flow |
| [docs/data_card.md](docs/data_card.md) | What is real, what is simulated, calibration sources |
| [docs/model_card.md](docs/model_card.md) | Intended use, limitations, evaluation, ethics |
| [docs/fairness.md](docs/fairness.md) | Metrics, mitigation choice, the accuracy–fairness trade-off |
| [docs/results.md](docs/results.md) | Findings, including departures from the paper's targets |
| [docs/api.md](docs/api.md) | Endpoint reference and integration notes |
| [docs/compliance.md](docs/compliance.md) | RBI alignment, audit trail, data handling |

---

## Development

```bash
make install     # editable install with all extras
make test        # pytest (add SLOW=1 for the model-training tests)
make lint        # ruff + mypy
make train       # full pipeline
make all         # lint, test, train
```

CI runs lint and type-check, the full test suite on Python 3.11 and 3.12, a
reduced end-to-end pipeline, and a Docker build.

Two details worth keeping if you fork this. **mypy is configured to type-check
against the project's minimum supported Python**, not the interpreter you happen
to develop on — that is what catches stdlib symbols which exist in your
interpreter but not in the oldest one you claim to support, and CI asserts the
two stay in lockstep. **The formatter and type checker are pinned exactly**,
because `ruff format --check` and mypy both change their output between
releases, and an unpinned tool in a CI gate turns a green build red on someone
else's release schedule.

### Using the real base dataset

The pipeline runs fully synthetic out of the box. To switch to *augmentation
mode*, drop the real Kaggle **Give Me Some Credit** training file at
`data/raw/cs-training.csv`. The default label and bureau attributes are then
taken from that file and only the behavioural streams are simulated on top.
Nothing else changes; the mode used is recorded in the artefact metadata.

---

## Licence

Apache 2.0. The Give Me Some Credit dataset is subject to its own Kaggle terms
and is **not** distributed here.
