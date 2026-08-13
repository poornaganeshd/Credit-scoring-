# Architecture

## Data flow

```
                          consent artefacts (Account Aggregator / BBPS / telecom)
                                          │
                    ┌─────────────────────▼─────────────────────┐
                    │  ApplicantRecord  (schemas.py)            │
                    │  refuses any stream without valid consent │
                    └─────────────────────┬─────────────────────┘
                                          │
                    ┌─────────────────────▼─────────────────────┐
                    │  engineer_features  (features/…)          │
                    │  14 features + 2 missingness indicators   │
                    │  ── the ONLY implementation ──            │
                    └────────┬────────────────────────┬─────────┘
                             │                        │
              batch pipeline │                        │ live API
                             ▼                        ▼
        ┌────────────────────────────┐    ┌───────────────────────────┐
        │ splits → train → calibrate │    │ ScoringEngine             │
        │ audit → mitigate → persist │───▶│ PD → score → tier →       │
        └────────────────────────────┘    │ decision → offer          │
                    artefact              │ + SHAP + roadmap          │
                                          └───────────┬───────────────┘
                                                      ▼
                                          decision journal (JSONL)
```

The critical property: **both arrows out of the feature engineer point at the
same code.** A feature cannot mean one thing in training and another in
production, which is the classic origin of silent credit-model failure.

---

## Modules

### `config.py` — one place for every tunable

Typed and validated with pydantic. Layered: defaults < `conf/config.yaml` <
`.env` < `CREDITSCORE_*` environment variables. `settings_customise_sources` is
overridden because pydantic-settings ranks constructor arguments *above*
environment variables by default, which would make the YAML unoverridable.

`fingerprint()` is a SHA-256 over the resolved config, excluding runtime-only
sections so redeploying on a different port does not invalidate an artefact. It
is stamped into every model artefact, run report and data cache.

### `schemas.py` — the consent boundary

`ApplicantRecord` refuses at construction to hold data for a stream lacking
valid, unexpired consent. Failing closed here means an un-consented stream can
never reach the feature engineer regardless of what a caller sends. Consent
records carry the Account Aggregator handle so a decision ties back to the
artefact that authorised the data pull.

### `features/` — the contract

`definitions.py` is the single source of truth: fourteen `FeatureSpec` entries
with unit, direction, plausible range, neutral value and an applicant-readable
description. The model matrix order, the API schema, the SHAP labels and the
dashboard controls all derive from it. Import-time assertions fail the process
if the schema and the contract drift apart.

`engineering.py` holds numeric primitives (`coefficient_of_variation`,
`ols_slope`, `relative_trend`) and the four per-stream blocks. Two policies live
here and carry the paper's claims:

* **Missing is neutral, never negative.** An absent stream takes the declared
  neutral values and raises an indicator, so the model can learn that absence is
  uninformative while a missed bill — a real event — is not.
* **`effective_address_changes`.** Raw moves discounted by `cyclic_stability`,
  which detects a repeating cycle over a small zone set. A regular two-zone
  migrant scores ~0; erratic relocation scores the full count. The
  right-censored final spell is excluded from the regularity estimate, since the
  observation window truncated it, not the applicant.

### `data/` — the generative model

`latent.py` holds the structure shared by the outcome and the observable
signals, so neither `base.py` nor `simulator.py` owns it. `nonlinear_risk`
supplies the interaction, threshold and non-monotone effects that make the
linear-versus-ensemble comparison meaningful.

`base.py` builds the population — from the real GMSC file if present, from
published marginals otherwise. `simulator.py` generates four event streams per
applicant and reduces them with the *same* feature primitives the API uses.
`Availability` is the only channel through which demographics enter, and it
touches evidence, never risk.

`splits.py` produces 70/15/15 stratified folds and applies SMOTE to the training
fold only. Oversampling before splitting leaks synthetic neighbours of test rows
into training and is the most common way credit models are accidentally
inflated.

### `models/` — training and provenance

`factory.py` builds each family, attaching a scaler only where one is needed
(logistic regression) inside a `Pipeline`, so it travels with the model and
cannot be forgotten at serving time.

`train.py` runs an explicit search over a fixed validation fold rather than
`GridSearchCV`. Cross-validating would resample inside each fold and mix
validation rows into training; the point of a dedicated fold is that the
resampling boundary stays visible. XGBoost gets early stopping against a watch
set carved from the **training** fold before resampling, keeping validation
reserved for selection and calibration.

Calibration is isotonic, fitted on the un-resampled validation fold. SMOTE
inflates the minority class by design, so raw probabilities are biased upward
and unusable for a scorecard. Ranking metrics are calibration-invariant, so
selection is unaffected.

`registry.py` writes a content-addressed artefact: estimator, uncalibrated
estimator, SHAP background, percentile reference, and metadata carrying the
feature contract, config fingerprint, git commit, package versions, test metrics
and fairness audit. `load()` verifies the SHA-256 sidecar and refuses an
artefact whose feature contract no longer matches the code.

### `explainability/`

`shap_engine.py` normalises the several shapes SHAP returns across model
families into one contract: `(n_rows, n_features)` plus a scalar base value.
Explanations are computed against the **uncalibrated** estimator — isotonic
calibration is a monotone post-map that changes the probability but not the
ranking or the relative pull of each feature, and `TreeExplainer` cannot see
through it.

Two production concerns are handled explicitly. A **direction sanity check**
correlates each feature against its own SHAP values and warns when the model's
learned direction contradicts the declared prior, with a materiality floor so
uninformative features do not generate noise. A **cost cap** shrinks the global
sample for wide, deep forests: exact tree SHAP costs roughly
`O(trees · leaves · depth²)` per row, so a 300-tree depth-16 forest can take
hours on a sample a boosted model handles in seconds. Without the cap, a
pipeline run appears to hang.

`recommendations.py` converts risk-increasing features into actions and
quantifies each by **counterfactually re-scoring the applicant** through the
full calibrated pipeline — the model's own answer, not an extrapolation from the
SHAP value. Only movable features, only realistic targets (a percentile
comparable applicants actually occupy), only material gains.

### `fairness/`

Covered in depth in [fairness.md](fairness.md).

### `scoring/`

`scorecard.py` maps PD to 0–1000 by points-to-double-the-odds, the retail-credit
convention: 600 points at 20:1 odds, 50 points per doubling. Strictly monotone,
so ranking metrics transfer from the probability to the score unchanged.

`policy.py` is deliberately rule-based and inspectable. Tiering, the
approve/refer/decline bands, income-multiple sizing, FOIR affordability and the
portfolio cap are all configuration. Every outcome names its binding constraint
and carries its reasons.

`engine.py` is the runtime both the API and the dashboard hold, so the two
surfaces cannot disagree about an applicant's score.

### `service/`

FastAPI. Request-id correlation, Prometheus metrics with **templated route
labels** (raw paths would make every applicant id its own metric label), API-key
auth in constant time, and an append-only decision journal that records the
model fingerprint and reasons but **never protected attributes**.

The service starts even when no artefact loads, reporting `degraded` on
`/health` and failing `/ready`. A container that crash-loops tells an operator
nothing beyond the crash.

---

## Design decisions worth defending

**The lending policy is not learned.** A model may rank risk; the credit decision
is a documented rule set a compliance officer can read, version and defend.

**`REFER` is a first-class outcome.** The system is decision support. Thin-file
applicants are never auto-approved — too little evidence is a reason to look,
never a reason to auto-decide, and never a reason to decline.

**Protected attributes cannot reach an estimator.** `build_feature_frame` raises
if one appears in the feature dictionary. This is a hard failure, not a warning.

**The test fold is touched once.** Search, calibration, early stopping and the
mitigation accept/reject decision all run on train and validation.

**Reproducibility is structural.** A single `SeedSequence` spawns every stream,
so results are identical regardless of worker count, and the data cache is keyed
on the config fingerprint so a changed constant invalidates it.

---

## Extension points

The modular boundaries were drawn with the paper's planned second phase in mind.

**Differential privacy.** `models/factory.py` is the only place estimators are
constructed; a DP-SGD variant slots in behind the same `EstimatorSpec`
interface without touching the pipeline.

**Federated learning.** `data/splits.py` produces folds and `models/train.py`
consumes them; partitioning by institution and aggregating fitted models
requires changes confined to those two modules.

**New behavioural streams.** Add a `FeatureSpec`, a per-stream block in
`engineering.py`, and a generator in `simulator.py`. Import-time assertions and
the artefact's feature-contract check will catch anything left inconsistent.

**Real data.** Drop the GMSC file into `data/raw/`, or replace
`simulate_population` with an institutional extract producing the same frame.
Nothing downstream changes.
