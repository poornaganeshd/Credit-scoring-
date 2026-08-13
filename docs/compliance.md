# Regulatory posture and audit trail

This system is designed to sit inside frameworks that **already exist**, so a
regulated entity deploying it needs no new approval. Nothing here is legal
advice; it documents design decisions and where they come from.

---

## Frameworks it is built on

| Framework | Use here |
|---|---|
| **RBI Account Aggregator** (Master Directions, 2021) | Consented retrieval of wallet and bank data. Consent handles recorded per stream. |
| **Bharat Bill Payment System (BBPS)** | Utility bill payment history. |
| **DigiLocker** | Identity verification (integration point; not implemented here). |
| **RBI (Digital Lending) Directions, 2025** | Decision-support framing, borrower disclosure, auditability, reporting obligations. |
| **DPDP Act, 2023** | Purpose limitation, data minimisation, consent withdrawal. |
| **Credit Information Companies (Regulation) Act, 2005** | Downstream reporting of loans originated (lender's obligation). |

---

## Consent

Consent is **per data stream** and enforced at the type level, not by
convention. `ApplicantRecord` refuses at construction to hold data for a stream
lacking valid, unexpired consent:

```python
ApplicantRecord(..., recharges=[...], consents=[])
# ValueError: data supplied for stream(s) without valid consent: recharge
```

Failing closed here means an un-consented stream can never reach the feature
engineer, regardless of what an upstream caller sends.

Each `ConsentRecord` carries the stream, grant date, expiry, stated purpose
(default `credit_assessment`) and the **Account Aggregator consent handle**, so
a decision ties back to the artefact that authorised the data pull.

**Expiry is honoured at scoring time**, not only at collection time. A stream
whose consent has lapsed is treated exactly like an absent stream: neutral
values, missingness indicator raised, no penalty.

**Withdrawal changes the outcome, not just the paperwork.** Removing a consent
removes that stream's contribution — verified in `tests/test_features.py`.

---

## Data minimisation

**Location is district-zone only. GPS coordinates are never collected.** Finer
geography would indirectly encode caste, religion and neighbourhood economic
class — attributes that must not influence a credit decision and that a
sufficiently precise location makes trivially inferable.

**Protected attributes never enter the model.** `build_feature_frame` raises if
one appears in the feature dictionary — a hard failure, not a warning. They
exist for aggregate fairness auditing only.

**The decision journal never records protected attributes.** Gender, area,
migrant status and age are excluded from every audit entry by an explicit
exclusion list, asserted in `tests/test_api.py`.

---

## Decision support, not autonomous approval

Four mechanisms enforce this:

**`REFER` is a first-class outcome.** Applicants in the band where the model's
confidence does not justify an automated decision are routed to a human.

**Thin files are never auto-approved.** Fewer than two available behavioural
streams forces `REFER`, whatever the score. Thin evidence is a reason to look —
never a reason to auto-decide, and never a reason to decline.

**The lending policy is rule-based and inspectable.** Tiering, decision bands,
income-multiple sizing, FOIR affordability and the portfolio cap are
configuration a compliance officer can read, version and defend. A model may
rank risk; the credit decision is a documented rule set.

**Every outcome carries its reasons.** Including which rule bound the loan
amount.

---

## Explainability and adverse action

When a decision goes against an applicant, the response carries **principal
reasons** derived directly from the SHAP decomposition, ordered by contribution:

> Payment punctuality trend is lower than expected (-0.42 days improved/month).
> Average days late is higher than expected (11.3 days).

Shapley values have the additivity guarantee that makes this defensible: the
fourteen features plus the base value reconstruct the model's output exactly.
The reasons given **are** the decision, not a plausible story told about it.

Alongside the reasons, every applicant receives an **improvement roadmap** —
concrete actions with the score gain each would produce, computed by
counterfactually re-scoring them through the full calibrated pipeline. A score
with no path to a better score is a dead end, and for an applicant with no
bureau file it is a permanent one.

---

## Audit trail

Every decision is appended to `audit/decisions.jsonl`:

```json
{
  "timestamp": "2026-08-13T04:12:33.481Z",
  "request_id": "9f2c1a...",
  "applicant_id": "APP00012345",
  "features": { "...": "14 features + 2 indicators" },
  "score": 648,
  "probability_of_default": 0.041,
  "risk_tier": "MEDIUM",
  "decision": "APPROVE",
  "reasons": ["..."],
  "model": {
    "kind": "xgboost",
    "created_at": "2026-08-13T03:58:02Z",
    "config_fingerprint": "bcb119bd07a3190d..."
  },
  "policy_version": "1.0.0"
}
```

Writes are serialised behind a lock and flushed per record: a decision served
but not journalled is worse than a slow one.

### Reconstructing a decision years later

The journal names the model artefact and the config fingerprint. The artefact
records the git commit, package versions, hyperparameters, feature contract and
the fairness audit as published. Together these reconstruct the exact model, the
exact configuration and the exact code that produced any historical decision.

Artefacts are content-addressed: a SHA-256 sidecar is written on save and
verified on load, so silent corruption or an unrecorded swap of the champion
file is caught at load time rather than in production. An artefact whose feature
contract no longer matches the code is refused outright, with the recorded
commit named in the error.

---

## Fairness governance

The audit runs on **every training run**, at the threshold that decides real
applications. A breach of the 80% rule or the equalised-odds tolerance triggers
retraining with reweighing; the mitigated model is accepted only within a
declared AUC budget, and a rejected mitigation is recorded in the artefact
rather than hidden.

Applicants in a group where the most recent audit found a breach receive a
**fairness advisory** on their assessment, directing additional human review
before an unfavourable outcome is acted on.

`creditscore audit-fairness` exits non-zero on a breach, so it can gate a
deployment pipeline.

Full detail: [fairness.md](fairness.md).

---

## Service security

**Authentication.** `X-API-Key`, compared in constant time. Off by default for
local demonstration; enabling it requires at least one key, validated at config
load so a misconfiguration fails at boot rather than silently serving
unauthenticated traffic.

**Health endpoints stay unauthenticated** — otherwise an orchestrator cannot
distinguish "unauthorised" from "unhealthy".

**Request correlation.** Every request carries an `X-Request-ID`, taken from the
caller's header when supplied so a decision can be traced across the lender's
own systems, and echoed on the response.

**Metric cardinality.** Prometheus labels use the templated route, not the raw
path. Raw paths would make every applicant id its own metric label.

**Container hardening.** Non-root user, no build toolchain in the runtime image,
health check on `/health`.

---

## Deployment checklist

Before any production use:

- [ ] **Refit on institutional data.** The shipped model is trained on simulated
      behaviour and must not be deployed.
- [ ] Re-run the fairness audit on the real population and record the result.
- [ ] Set `require_auth: true` and provision keys through a secret manager.
- [ ] Point `audit_log_path` at durable, append-only, backed-up storage.
- [ ] Register the Digital Lending App on RBI's CIMS portal, with Chief
      Compliance Officer certification.
- [ ] Confirm the CIC reporting path for loans originated.
- [ ] Publish the key facts statement and grievance-redress route.
- [ ] Set up PSI monitoring on the score distribution and a rebuild trigger.
- [ ] Document the human-review process for `REFER` and for applicants carrying
      a fairness advisory.
- [ ] Establish a retraining cadence and a reject-inference approach — declined
      applicants have no observed outcome, so retraining on booked loans alone
      will drift.
