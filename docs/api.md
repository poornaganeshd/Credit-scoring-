# API reference

Interactive docs at `/docs` (Swagger) and `/redoc` once the service is running.
The OpenAPI schema is at `/openapi.json`.

```bash
creditscore serve                 # http://localhost:8000
```

---

## Conventions

**Versioning.** Scoring endpoints live under `/v1`. Operational endpoints
(`/health`, `/ready`, `/metrics`) are unversioned so orchestrators need not
track API versions.

**Correlation.** Every response carries `X-Request-ID`. Supply your own on the
request and it is echoed back and written into the decision journal, so a
decision can be traced across your systems.

**Authentication.** When `service.require_auth` is on, send `X-API-Key`.
Health endpoints stay open — otherwise a load balancer cannot distinguish
"unauthorised" from "unhealthy".

**Errors.**

| Status | Meaning |
|---|---|
| `400` | Domain rule violated (e.g. a protected attribute in the feature payload) |
| `401` | Missing or invalid API key |
| `413` | Batch exceeds `service.max_batch_size` |
| `422` | Schema validation failed — including **a stream supplied without valid consent** |
| `503` | No model artefact loaded; body names the fix |

---

## `POST /v1/score`

Score a pre-engineered feature vector.

```json
{
  "applicant_id": "APP00012345",
  "monthly_income_inr": 14000,
  "existing_monthly_obligations_inr": 0,
  "explain": true,
  "features": {
    "recharge_frequency": 1.08,
    "recharge_interval_cv": 0.31,
    "recharge_amount_trend": 0.04,
    "recharge_to_income_ratio": 0.021,
    "avg_days_late": 2.4,
    "missed_payment_count": 0,
    "payment_trend": 0.35,
    "bill_amount_volatility": 0.19,
    "wallet_txn_frequency": 31.0,
    "avg_txn_size": 1180.0,
    "inflow_outflow_ratio": 1.07,
    "balance_volatility": 0.62,
    "address_change_count": 0.0,
    "primary_zone_dwell_days": 300.0,
    "wallet_data_missing": 0.0,
    "utility_data_missing": 0.0
  }
}
```

Response:

```json
{
  "applicant_id": "APP00012345",
  "score": 671,
  "probability_of_default": 0.038,
  "risk_tier": "MEDIUM",
  "decision": "APPROVE",
  "offer": {
    "eligible_amount_inr": 28000.0,
    "tenure_months": 12,
    "indicative_annual_rate": 0.22,
    "estimated_emi_inr": 2620.4,
    "foir_after_offer": 0.187,
    "binding_constraint": "income_multiple"
  },
  "reasons": ["Estimated default probability 3.8% is within the automated approval limit of 6%.", "..."],
  "adverse_action_reasons": [],
  "recommendations": [
    {
      "feature": "payment_trend",
      "label": "Payment punctuality trend",
      "action": "Pay each bill a little sooner than the last...",
      "current_value": 0.35,
      "target_value": 0.94,
      "current_percentile_band": "above median",
      "estimated_score_gain": 18,
      "shap_contribution": 0.031
    }
  ],
  "explanation": {
    "base_value": -2.61,
    "margin": -3.24,
    "contributions": [
      {
        "feature": "recharge_interval_cv",
        "label": "Recharge regularity",
        "value": 0.31,
        "shap_value": -0.284,
        "direction": "lower_is_better",
        "effect": "reduces_risk"
      }
    ]
  },
  "features": { "...": "as submitted, after clipping" },
  "data_streams_available": ["location", "recharge", "utility", "wallet"],
  "fairness_advisory": null,
  "policy_version": "1.0.0",
  "model": { "kind": "xgboost", "version": "2026-08-13T03:58:02Z" },
  "request_id": "9f2c1a4e..."
}
```

Set `"explain": false` to skip SHAP and the roadmap when you only need the
number — it is materially faster.

### Reading the response

`score` is 0–1000 on a points-to-double-the-odds scale: 600 points corresponds
to 20:1 good:bad odds, and every 50 points doubles them.

`shap_value` is in the model's log-odds space. **Positive raises assessed risk,
negative lowers it.** Contributions plus `base_value` equal `margin` exactly.

`estimated_score_gain` is not an extrapolation from the SHAP value — it comes
from re-scoring the applicant with that one feature moved to `target_value`
through the full calibrated pipeline.

`fairness_advisory` is non-null when the applicant belongs to a group where the
most recent audit found a breach. Treat it as a requirement for human review
before acting on an unfavourable outcome.

`binding_constraint` names which rule set the amount: `income_multiple`,
`affordability_foir` or `portfolio_cap`.

---

## `POST /v1/score/record`

Score raw consented events; the service engineers the features. Prefer this over
`/v1/score` — it guarantees your features are computed by the same code the
model was trained on.

```json
{
  "record": {
    "applicant_id": "APP00012345",
    "as_of": "2026-08-13",
    "observation_months": 12,
    "monthly_income_proxy_inr": 14000,
    "consents": [
      {
        "stream": "recharge",
        "granted": true,
        "granted_on": "2026-08-01",
        "expires_on": "2027-02-01",
        "purpose": "credit_assessment",
        "reference": "AA-CONSENT-8842"
      }
    ],
    "recharges": [
      { "event_date": "2026-07-14", "amount_inr": 239.0, "validity_days": 28 }
    ],
    "utility_bills": [
      {
        "bill_date": "2026-07-01",
        "due_date": "2026-07-16",
        "amount_inr": 742.0,
        "paid_on": "2026-07-15",
        "utility_type": "electricity"
      }
    ],
    "wallet_transactions": [
      {
        "txn_date": "2026-07-04",
        "amount_inr": 320.0,
        "direction": "debit",
        "channel": "p2m",
        "closing_balance_inr": 2140.0
      }
    ],
    "location_spells": [
      { "zone_id": "TN-CHN-04", "start_date": "2026-01-01", "end_date": "2026-08-13" }
    ],
    "demographics": { "gender": "female", "area": "rural", "migrant_status": "seasonal_migrant" }
  },
  "explain": true
}
```

**Consent is enforced.** Supplying events for a stream without a valid,
unexpired consent returns `422`. An expired consent is treated exactly like an
absent stream — neutral values, indicator raised, no penalty.

**Demographics are optional and never scored.** They are used only to attach a
fairness advisory. Omit them and the assessment is otherwise identical.

**An unpaid bill** is `"paid_on": null`. That counts once, as a missed payment,
and is excluded from the punctuality statistics rather than counted twice.

---

## `POST /v1/score/batch`

Up to `service.max_batch_size` (default 500) feature vectors. Returns score,
probability and tier only — no explanations, for throughput.

```json
{ "items": [ { "applicant_id": "A1", "features": { }, "monthly_income_inr": 12000 } ] }
```

```json
{ "count": 1, "items": [ { "applicant_id": "A1", "score": 655, "probability_of_default": 0.042, "risk_tier": "MEDIUM" } ] }
```

Order is preserved. Oversized batches return `413`.

---

## `GET /v1/model`

What is deployed and how it performed when it was built: model kind,
hyperparameters, calibration flag, decision threshold, training rows and default
rate, data source, test metrics, the fairness audit, the mitigation record, the
config fingerprint, git commit and package versions.

Use it to assert in your own deployment checks that the artefact you expect is
the artefact that is live.

## `GET /v1/features`

The feature contract: name, label, group, direction, unit, plausible range,
neutral value and an applicant-readable description for all fourteen. Drive your
input validation from this rather than hard-coding it.

---

## Operations

| Endpoint | Purpose |
|---|---|
| `GET /health` | `ok` or `degraded`. Always 200 so the body can explain a degraded state. |
| `GET /ready` | 200 when a model is loaded, 503 otherwise. Point readiness probes here. |
| `GET /metrics` | Prometheus exposition. |

Exported metrics: `creditscore_requests_total{method,path,status}`,
`creditscore_request_seconds{method,path}`,
`creditscore_decisions_total{decision,risk_tier}` and `creditscore_score`.

The service starts even when no artefact loads, reporting `degraded` and failing
readiness. A container that crash-loops tells an operator nothing beyond the
crash.

---

## Integration notes

**Send raw events, not features.** `/v1/score/record` eliminates any chance your
feature computation drifts from the model's.

**Do not compute your own missingness.** Omit the stream and let the service set
the indicator. Sending zeros for an absent wallet tells the model the applicant
transacts zero times, which is a real and much worse signal than "unknown".

**Persist `request_id` against your application record.** It is the join key
into the decision journal.

**Treat `REFER` as a distinct outcome**, not a soft decline. Routing it to
automated rejection defeats the design and the regulatory posture that rests on
it.
