# Examples

## `applicant.json`

A complete `ApplicantRecord` for a rural seasonal-migrant applicant, trimmed to
a readable number of events. Note the structure worth copying:

* **Per-stream consent artefacts**, each carrying its Account Aggregator handle.
  A stream supplied without one is rejected before it reaches the feature
  engineer.
* **Three location spells across two zones** — the seasonal-migration pattern.
  This applicant registers a near-zero *effective* address-change count, not the
  two moves a naive count would report.
* **Zone-level location only.** No coordinates. Ever.

Score it:

```bash
creditscore score --input examples/applicant.json
```

Or through the API:

```bash
curl -sS -X POST localhost:8000/v1/score/record \
  -H 'Content-Type: application/json' \
  -d "{\"record\": $(cat examples/applicant.json), \"explain\": true}" | jq
```

To see how the system treats a thin file, delete the `wallet_transactions`
array and its `wallet` consent entry. The wallet features fall back to
population-neutral values, `wallet_data_missing` is raised, and the decision
routes to `REFER` rather than being penalised — never the other way round.
