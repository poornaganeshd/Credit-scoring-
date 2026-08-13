"""API authentication and the decision audit trail.

Two independent concerns that both sit on the request path:

**Authentication.** An ``X-API-Key`` header checked in constant time against
the configured keys. Off by default so the service starts for local
demonstration; turning it on requires at least one key, which
:class:`~creditscore.config.ServiceConfig` validates at load time so a
misconfiguration fails at boot rather than silently serving unauthenticated
traffic.

**Audit.** Every credit decision is appended to a JSONL journal: the applicant
id, the engineered features, the score, the decision, the reasons given, the
model artefact fingerprint and the request id. The RBI (Digital Lending)
Directions require a regulated entity to be able to reconstruct how a decision
was reached; this file is that reconstruction. It never records protected
attributes — those are audited in aggregate, not stored per applicant.
"""

from __future__ import annotations

import hmac
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from creditscore.config import ServiceConfig
from creditscore.logging import get_logger

log = get_logger(__name__)

API_KEY_HEADER = "X-API-Key"
REQUEST_ID_HEADER = "X-Request-ID"


def verify_api_key(supplied: str | None, cfg: ServiceConfig) -> bool:
    """Constant-time key check. Always true when auth is disabled."""
    if not cfg.require_auth:
        return True
    if not supplied:
        return False
    return any(hmac.compare_digest(supplied, known) for known in cfg.api_keys)


class DecisionAuditLog:
    """Append-only JSONL journal of credit decisions.

    Writes are serialised behind a lock and flushed per record: a decision that
    was served but not journalled is worse than a slow one.
    """

    #: Never written to the journal, in any circumstance.
    _EXCLUDED = frozenset({"gender", "area", "migrant_status", "age", "demographics"})

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._lock = threading.Lock()
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        applicant_id: str,
        request_id: str | None,
        features: dict[str, float],
        score: int,
        probability_of_default: float,
        risk_tier: str,
        decision: str,
        reasons: list[str],
        model_kind: str,
        model_created_at: str,
        config_fingerprint: str,
        policy_version: str,
    ) -> None:
        if not self.enabled:
            return
        entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "applicant_id": applicant_id,
            "features": {k: v for k, v in features.items() if k not in self._EXCLUDED},
            "score": score,
            "probability_of_default": probability_of_default,
            "risk_tier": risk_tier,
            "decision": decision,
            "reasons": reasons,
            "model": {
                "kind": model_kind,
                "created_at": model_created_at,
                "config_fingerprint": config_fingerprint,
            },
            "policy_version": policy_version,
        }
        line = json.dumps(entry, separators=(",", ":"), default=str)
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
        except OSError as exc:  # pragma: no cover - disk failure path
            log.error("audit.write_failed", error=str(exc), path=str(self.path))
