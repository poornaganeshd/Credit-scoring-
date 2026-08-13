"""Request correlation, timing and Prometheus metrics."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from creditscore.logging import get_logger
from creditscore.service.security import REQUEST_ID_HEADER

log = get_logger(__name__)

REQUESTS = Counter(
    "creditscore_requests_total",
    "HTTP requests handled.",
    labelnames=("method", "path", "status"),
)
LATENCY = Histogram(
    "creditscore_request_seconds",
    "End-to-end request latency.",
    labelnames=("method", "path"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
DECISIONS = Counter(
    "creditscore_decisions_total",
    "Credit decisions issued, by outcome and risk tier.",
    labelnames=("decision", "risk_tier"),
)
SCORES = Histogram(
    "creditscore_score",
    "Distribution of issued credit scores.",
    buckets=(0, 300, 400, 450, 500, 550, 600, 650, 700, 750, 800, 900, 1000),
)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a request id, time the request, and emit one structured log line.

    The request id is taken from the inbound header when a caller supplies one,
    so a decision can be traced across the lender's own systems, and echoed on
    the response either way.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        structlog.contextvars.bind_contextvars(request_id=request_id)

        # The templated route, not the raw path — otherwise every applicant id
        # becomes its own metric label and the cardinality explodes.
        route = request.scope.get("route")
        label = getattr(route, "path", None) or request.url.path

        started = time.perf_counter()
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            REQUESTS.labels(request.method, label, "500").inc()
            log.exception("request.failed", method=request.method, path=request.url.path)
            structlog.contextvars.clear_contextvars()
            raise

        elapsed = time.perf_counter() - started
        LATENCY.labels(request.method, label).observe(elapsed)
        REQUESTS.labels(request.method, label, str(status_code)).inc()
        response.headers[REQUEST_ID_HEADER] = request_id

        log.info(
            "request.completed",
            method=request.method,
            path=request.url.path,
            status=status_code,
            duration_ms=round(elapsed * 1000, 2),
        )
        structlog.contextvars.clear_contextvars()
        return response


def metrics_response() -> Response:
    """Prometheus exposition endpoint payload."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def observe_decision(decision: str, risk_tier: str, score: int) -> None:
    DECISIONS.labels(decision, risk_tier).inc()
    SCORES.observe(score)
