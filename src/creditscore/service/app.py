"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from creditscore.config import AppConfig, get_config
from creditscore.logging import configure_logging, get_logger
from creditscore.service.dependencies import AppState
from creditscore.service.middleware import RequestContextMiddleware
from creditscore.service.routes import router
from creditscore.service.security import REQUEST_ID_HEADER

log = get_logger(__name__)

DESCRIPTION = """
Behavioural credit scoring for applicants with no bureau file.

Scores are computed from four consent-based alternative data streams — mobile
recharge activity, utility bill payments, digital wallet transactions and
district-level location stability — engineered into fourteen behavioural
features. Every decision carries a SHAP attribution, an improvement roadmap and,
where the last fairness audit found a breach, an advisory for the applicant's
demographic group.

**This is a decision-support system, not an autonomous approver.** Responses
include an explicit `REFER` state, and thin-file applicants are never
auto-approved. Protected attributes are never model inputs; they are used for
aggregate auditing only.
""".strip()


def create_app(cfg: AppConfig | None = None, *, model_path: Path | None = None) -> FastAPI:
    """Build the application. Accepts an explicit config so tests can isolate."""
    cfg = cfg or get_config()
    configure_logging(cfg.logging.level, cfg.logging.json_output)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        state = AppState.build(cfg, model_path=model_path)
        application.state.app_state = state
        log.info(
            "service.started",
            model_loaded=state.model_loaded,
            model_path=str(model_path or cfg.service.model_path),
            auth_required=cfg.service.require_auth,
            audit_enabled=cfg.service.audit_enabled,
        )
        yield
        log.info("service.stopping")

    app = FastAPI(
        title="Behavioural Credit Scoring API",
        description=DESCRIPTION,
        version=cfg.project.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.service.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        """Domain validation failures are client errors, not server faults.

        Consent violations and out-of-contract feature vectors both surface as
        ``ValueError`` from the domain layer; returning 400 keeps them out of
        the 5xx error budget where they would mask real incidents.
        """
        request_id = getattr(request.state, "request_id", None)
        log.warning("request.invalid", error=str(exc), path=request.url.path)
        return JSONResponse(status_code=400, content={"detail": str(exc), "request_id": request_id})

    app.include_router(router)
    return app


def _default_app() -> FastAPI:
    return create_app()


# Uvicorn entry point: `uvicorn creditscore.service.app:app`
app: Any = _default_app()
