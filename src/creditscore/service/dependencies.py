"""Shared application state and FastAPI dependencies.

The model artefact is loaded once at startup and held in a small container
rather than a module-level global, so tests can construct an isolated state and
the app can be instantiated more than once in a single process.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from creditscore.config import AppConfig, get_config
from creditscore.logging import get_logger
from creditscore.scoring.engine import ScoringEngine
from creditscore.service.security import API_KEY_HEADER, DecisionAuditLog, verify_api_key

log = get_logger(__name__)


@dataclass(slots=True)
class AppState:
    """Everything the request handlers need, assembled once at startup."""

    config: AppConfig
    engine: ScoringEngine | None
    audit: DecisionAuditLog
    load_error: str | None = None

    @property
    def model_loaded(self) -> bool:
        return self.engine is not None

    @classmethod
    def build(cls, cfg: AppConfig | None = None, *, model_path: Path | None = None) -> AppState:
        cfg = cfg or get_config()
        audit = DecisionAuditLog(cfg.service.audit_log_path, enabled=cfg.service.audit_enabled)
        path = model_path or cfg.service.model_path
        try:
            engine = ScoringEngine.from_path(path, cfg)
            return cls(config=cfg, engine=engine, audit=audit)
        except (FileNotFoundError, RuntimeError) as exc:
            # Start anyway: /health must be able to report *why* the service is
            # degraded. A container that refuses to boot tells an operator
            # nothing beyond a crash loop.
            log.error("model.load_failed", path=str(path), error=str(exc))
            return cls(config=cfg, engine=None, audit=audit, load_error=str(exc))


def get_state(request: Request) -> AppState:
    state: AppState | None = getattr(request.app.state, "app_state", None)
    if state is None:  # pragma: no cover - app always sets this on startup
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="application state not ready"
        )
    return state


def get_engine(state: Annotated[AppState, Depends(get_state)]) -> ScoringEngine:
    if state.engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "no scoring model is loaded: "
                f"{state.load_error or 'unknown error'}. Run `creditscore train` first."
            ),
        )
    return state.engine


def require_api_key(
    state: Annotated[AppState, Depends(get_state)],
    x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
) -> None:
    if not verify_api_key(x_api_key, state.config.service):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )


StateDep = Annotated[AppState, Depends(get_state)]
EngineDep = Annotated[ScoringEngine, Depends(get_engine)]
AuthDep = Annotated[None, Depends(require_api_key)]
