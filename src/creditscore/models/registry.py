"""Model artefact registry.

A deployed credit model has to be reproducible on demand — a regulator, an
auditor or a rejected applicant can ask *why* years after the fact. Every
artefact therefore carries, alongside the estimator:

* the exact feature contract it was fitted on,
* the SHA-256 fingerprint of the configuration that produced it,
* the git commit, package versions and creation timestamp,
* the test-fold metrics and the fairness audit as published,
* the decision threshold and scorecard parameters in force.

Artefacts are content-addressed: :func:`save` writes a ``.sha256`` sidecar and
:func:`load` verifies it, so silent corruption or an unrecorded swap of the
champion file is detected at load time rather than in production.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator

from creditscore.config import AppConfig
from creditscore.features.definitions import MODEL_COLUMNS
from creditscore.logging import get_logger

log = get_logger(__name__)

ARTIFACT_FORMAT_VERSION = "1.0"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - no git
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "imbalanced-learn"):
        try:
            from importlib.metadata import version

            versions[name] = version(name)
        except Exception:  # pragma: no cover - optional at runtime
            continue
    return versions


def file_digest(path: Path) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(slots=True)
class ModelMetadata:
    """Everything about an artefact except the estimator itself."""

    model_kind: str
    display_name: str
    format_version: str = ARTIFACT_FORMAT_VERSION
    project_version: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    config_fingerprint: str = ""
    git_commit: str | None = field(default_factory=_git_commit)
    package_versions: dict[str, str] = field(default_factory=_package_versions)
    feature_names: list[str] = field(default_factory=lambda: list(MODEL_COLUMNS))
    best_params: dict[str, Any] = field(default_factory=dict)
    calibrated: bool = False
    decision_threshold: float = 0.5
    training_rows: int = 0
    training_default_rate: float = 0.0
    data_source: str = "unknown"
    metrics: dict[str, Any] = field(default_factory=dict)
    fairness: dict[str, Any] = field(default_factory=dict)
    mitigation: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ModelArtifact:
    """A model bundle ready to be persisted or served."""

    estimator: BaseEstimator
    raw_estimator: BaseEstimator
    metadata: ModelMetadata
    background: pd.DataFrame | None = None
    """Reference rows for the SHAP explainer, shipped so explanations do not
    require the training data to be present at serving time."""
    feature_reference: pd.DataFrame | None = None
    """Per-feature percentile grid used to phrase recommendations relative to
    the training population."""

    # ------------------------------------------------------------------ io --

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "estimator": self.estimator,
            "raw_estimator": self.raw_estimator,
            "metadata": self.metadata.to_dict(),
            "background": self.background,
            "feature_reference": self.feature_reference,
        }
        joblib.dump(payload, path, compress=3)

        digest = file_digest(path)
        path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n")
        path.with_suffix(".metadata.json").write_text(
            json.dumps(self.metadata.to_dict(), indent=2, default=str)
        )
        log.info(
            "artifact.saved", path=str(path), sha256=digest[:16], kind=self.metadata.model_kind
        )
        return path

    @classmethod
    def load(cls, path: Path, *, verify: bool = True) -> ModelArtifact:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"model artefact not found: {path}. Run `creditscore train` first."
            )
        if verify:
            sidecar = path.with_suffix(path.suffix + ".sha256")
            if sidecar.exists():
                expected = sidecar.read_text().split()[0]
                actual = file_digest(path)
                if expected != actual:
                    raise RuntimeError(
                        f"artefact digest mismatch for {path}: expected {expected}, got {actual}. "
                        "The file has been modified or corrupted since it was written."
                    )
            else:
                log.warning("artifact.no_digest_sidecar", path=str(path))

        payload = joblib.load(path)
        metadata = ModelMetadata(**payload["metadata"])
        if list(metadata.feature_names) != list(MODEL_COLUMNS):
            raise RuntimeError(
                "feature contract mismatch between artefact and code.\n"
                f"  artefact: {metadata.feature_names}\n"
                f"  code:     {list(MODEL_COLUMNS)}\n"
                "Retrain the model, or check out the commit recorded in "
                f"metadata.git_commit ({metadata.git_commit})."
            )
        artifact = cls(
            estimator=payload["estimator"],
            raw_estimator=payload["raw_estimator"],
            metadata=metadata,
            background=payload.get("background"),
            feature_reference=payload.get("feature_reference"),
        )
        log.info(
            "artifact.loaded",
            path=str(path),
            kind=metadata.model_kind,
            created_at=metadata.created_at,
        )
        return artifact


def metadata_from_run(
    cfg: AppConfig,
    *,
    model_kind: str,
    display_name: str,
    best_params: dict[str, Any],
    calibrated: bool,
    decision_threshold: float,
    training_rows: int,
    training_default_rate: float,
    data_source: str,
    metrics: dict[str, Any],
    fairness: dict[str, Any],
    mitigation: dict[str, Any],
    notes: str = "",
) -> ModelMetadata:
    """Assemble metadata from a training run."""
    return ModelMetadata(
        model_kind=model_kind,
        display_name=display_name,
        project_version=cfg.project.version,
        config_fingerprint=cfg.fingerprint(),
        best_params=best_params,
        calibrated=calibrated,
        decision_threshold=float(decision_threshold),
        training_rows=int(training_rows),
        training_default_rate=float(training_default_rate),
        data_source=data_source,
        metrics=metrics,
        fairness=fairness,
        mitigation=mitigation,
        notes=notes,
    )
