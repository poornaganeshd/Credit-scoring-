"""Typed, validated configuration for the whole system.

Configuration is layered, highest precedence last:

1. defaults declared on the models below,
2. ``conf/config.yaml`` (or whatever ``CREDITSCORE_CONFIG`` points at),
3. environment variables prefixed ``CREDITSCORE_`` with ``__`` as the nesting
   delimiter, e.g. ``CREDITSCORE_SERVICE__PORT=9000``.

The fully resolved config is hashed (:meth:`AppConfig.fingerprint`) and stamped
into every model artefact, so any score can be traced back to the exact
configuration that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path("conf/config.yaml")
ENV_CONFIG_PATH = "CREDITSCORE_CONFIG"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


class ProjectConfig(_Base):
    name: str = "behavioural-credit-scoring"
    version: str = "1.0.0"
    random_state: int = 42
    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.artifacts_dir / "figures"


class SplitConfig(_Base):
    train: float = 0.70
    validation: float = 0.15
    test: float = 0.15
    stratify: bool = True

    @model_validator(mode="after")
    def _sums_to_one(self) -> SplitConfig:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")
        return self


class DataConfig(_Base):
    n_applicants: int = Field(default=150_000, gt=0)
    gmsc_csv_path: Path | None = None
    default_rate: float = Field(default=0.078, gt=0.0, lt=1.0)
    observation_months: int = Field(default=12, ge=3)
    splits: SplitConfig = SplitConfig()


class RechargeSimConfig(_Base):
    plan_denominations: list[int]
    base_interval_days: float = Field(gt=0)
    interval_dispersion: float = Field(ge=0)


class WalletSimConfig(_Base):
    avg_ticket_inr: float = Field(gt=0)
    p2m_avg_ticket_inr: float = Field(gt=0)
    p2m_share: float = Field(ge=0, le=1)
    p2m_under_500_share: float = Field(ge=0, le=1)
    monthly_txn_count_median: float = Field(gt=0)
    cash_only_share: float = Field(ge=0, le=1)


class UtilitySimConfig(_Base):
    no_utility_share: float = Field(ge=0, le=1)
    billing_cycle_days: int = Field(gt=0)
    base_bill_inr: float = Field(gt=0)


class LocationSimConfig(_Base):
    n_zones: int = Field(gt=1)
    seasonal_migrant_share: float = Field(ge=0, le=1)
    migration_period_days: float = Field(gt=0)
    migration_period_jitter: float = Field(ge=0)


class DemographicSimConfig(_Base):
    female_share: float = Field(ge=0, le=1)
    rural_share: float = Field(ge=0, le=1)
    female_wallet_activity_multiplier: float = Field(gt=0)
    rural_wallet_activity_multiplier: float = Field(gt=0)
    rural_utility_coverage_multiplier: float = Field(gt=0)
    migrant_utility_coverage_multiplier: float = Field(gt=0)
    female_shared_handset_share: float = Field(default=0.0, ge=0, le=1)
    rural_shared_handset_share: float = Field(default=0.0, ge=0, le=1)
    shared_handset_irregularity: float = Field(default=0.0, ge=0)
    shared_handset_frequency_multiplier: float = Field(default=1.0, gt=0)


class SimulationConfig(_Base):
    recharge: RechargeSimConfig
    wallet: WalletSimConfig
    utility: UtilitySimConfig
    location: LocationSimConfig
    signal_to_noise: float = Field(ge=0, le=1)
    demographics: DemographicSimConfig


class SmoteConfig(_Base):
    enabled: bool = True
    sampling_strategy: float = Field(default=0.35, gt=0, le=1.0)
    k_neighbors: int = Field(default=5, ge=1)


class EstimatorConfig(_Base):
    scale_features: bool = False
    grid: dict[str, list[Any]]


class CalibrationConfig(_Base):
    enabled: bool = True
    method: Literal["isotonic", "sigmoid"] = "isotonic"


class EarlyStoppingConfig(_Base):
    enabled: bool = True
    rounds: int = Field(default=60, gt=0)
    holdout_fraction: float = Field(default=0.15, gt=0.0, lt=0.5)


class ModelsConfig(_Base):
    smote: SmoteConfig = SmoteConfig()
    early_stopping: EarlyStoppingConfig = EarlyStoppingConfig()
    logistic_regression: EstimatorConfig
    random_forest: EstimatorConfig
    xgboost: EstimatorConfig
    selection_metric: str = "roc_auc"
    selection_tolerance: float = Field(default=0.002, ge=0)
    champion: str = "auto"
    calibration: CalibrationConfig = CalibrationConfig()


class ProtectedAttributeConfig(_Base):
    privileged: str
    unprivileged: str


class ProxySuppressionConfig(_Base):
    enabled: bool = True
    association_threshold: float = Field(default=0.15, gt=0, le=1)
    max_features: int = Field(default=4, gt=0)


class MitigationConfig(_Base):
    method: Literal["reweighing"] = "reweighing"
    enabled: bool = True
    max_auc_degradation: float = Field(default=0.05, ge=0)
    proxy_suppression: ProxySuppressionConfig = ProxySuppressionConfig()


class FairnessConfig(_Base):
    attributes: dict[str, ProtectedAttributeConfig]
    disparate_impact_floor: float = Field(default=0.80, gt=0, le=1)
    equalized_odds_tolerance: float = Field(default=0.10, ge=0)
    mitigation: MitigationConfig = MitigationConfig()


class ScorecardConfig(_Base):
    base_score: int = 600
    base_odds: float = Field(default=20.0, gt=0)
    pdo: int = Field(default=50, gt=0)
    min_score: int = 0
    max_score: int = 1000

    @model_validator(mode="after")
    def _range_ok(self) -> ScorecardConfig:
        if self.min_score >= self.max_score:
            raise ValueError("min_score must be below max_score")
        if not self.min_score <= self.base_score <= self.max_score:
            raise ValueError("base_score must lie inside [min_score, max_score]")
        return self


class TierConfig(_Base):
    name: str
    min_score: int


class PolicyConfig(_Base):
    tiers: list[TierConfig]
    approval_max_pd: float = Field(gt=0, lt=1)
    referral_max_pd: float = Field(gt=0, lt=1)
    multiple_of_monthly_income: dict[str, float]
    absolute_cap_inr: float = Field(gt=0)
    absolute_floor_inr: float = Field(gt=0)
    max_foir: float = Field(gt=0, le=1)
    indicative_tenure_months: int = Field(gt=0)
    indicative_annual_rate: dict[str, float]

    @model_validator(mode="after")
    def _consistent(self) -> PolicyConfig:
        if self.referral_max_pd < self.approval_max_pd:
            raise ValueError("referral_max_pd must be >= approval_max_pd")
        if self.absolute_floor_inr > self.absolute_cap_inr:
            raise ValueError("absolute_floor_inr must be <= absolute_cap_inr")
        names = [t.name for t in self.tiers]
        if len(set(names)) != len(names):
            raise ValueError("tier names must be unique")
        for mapping, label in (
            (self.multiple_of_monthly_income, "multiple_of_monthly_income"),
            (self.indicative_annual_rate, "indicative_annual_rate"),
        ):
            missing = set(names) - set(mapping)
            if missing:
                raise ValueError(f"{label} is missing tiers: {sorted(missing)}")
        return self

    @property
    def sorted_tiers(self) -> list[TierConfig]:
        """Tiers from most creditworthy to least."""
        return sorted(self.tiers, key=lambda t: t.min_score, reverse=True)


class ExplainabilityConfig(_Base):
    background_sample: int = Field(default=500, gt=0)
    global_sample: int = Field(default=5000, gt=0)
    top_k_local: int = Field(default=6, gt=0)
    max_recommendations: int = Field(default=3, gt=0)
    recommendation_target_percentile: float = Field(default=0.70, gt=0, lt=1)


class ServiceConfig(_Base):
    host: str = "0.0.0.0"
    port: int = 8000
    model_path: Path = Path("artifacts/models/champion.joblib")
    api_keys: list[str] = Field(default_factory=list)
    require_auth: bool = False
    audit_log_path: Path = Path("audit/decisions.jsonl")
    audit_enabled: bool = True
    max_batch_size: int = Field(default=500, gt=0)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    @model_validator(mode="after")
    def _auth_needs_keys(self) -> ServiceConfig:
        if self.require_auth and not self.api_keys:
            raise ValueError("require_auth is on but no api_keys were configured")
        return self


class LoggingConfig(_Base):
    level: str = "INFO"
    # Aliased because `json` shadows a BaseModel attribute; the YAML key stays
    # `json` so the config file reads naturally.
    json_output: bool = Field(default=True, alias="json")

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #


class AppConfig(BaseSettings):
    """Root configuration object."""

    model_config = SettingsConfigDict(
        env_prefix="CREDITSCORE_",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )

    project: ProjectConfig = ProjectConfig()
    data: DataConfig = DataConfig()
    simulation: SimulationConfig
    models: ModelsConfig
    fairness: FairnessConfig
    scorecard: ScorecardConfig = ScorecardConfig()
    policy: PolicyConfig
    explainability: ExplainabilityConfig = ExplainabilityConfig()
    service: ServiceConfig = ServiceConfig()
    logging: LoggingConfig = LoggingConfig()

    # ------------------------------------------------------------------ api --

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],  # noqa: ARG003 - pydantic-settings hook signature
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Environment variables outrank the YAML file.

        pydantic-settings ranks ``init_settings`` highest by default, which
        would make the YAML we pass to ``__init__`` unoverridable. Demoting it
        below the environment restores the documented precedence: defaults <
        YAML < ``.env`` < environment.
        """
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    @classmethod
    def load(cls, path: str | Path | None = None) -> AppConfig:
        """Read YAML, then let ``CREDITSCORE_*`` environment variables override it."""
        resolved = Path(path or os.environ.get(ENV_CONFIG_PATH) or DEFAULT_CONFIG_PATH)
        if not resolved.exists():
            raise FileNotFoundError(
                f"configuration file not found: {resolved}. "
                f"Set {ENV_CONFIG_PATH} or run from the repository root."
            )
        with resolved.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(**raw)

    def fingerprint(self) -> str:
        """Stable SHA-256 over the resolved config, minus runtime-only sections.

        Serving options (ports, API keys, audit paths) do not influence a score
        and are excluded so that redeploying does not invalidate an artefact.
        """
        payload = self.model_dump(mode="json", exclude={"service", "logging"})
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def ensure_dirs(self) -> None:
        for directory in (
            self.project.models_dir,
            self.project.reports_dir,
            self.project.figures_dir,
            self.project.data_dir / "raw",
            self.project.data_dir / "processed",
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def get_config(path: str | None = None) -> AppConfig:
    """Process-wide cached config accessor."""
    return AppConfig.load(path)
