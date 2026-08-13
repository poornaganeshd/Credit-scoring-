"""Configuration layering, validation and fingerprinting.

The fingerprint is what ties a score back to the settings that produced it, so
its behaviour under change is a correctness property, not a detail.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from creditscore.config import ENV_CONFIG_PATH, AppConfig

CONFIG_PATH = Path(__file__).resolve().parents[1] / "conf" / "config.yaml"


class TestLoading:
    def test_shipped_config_is_valid(self) -> None:
        cfg = AppConfig.load(CONFIG_PATH)
        assert cfg.project.name
        assert len(cfg.fairness.attributes) == 3

    def test_a_missing_file_names_the_env_var(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=ENV_CONFIG_PATH):
            AppConfig.load(tmp_path / "nope.yaml")

    def test_environment_overrides_the_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Init kwargs outrank env by default in pydantic-settings; we invert that."""
        monkeypatch.setenv("CREDITSCORE_DATA__N_APPLICANTS", "1234")
        assert AppConfig.load(CONFIG_PATH).data.n_applicants == 1234

    def test_nested_environment_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CREDITSCORE_SERVICE__PORT", "9111")
        assert AppConfig.load(CONFIG_PATH).service.port == 9111

    def test_unknown_keys_are_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("project:\n  name: x\n  nonsense: 1\n")
        with pytest.raises(ValueError):
            AppConfig.load(path)


class TestFingerprint:
    def test_is_stable_across_loads(self) -> None:
        assert (
            AppConfig.load(CONFIG_PATH).fingerprint() == AppConfig.load(CONFIG_PATH).fingerprint()
        )

    def test_changes_when_modelling_changes(self) -> None:
        cfg = AppConfig.load(CONFIG_PATH)
        altered = cfg.model_copy(
            update={"simulation": cfg.simulation.model_copy(update={"signal_to_noise": 0.11})}
        )
        assert altered.fingerprint() != cfg.fingerprint()

    def test_ignores_runtime_only_settings(self) -> None:
        """Redeploying on a different port must not invalidate an artefact."""
        cfg = AppConfig.load(CONFIG_PATH)
        redeployed = cfg.model_copy(
            update={"service": cfg.service.model_copy(update={"port": 9999})}
        )
        assert redeployed.fingerprint() == cfg.fingerprint()

    def test_is_a_sha256_hex_digest(self) -> None:
        fingerprint = AppConfig.load(CONFIG_PATH).fingerprint()
        assert len(fingerprint) == 64
        assert set(fingerprint) <= set("0123456789abcdef")


class TestValidation:
    def test_split_fractions_must_sum_to_one(self) -> None:
        from creditscore.config import SplitConfig

        with pytest.raises(ValueError, match=r"sum to 1\.0"):
            SplitConfig(train=0.8, validation=0.15, test=0.15)

    def test_config_is_immutable(self) -> None:
        cfg = AppConfig.load(CONFIG_PATH)
        with pytest.raises(ValueError):
            cfg.project.random_state = 7  # type: ignore[misc]

    def test_tiers_are_ordered_most_creditworthy_first(self) -> None:
        cfg = AppConfig.load(CONFIG_PATH)
        scores = [tier.min_score for tier in cfg.policy.sorted_tiers]
        assert scores == sorted(scores, reverse=True)

    def test_ensure_dirs_is_idempotent(self, tmp_path: Path) -> None:
        cfg = AppConfig.load(CONFIG_PATH)
        scoped = cfg.model_copy(
            update={
                "project": cfg.project.model_copy(
                    update={"artifacts_dir": tmp_path / "a", "data_dir": tmp_path / "d"}
                )
            }
        )
        scoped.ensure_dirs()
        scoped.ensure_dirs()
        assert (tmp_path / "a" / "models").is_dir()
        assert (tmp_path / "d" / "raw").is_dir()


def test_config_path_env_var_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_CONFIG_PATH, str(CONFIG_PATH))
    monkeypatch.chdir(os.sep)
    assert AppConfig.load().project.name
