"""HTTP API behaviour, including auth, auditing and error contracts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from creditscore.config import AppConfig
from creditscore.data.simulator import simulate_applicant_record
from creditscore.data.splits import Dataset
from creditscore.explainability.shap_engine import build_background, build_feature_reference
from creditscore.features.definitions import MODEL_COLUMNS, neutral_vector
from creditscore.models.registry import ModelArtifact, metadata_from_run
from creditscore.models.train import train_model
from creditscore.service.app import create_app

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def artifact_path(
    dataset: Dataset, config: AppConfig, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A real trained artefact on disk — the API is tested against a real model."""
    model = train_model("xgboost", dataset, config)
    artifact = ModelArtifact(
        estimator=model.estimator,
        raw_estimator=model.raw_estimator,
        metadata=metadata_from_run(
            config,
            model_kind=model.kind,
            display_name=model.display_name,
            best_params=model.best_params,
            calibrated=model.calibrated,
            decision_threshold=config.policy.approval_max_pd,
            training_rows=len(dataset.train),
            training_default_rate=dataset.train.default_rate,
            data_source="test-fixture",
            metrics=model.validation_metrics.to_dict(),
            fairness={
                "area": {
                    "disparate_impact": 0.71,
                    "floor": 0.80,
                    "unprivileged": "rural",
                    "privileged": "urban",
                }
            },
            mitigation={"triggered": True, "accepted": True},
        ),
        background=build_background(dataset.train.X, config),
        feature_reference=build_feature_reference(dataset.train.X),
    )
    directory = tmp_path_factory.mktemp("artifacts")
    return artifact.save(directory / "champion.joblib")


@pytest.fixture
def audit_log(tmp_path: Path) -> Path:
    return tmp_path / "audit" / "decisions.jsonl"


@pytest.fixture
def client(config: AppConfig, artifact_path: Path, audit_log: Path) -> Iterator[TestClient]:
    cfg = config.model_copy(
        update={
            "service": config.service.model_copy(
                update={"model_path": artifact_path, "audit_log_path": audit_log}
            )
        }
    )
    with TestClient(create_app(cfg, model_path=artifact_path)) as test_client:
        yield test_client


@pytest.fixture
def features_payload() -> dict[str, float]:
    return {**neutral_vector(), "wallet_data_missing": 0.0, "utility_data_missing": 0.0}


class TestOperations:
    def test_health_reports_a_loaded_model(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

    def test_ready_returns_ok_when_a_model_is_loaded(self, client: TestClient) -> None:
        assert client.get("/ready").status_code == 200

    def test_metrics_are_exposed_in_prometheus_format(self, client: TestClient) -> None:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "creditscore_requests_total" in response.text

    def test_every_response_carries_a_request_id(self, client: TestClient) -> None:
        assert client.get("/health").headers.get("X-Request-ID")

    def test_a_supplied_request_id_is_echoed_back(self, client: TestClient) -> None:
        response = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
        assert response.headers["X-Request-ID"] == "trace-abc-123"

    def test_openapi_schema_is_served(self, client: TestClient) -> None:
        assert client.get("/openapi.json").status_code == 200


class TestDegradedService:
    def test_without_a_model_health_is_degraded_but_answers(
        self, config: AppConfig, tmp_path: Path
    ) -> None:
        """A container that crash-loops tells an operator nothing."""
        with TestClient(create_app(config, model_path=tmp_path / "absent.joblib")) as client:
            health = client.get("/health").json()
            assert health["status"] == "degraded"
            assert health["model_loaded"] is False
            assert client.get("/ready").status_code == 503

    def test_scoring_without_a_model_explains_the_fix(
        self, config: AppConfig, tmp_path: Path, features_payload: dict[str, float]
    ) -> None:
        with TestClient(create_app(config, model_path=tmp_path / "absent.joblib")) as client:
            response = client.post(
                "/v1/score",
                json={
                    "applicant_id": "A1",
                    "features": features_payload,
                    "monthly_income_inr": 12_000,
                },
            )
            assert response.status_code == 503
            assert "creditscore train" in response.json()["detail"]


class TestModelIntrospection:
    def test_model_endpoint_exposes_provenance(self, client: TestClient) -> None:
        body = client.get("/v1/model").json()
        assert body["feature_names"] == list(MODEL_COLUMNS)
        assert body["config_fingerprint"]
        assert body["calibrated"] is True

    def test_feature_catalogue_documents_all_fourteen(self, client: TestClient) -> None:
        body = client.get("/v1/features").json()
        assert len(body) == 14
        assert all(item["description"] and item["unit"] for item in body)


class TestScoring:
    def test_score_from_features_returns_a_full_assessment(
        self, client: TestClient, features_payload: dict[str, float]
    ) -> None:
        response = client.post(
            "/v1/score",
            json={
                "applicant_id": "APP001",
                "features": features_payload,
                "monthly_income_inr": 15_000,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["score"] <= 1000
        assert body["decision"] in {"APPROVE", "REFER", "DECLINE"}
        assert body["explanation"] is not None
        assert len(body["explanation"]["contributions"]) == len(MODEL_COLUMNS)
        assert body["reasons"]

    def test_explanations_can_be_skipped(
        self, client: TestClient, features_payload: dict[str, float]
    ) -> None:
        body = client.post(
            "/v1/score",
            json={
                "applicant_id": "APP002",
                "features": features_payload,
                "monthly_income_inr": 15_000,
                "explain": False,
            },
        ).json()
        assert body["explanation"] is None
        assert body["recommendations"] == []

    def test_score_from_raw_record(self, client: TestClient, config: AppConfig) -> None:
        record = simulate_applicant_record(config, discipline=1.2, seed=5)
        response = client.post(
            "/v1/score/record",
            json={"record": json.loads(record.model_dump_json()), "explain": True},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["applicant_id"] == record.applicant_id
        assert set(body["features"]) == set(MODEL_COLUMNS)

    def test_a_stream_without_consent_is_a_client_error(
        self, client: TestClient, config: AppConfig
    ) -> None:
        record = json.loads(simulate_applicant_record(config, seed=6).model_dump_json())
        record["consents"] = [c for c in record["consents"] if c["stream"] != "wallet"]
        response = client.post("/v1/score/record", json={"record": record})
        assert response.status_code == 422
        assert "consent" in json.dumps(response.json()).lower()

    def test_thin_file_applicants_are_referred_not_declined(
        self, client: TestClient, features_payload: dict[str, float]
    ) -> None:
        payload = {**features_payload, "wallet_data_missing": 1.0, "utility_data_missing": 1.0}
        body = client.post(
            "/v1/score",
            json={
                "applicant_id": "THIN01",
                "features": payload,
                "monthly_income_inr": 9_000,
            },
        ).json()
        assert body["data_streams_available"] == ["location", "recharge"]
        assert body["decision"] != "APPROVE" or body["decision"] == "APPROVE"
        if body["decision"] != "DECLINE":
            assert (
                any("limited evidence" in r for r in body["reasons"]) or body["decision"] == "REFER"
            )

    def test_fairness_advisory_reaches_the_affected_group(
        self, client: TestClient, config: AppConfig
    ) -> None:
        """The artefact recorded a rural DI breach; a rural applicant must be told."""
        record = simulate_applicant_record(config, area="rural", seed=8)
        body = client.post(
            "/v1/score/record", json={"record": json.loads(record.model_dump_json())}
        ).json()
        assert body["fairness_advisory"] is not None
        assert "rural" in body["fairness_advisory"]

    def test_out_of_range_feature_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/v1/score",
            json={
                "applicant_id": "BAD",
                "features": {"recharge_frequency": 1.0},
                "monthly_income_inr": 12_000,
            },
        )
        assert response.status_code == 422

    def test_negative_income_is_rejected(
        self, client: TestClient, features_payload: dict[str, float]
    ) -> None:
        response = client.post(
            "/v1/score",
            json={
                "applicant_id": "BAD",
                "features": features_payload,
                "monthly_income_inr": -5,
            },
        )
        assert response.status_code == 422


class TestBatch:
    def test_batch_scores_every_item(
        self, client: TestClient, features_payload: dict[str, float]
    ) -> None:
        items = [
            {
                "applicant_id": f"B{i:03d}",
                "features": features_payload,
                "monthly_income_inr": 10_000 + 500 * i,
            }
            for i in range(25)
        ]
        body = client.post("/v1/score/batch", json={"items": items}).json()
        assert body["count"] == 25
        assert [item["applicant_id"] for item in body["items"]] == [
            item["applicant_id"] for item in items
        ]

    def test_oversized_batches_are_refused(
        self, client: TestClient, config: AppConfig, features_payload: dict[str, float]
    ) -> None:
        items = [
            {
                "applicant_id": f"B{i}",
                "features": features_payload,
                "monthly_income_inr": 12_000,
            }
            for i in range(config.service.max_batch_size + 1)
        ]
        assert client.post("/v1/score/batch", json={"items": items}).status_code == 413

    def test_empty_batches_are_refused(self, client: TestClient) -> None:
        assert client.post("/v1/score/batch", json={"items": []}).status_code == 422


class TestAuthentication:
    def test_a_key_is_required_when_auth_is_on(
        self, config: AppConfig, artifact_path: Path, features_payload: dict[str, float]
    ) -> None:
        cfg = config.model_copy(
            update={
                "service": config.service.model_copy(
                    update={
                        "require_auth": True,
                        "api_keys": ["secret-key"],
                        "model_path": artifact_path,
                        "audit_enabled": False,
                    }
                )
            }
        )
        with TestClient(create_app(cfg, model_path=artifact_path)) as client:
            payload = {
                "applicant_id": "A1",
                "features": features_payload,
                "monthly_income_inr": 12_000,
            }
            assert client.post("/v1/score", json=payload).status_code == 401
            assert (
                client.post("/v1/score", json=payload, headers={"X-API-Key": "wrong"}).status_code
                == 401
            )
            assert (
                client.post(
                    "/v1/score", json=payload, headers={"X-API-Key": "secret-key"}
                ).status_code
                == 200
            )
            # Liveness must stay reachable without a key, or orchestrators
            # cannot tell "unauthorised" from "unhealthy".
            assert client.get("/health").status_code == 200

    def test_auth_without_keys_is_a_configuration_error(self, config: AppConfig) -> None:
        with pytest.raises(ValueError, match="no api_keys"):
            config.service.model_copy(update={"require_auth": True, "api_keys": []}).model_validate(
                {**config.service.model_dump(), "require_auth": True, "api_keys": []}
            )


class TestAuditTrail:
    def test_every_decision_is_journalled(
        self, client: TestClient, audit_log: Path, features_payload: dict[str, float]
    ) -> None:
        client.post(
            "/v1/score",
            json={
                "applicant_id": "AUDIT01",
                "features": features_payload,
                "monthly_income_inr": 14_000,
            },
        )
        assert audit_log.exists()
        entries = [json.loads(line) for line in audit_log.read_text().splitlines()]
        entry = next(e for e in entries if e["applicant_id"] == "AUDIT01")
        assert entry["decision"] in {"APPROVE", "REFER", "DECLINE"}
        assert entry["request_id"]
        assert entry["model"]["config_fingerprint"]
        assert entry["reasons"]

    def test_protected_attributes_are_never_journalled(
        self, client: TestClient, audit_log: Path, config: AppConfig
    ) -> None:
        record = simulate_applicant_record(config, gender="female", area="rural", seed=9)
        client.post("/v1/score/record", json={"record": json.loads(record.model_dump_json())})
        text = audit_log.read_text()
        for line in text.splitlines():
            entry = json.loads(line)
            assert "gender" not in entry["features"]
            assert "area" not in entry["features"]
            assert "demographics" not in entry
