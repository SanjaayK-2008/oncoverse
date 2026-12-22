from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from oncoverse.api.app import create_app
from oncoverse.api.dependencies import IntegrationRateLimiter
from oncoverse.core.exceptions import ConfigurationError, RegistryError
from oncoverse.integrations.config import load_integration_config, validate_integration_config
from oncoverse.integrations.plugins import PLUGIN_REGISTRY, PluginRegistry, redact_secrets, register_plugin
from oncoverse.integrations.runtime import IntegrationRuntime


def test_integration_config_defaults_overrides_and_validation():
    config = load_integration_config(overrides={"streaming.max_queue_size": 8})
    assert config["streaming"]["max_queue_size"] == 8
    assert config["hardware"]["read_only"] is True
    assert config["hardware"]["allow_actuation"] is False
    runtime = IntegrationRuntime(config)
    updated = runtime.update({"streaming": {"max_history": 12}, "hardware.allow_actuation": True})
    assert updated["streaming"]["max_history"] == 12
    assert updated["streaming"]["max_queue_size"] == 8
    with pytest.raises(ConfigurationError):
        runtime.update({"bots": {"api_token": "not-allowed"}})
    with pytest.raises(ConfigurationError):
        validate_integration_config({**config, "streaming": {**config["streaming"], "max_queue_size": 0}})


def test_plugin_registry_lifecycle_health_and_secret_redaction():
    registry = PluginRegistry()
    closed = []

    class Instance:
        def close(self):
            closed.append(True)

    def initialize(name: str, token: str):
        assert token == "secret-value"
        return Instance()

    definition = register_plugin(
        "synthetic-test", version="1.0", description="Synthetic test plugin",
        capabilities=("testing",), config_schema={
            "type": "object", "required": ["name", "token"],
            "properties": {"name": {"type": "string"}, "token": {"type": "string"}},
        },
        initializer=initialize, health_check=lambda instance: {"status": "ok", "synthetic": True},
    )
    registry.register(definition)
    safe = registry.configure("synthetic-test", {"name": "demo", "token": "secret-value"})
    assert safe["token"] == "***REDACTED***"
    assert registry.enable("synthetic-test")["status"] == "ready"
    assert registry.health("synthetic-test")["synthetic"] is True
    assert registry.get("synthetic-test") is not None
    assert "secret-value" not in str(registry.list())
    registry.disable("synthetic-test")
    assert closed == [True]
    with pytest.raises(RegistryError):
        registry.get("synthetic-test")


def test_redact_secrets_recurses_and_preserves_public_values():
    payload = redact_secrets({"api_key": "abc", "nested": {"password": "xyz", "value": 3}})
    assert payload == {"api_key": "***REDACTED***", "nested": {"password": "***REDACTED***", "value": 3}}


def test_integration_api_config_optional_auth_and_dependency_status(monkeypatch):
    monkeypatch.delenv("ONCOVERSE_API_KEY", raising=False)
    with TestClient(create_app()) as client:
        response = client.get("/integrations/config")
        assert response.status_code == 200
        assert response.json()["config"]["hardware"]["allow_actuation"] is False
        dependencies = client.get("/integrations/dependencies")
        assert dependencies.status_code == 200
        assert dependencies.json()["count"] > 0

        monkeypatch.setenv("ONCOVERSE_API_KEY", "test-only-key")
        assert client.get("/integrations/config").status_code == 401
        authorized = client.get("/integrations/config", headers={"X-OncoVerse-Key": "test-only-key"})
        assert authorized.status_code == 200


def test_integration_rate_limiter_rejects_excess_requests():
    from fastapi import HTTPException

    limiter = IntegrationRateLimiter(limit=1, window_seconds=60)
    request = Request({"type": "http", "method": "GET", "path": "/integrations/test", "client": ("127.0.0.1", 1), "headers": []})
    limiter(request)
    with pytest.raises(HTTPException) as error:
        limiter(request)
    assert error.value.status_code == 429
