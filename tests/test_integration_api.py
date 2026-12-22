from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from oncoverse.api.app import create_app
from oncoverse.api.integration_routes import bots as bot_routes
from oncoverse.integrations.runtime import INTEGRATION_RUNTIME
from oncoverse.models import create_model, save_checkpoint


@pytest.fixture(autouse=True)
def reset_bot_routes(monkeypatch):
    monkeypatch.delenv("ONCOVERSE_API_KEY", raising=False)
    bot_routes._MANAGER = None
    bot_routes._RECEIVER = None
    bot_routes._RECEIVER_ID = None
    yield
    if bot_routes._MANAGER is not None:
        bot_routes._MANAGER.close()
    bot_routes._MANAGER = None
    bot_routes._RECEIVER = None
    bot_routes._RECEIVER_ID = None


def test_bot_mock_routes_events_and_sensitive_payload_rejection():
    with TestClient(create_app()) as client:
        configured = client.post("/integrations/bots/configure", json={
            "enabled": False,
            "adapters": {"synthetic-output": {"kind": "mock"}},
            "notifications": {"experiment.completed": "synthetic-output"},
            "replace": True,
        })
        assert configured.status_code == 200, configured.text
        assert configured.json()["data"]["adapters"]["synthetic-output"]["mock"] is True
        assert client.post("/integrations/bots/adapters/synthetic-output/connect").status_code == 200
        route = client.post("/integrations/bots/routes", json={
            "topics": ["experiment.completed"], "destination": "synthetic-output",
        })
        assert route.status_code == 200
        published = client.post("/integrations/bots/events", json={
            "event_type": "experiment.completed",
            "payload": {"experiment_id": "synthetic-check", "status": "completed", "metrics": {"accuracy": 0.5}},
        })
        assert published.status_code == 200, published.text
        assert all(item["success"] for item in published.json()["data"]["results"])
        assert all(item["status"] == "mock_sent" for item in published.json()["data"]["results"])
        rejected = client.post("/integrations/bots/events", json={
            "event_type": "experiment.completed", "payload": {"patient_id": "synthetic-only"},
        })
        assert rejected.status_code == 400
        assert "Sensitive" in rejected.json()["detail"]
        assert client.post("/integrations/bots/adapters/synthetic-output/disconnect").status_code == 200


def test_incoming_webhook_requires_signature_and_prevents_replay(monkeypatch):
    monkeypatch.setenv("ONCOVERSE_TEST_WEBHOOK_SECRET", "test-only-webhook-secret")
    INTEGRATION_RUNTIME.update({"bots.webhook_receiver": {
        "secret_env": "ONCOVERSE_TEST_WEBHOOK_SECRET",
        "allowed_topics": ["experiment.completed"],
        "max_body_bytes": 4096,
    }})
    body = json.dumps({
        "event_id": "synthetic-webhook-event",
        "event_type": "experiment.completed",
        "payload": {"status": "completed"},
    }, separators=(",", ":")).encode()
    timestamp = str(time.time())
    secret = os.environ["ONCOVERSE_TEST_WEBHOOK_SECRET"]
    signature = "sha256=" + hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    headers = {
        "X-OncoVerse-Signature-256": signature,
        "X-OncoVerse-Timestamp": timestamp,
        "X-OncoVerse-Event": "experiment.completed",
    }
    with TestClient(create_app()) as client:
        assert client.post("/integrations/bots/webhook", content=body, headers={"Content-Type": "application/json"}).status_code == 400
        headers["Content-Type"] = "application/json"
        accepted = client.post("/integrations/bots/webhook", content=body, headers=headers)
        assert accepted.status_code == 200, accepted.text
        replay = client.post("/integrations/bots/webhook", content=body, headers=headers)
        assert replay.status_code == 400
        assert "already processed" in replay.json()["detail"]


def test_deployment_api_exports_and_verifies_synthetic_torch_checkpoint(tmp_path: Path):
    model = create_model(
        "mlp", input_dim=4, output_dim=2, task="classification",
        params={"hidden_dims": [8], "dropout": 0.0, "batch_norm": False},
    )
    checkpoint = save_checkpoint(model, tmp_path / "synthetic.pt")
    previous_output = INTEGRATION_RUNTIME.config["deployment"]["output_dir"]
    INTEGRATION_RUNTIME.update({"deployment.output_dir": str(tmp_path / "deployments")})
    try:
        with TestClient(create_app()) as client:
            status = client.get("/integrations/deployment")
            assert status.status_code == 200
            assert status.json()["deployment_performed"] is False
            request = {
                "checkpoint": str(checkpoint),
                "sample_input": np.random.default_rng(7).normal(size=(4, 4)).tolist(),
                "trusted_checkpoint": True,
                "export_format": "torchscript",
                "deployment_name": "synthetic-test",
                "batch_sizes": [1, 2],
                "repeats": 1,
                "warmup": 0,
            }
            exported = client.post("/integrations/deployment/export", json=request)
            assert exported.status_code == 200, exported.text
            report = exported.json()["data"]
            assert report["passed"] is True
            assert report["deployment_claimed"] is False
            assert report["deployment_ready"] is False
            assert report["artifact"] is not None
            metadata = report["metadata_path"]
            verified = client.post("/integrations/deployment/verify", json={"metadata": metadata})
            assert verified.status_code == 200, verified.text
            assert verified.json()["data"]["passed"] is True
            request.pop("trusted_checkpoint")
            assert client.post("/integrations/deployment/export", json=request).status_code == 422
    finally:
        INTEGRATION_RUNTIME.update({"deployment.output_dir": previous_output})
