import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from oncoverse.api.app import create_app
from oncoverse.api import routes
from oncoverse.api.dependencies import get_tracker
from oncoverse.data import create_preprocessor
from oncoverse.experiments import ExperimentTracker
from oncoverse.models import create_model, save_checkpoint
from tests.fixtures.synthetic import synthetic_array, synthetic_frame


@pytest.fixture()
def checkpoint(tmp_path: Path) -> Path:
    frame = synthetic_frame(160, 5)
    y = frame.pop("label").to_numpy()
    preprocessor = create_preprocessor()(frame, y)
    X = preprocessor.transform(frame)
    model = create_model("logistic_regression").fit(X, y)
    return save_checkpoint(model, tmp_path / "model.pt", preprocessor=preprocessor, class_names=list(model.classes_))


@pytest.fixture()
def client(tmp_path: Path):
    tracker = ExperimentTracker(tmp_path / "experiments")
    application = create_app()
    application.dependency_overrides[get_tracker] = lambda: tracker
    with TestClient(application) as test_client:
        yield test_client, tracker


def test_service_metadata_health_system_and_models(client):
    test_client, _ = client
    root = test_client.get("/")
    assert root.status_code == 200
    assert root.json()["status"] == "ready"
    assert "not a clinical diagnostic system" in root.json()["notice"]

    health = test_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    system = test_client.get("/system")
    assert system.status_code == 200
    assert system.json()["device"]["torch"]
    assert system.json()["packages"]["numpy"]

    models = test_client.get("/models")
    assert models.status_code == 200
    assert models.json()["count"] == len(models.json()["models"])
    assert models.json()["count"] >= 9


def test_dataset_inspection_upload(client):
    test_client, _ = client
    frame = synthetic_frame(60, 4)
    csv = frame.to_csv(index=False).encode()
    response = test_client.post("/data/inspect", files={"file": ("synthetic.csv", csv, "text/csv")}, data={"target": "label"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["format"] == "csv"
    assert payload["summary"]["n_samples"] == 60
    assert payload["validation"]["valid"] is True

    rejected = test_client.post("/data/inspect", files={"file": ("unsafe.txt", b"data", "text/plain")})
    assert rejected.status_code == 400


def test_prediction_from_records_rows_and_upload(client, checkpoint: Path):
    test_client, _ = client
    frame = synthetic_frame(80, 5).iloc[:3]
    json_frame = frame.astype(object).where(pd.notna(frame), None)
    records = json_frame.to_dict(orient="records")
    response = test_client.post("/predict", json={"checkpoint": str(checkpoint), "records": records})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["task"] == "classification"
    assert payload["n_predictions"] == 3
    assert all(row["prediction"] in {"positive", "negative"} for row in payload["predictions"])

    rows_response = test_client.post(
        "/predict",
        json={"checkpoint": str(checkpoint), "rows": json_frame.to_numpy().tolist(), "columns": frame.columns.tolist()},
    )
    assert rows_response.status_code == 200, rows_response.text
    assert [row["prediction"] for row in rows_response.json()["predictions"]] == [row["prediction"] for row in payload["predictions"]]

    upload_response = test_client.post(
        "/predict/upload",
        data={"checkpoint": str(checkpoint)},
        files={"file": ("records.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert upload_response.status_code == 200, upload_response.text
    assert upload_response.json()["n_predictions"] == 3

    missing = test_client.post("/predict", json={"checkpoint": str(checkpoint.with_name("missing.pt")), "records": records})
    assert missing.status_code == 400
    invalid = test_client.post("/predict", json={"checkpoint": str(checkpoint), "records": []})
    assert invalid.status_code == 422


def test_experiment_listing_and_missing_record(client):
    test_client, tracker = client
    response = test_client.get("/experiments")
    assert response.status_code == 200
    assert response.json() == {"count": 0, "experiments": []}

    record = tracker.create("synthetic-api-test", config={"name": "synthetic-api-test"})
    listing = test_client.get("/experiments")
    assert listing.json()["count"] == 1
    detail = test_client.get(f"/experiments/{record['experiment_id']}")
    assert detail.status_code == 200
    assert detail.json()["name"] == "synthetic-api-test"

    assert test_client.get("/experiments/does-not-exist").status_code == 404


def experiment_config():
    X, y = synthetic_array(80, 5, seed=23)
    return {
        "experiment": {"name": "synthetic-api-run", "seed": 23},
        "data": {
            "target": "label", "X": X.tolist(), "y": y.tolist(),
            "test_size": 0.25, "validation_size": 0.2, "split_strategy": "auto",
            "preprocessing": {"scaling": "standard", "impute_strategy": "none"},
        },
        "model": {"name": "logistic_regression"},
        "training": {
            "task": "classification", "device": "cpu", "epochs": 1,
            "generate_plots": False, "verbose": False, "early_stopping_patience": None,
        },
    }


def test_synchronous_experiment_endpoint(client):
    test_client, tracker = client
    response = test_client.post(
        "/experiments/run",
        json={"config": experiment_config(), "name": "synchronous-synthetic", "background": False},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "completed"
    record = payload["experiment"]
    assert record["status"] == "completed"
    assert record["metrics"]["test"]["accuracy"] is not None
    assert Path(record["checkpoint"]).is_file()
    assert tracker.get(record["experiment_id"])["status"] == "completed"


def test_background_experiment_endpoint(client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_client, tracker = client
    monkeypatch.setattr(routes, "ARTIFACTS_DIR", tmp_path / "api-artifacts")
    response = test_client.post(
        "/experiments/run",
        json={"config": experiment_config(), "name": "background-synthetic", "background": True},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "accepted"
    job_path = routes.ARTIFACTS_DIR / "jobs" / f"{payload['job_id']}.json"
    job = json.loads(job_path.read_text(encoding="utf-8"))
    assert job["status"] == "completed"
    assert tracker.get(job["experiment_id"])["status"] == "completed"
