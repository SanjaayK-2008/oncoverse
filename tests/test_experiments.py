from oncoverse.experiments import ExperimentTracker


def test_experiment_tracker_lifecycle_and_comparison(tmp_path):
    tracker = ExperimentTracker(tmp_path / "experiments")
    first = tracker.create("synthetic-a", config={"model": {"name": "mlp", "params": {"hidden_dims": [8]}}}, seed=7)
    second = tracker.create("synthetic-b", config={"model": {"name": "random_forest"}}, seed=7)
    tracker.update(first["experiment_id"], status="completed", metrics={"test": {"accuracy": 0.8}})
    tracker.update(second["experiment_id"], status="failed", error="synthetic test failure")
    assert len(tracker.list(status="completed")) == 1
    assert tracker.get(first["experiment_id"])["metrics"]["test"]["accuracy"] == 0.8
    comparison = tracker.compare([first["experiment_id"], second["experiment_id"]])
    assert len(comparison) == 2
    assert "metric.test.accuracy" in comparison.columns
