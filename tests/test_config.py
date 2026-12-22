from pathlib import Path

import pytest

from oncoverse.core.config import apply_overrides, load_config, save_config_snapshot
from oncoverse.core.exceptions import ConfigurationError


def test_default_config_and_dotted_overrides():
    config = load_config()
    updated = apply_overrides(config, ["model.name=mlp", "training.epochs=3", "experiment.seed=7"])
    assert updated["data"]["target"] == "label"
    assert updated["model"]["name"] == "mlp"
    assert updated["training"]["epochs"] == 3
    assert updated["experiment"]["seed"] == 7


def test_config_snapshot_is_readable_yaml(tmp_path: Path):
    config = load_config()
    path = save_config_snapshot(config, tmp_path / "snapshot.yaml")
    assert path.is_file()
    assert "_snapshot" in path.read_text(encoding="utf-8")


def test_invalid_config_override_rejected():
    with pytest.raises(ConfigurationError):
        apply_overrides(load_config(), ["training.epochs=0"])
