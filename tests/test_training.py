from pathlib import Path

import numpy as np

from oncoverse.models import create_model, load_checkpoint
from oncoverse.training import Trainer, create_loss
from oncoverse.training.callbacks import Callback
from tests.fixtures.synthetic import synthetic_array


def test_sklearn_training_and_checkpoint(tmp_path: Path):
    X, y = synthetic_array(120, 5)
    split = 90
    model = create_model("random_forest", params={"n_estimators": 20})
    result = Trainer(task="classification", device="cpu", output_dir=tmp_path).fit(
        model, X[:split], y[:split], X[split:], y[split:], checkpoint_name="rf", verbose=False,
    )
    assert result.history[0]["train_accuracy"] >= 0
    assert Path(result.checkpoint_path).is_file()
    restored = load_checkpoint(result.checkpoint_path)
    np.testing.assert_array_equal(model.predict(X[split:]), restored["model"].predict(X[split:]))


def test_torch_training_balanced_loss_and_best_checkpoint(tmp_path: Path):
    X, y = synthetic_array(160, 5)
    split = 120
    model = create_model({"name": "mlp", "params": {"hidden_dims": [16, 8], "dropout": 0.1, "batch_norm": False}}, input_dim=5, output_dim=2)
    result = Trainer(task="classification", device="cpu", output_dir=tmp_path).fit(
        model, X[:split], y[:split], X[split:], y[split:], epochs=4, batch_size=20,
        learning_rate=0.005, class_weights="balanced", loss_name="focal", verbose=False,
        checkpoint_name="torch", early_stopping_patience=None,
    )
    assert len(result.history) == 4
    assert np.isfinite(result.history[-1]["train_loss"])
    restored = load_checkpoint(result.checkpoint_path)
    np.testing.assert_allclose(model.predict_proba(X[split:]), restored["model"].predict_proba(X[split:]), atol=1e-6)


def test_callback_can_stop_torch_training(tmp_path: Path):
    class StopAfterOneEpoch(Callback):
        def on_epoch_end(self, trainer, epoch, metrics):
            trainer.stop_training = True

    X, y = synthetic_array(80, 4)
    model = create_model(
        {"name": "mlp", "params": {"hidden_dims": [8], "dropout": 0.0, "batch_norm": False}},
        input_dim=4, output_dim=2,
    )
    result = Trainer(task="classification", device="cpu", output_dir=tmp_path).fit(
        model, X, y, epochs=5, batch_size=20, verbose=False,
        early_stopping_patience=None, callbacks=[StopAfterOneEpoch()],
    )
    assert len(result.history) == 1
    assert result.best_epoch == 1


def test_binary_and_regression_losses():
    binary = create_loss("binary_cross_entropy", binary=True, class_weights=[1.0, 2.0])
    loss = binary(__import__("torch").zeros(4, 1), __import__("torch").tensor([0, 1, 0, 1]))
    assert np.isfinite(float(loss))
    regression = create_loss("huber", task="regression")
    assert np.isfinite(float(regression(__import__("torch").zeros(4, 1), __import__("torch").ones(4, 1))))
