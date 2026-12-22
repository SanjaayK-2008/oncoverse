from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import json

import numpy as np
import pandas as pd

from oncoverse.data import create_preprocessor, load_dataset, split_dataset, validate_or_raise
from oncoverse.inference import Predictor
from oncoverse.models import create_model, load_checkpoint
from oncoverse.training import Trainer
from tests.fixtures.synthetic import synthetic_frame


def run_smoke(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = []
    frame = synthetic_frame(240, 8)
    frame.attrs["synthetic"] = True
    dataset_path = output_dir / "synthetic_test_dataset.csv"
    frame.to_csv(dataset_path, index=False)
    steps.append("1. Created clearly labeled synthetic test dataset")

    data = load_dataset(dataset_path)
    report = validate_or_raise(data, target="label")
    steps.append("2. Loaded and validated dataset")
    y = data.pop("label").to_numpy()
    split = split_dataset(data, y, test_size=0.2, validation_size=0.2, strategy="stratified", seed=42)
    steps.append("3. Split data with stratification")
    preprocessor = create_preprocessor()(split.X_train, split.y_train)
    X_train = preprocessor.transform(split.X_train)
    X_val = preprocessor.transform(split.X_val)
    X_test = preprocessor.transform(split.X_test)
    steps.append("4. Fitted preprocessing on training data only")
    model = create_model("logistic_regression")
    steps.append("5. Created baseline model")
    result = Trainer(task="classification", device="cpu", output_dir=output_dir / "checkpoints").fit(
        model, X_train, split.y_train, X_val, split.y_val, checkpoint_name="smoke", preprocessor=preprocessor,
        feature_names=preprocessor.feature_names_out_, verbose=False,
    )
    steps.append("6. Trained baseline model")
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index("positive")]
    y_binary = (split.y_test == "positive").astype(int)
    metrics = {
        "accuracy": float(accuracy_score(split.y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(split.y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_binary, probabilities)),
    }
    steps.append("7. Evaluated held-out synthetic test data")
    checkpoint_path = Path(result.checkpoint_path)
    assert checkpoint_path.is_file()
    steps.append("8. Saved complete checkpoint")
    restored = load_checkpoint(checkpoint_path)
    steps.append("9. Reloaded checkpoint")
    predictor = Predictor(checkpoint_path)
    records = predictor.predict_records(split.X_test)
    steps.append("10. Performed inference with bundled preprocessing")
    export_path = predictor.export(split.X_test, output_dir / "predictions.csv")
    exported = pd.read_csv(export_path)
    assert len(exported) == len(split.X_test)
    steps.append("11. Exported prediction results")
    np.testing.assert_array_equal(predictions, restored["model"].predict(X_test))
    assert len(records) == len(split.X_test)
    steps.append("12. Confirmed end-to-end pipeline integrity")
    summary = {
        "status": "passed", "synthetic_data_only": True, "steps": steps,
        "dataset": report.to_dict(), "metrics": metrics, "checkpoint": str(checkpoint_path),
        "predictions": str(export_path), "history": result.history,
    }
    (output_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the 12-step synthetic OncoVerse smoke test")
    parser.add_argument("--output-dir", default="artifacts/smoke_test")
    args = parser.parse_args()
    print(json.dumps(run_smoke(Path(args.output_dir)), indent=2, default=str))
