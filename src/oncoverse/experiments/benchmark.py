from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from ..models.ml_models import create_sklearn_model
from ..utils.helpers import sanitize_for_json


def benchmark_models(
    model_names: list[str] | None = None,
    *,
    task: str = "classification",
    n_samples: int = 500,
    n_features: int = 20,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    if n_samples < 50 or n_features < 2:
        raise ValueError("Benchmark requires at least 50 samples and 2 features")
    if task == "classification":
        X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=max(2, n_features // 2), n_redundant=0, random_state=seed)
    elif task == "regression":
        X, y = make_regression(n_samples=n_samples, n_features=n_features, noise=5.0, random_state=seed)
    else:
        raise ValueError("task must be classification or regression")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y if task == "classification" else None)
    names = model_names or ["logistic_regression", "random_forest", "gradient_boosting", "extra_trees", "knn", "decision_tree"]
    rows = []
    for name in names:
        model = create_sklearn_model(name, task=task, random_state=seed)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = model.predict(X_test)
        predict_seconds = time.perf_counter() - started
        row: dict[str, Any] = {"model": name, "task": task, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds}
        if task == "classification":
            row["accuracy"] = float(accuracy_score(y_test, predictions))
            if model.supports_probability:
                row["roc_auc"] = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
            else:
                row["roc_auc"] = None
        else:
            row["r2"] = float(r2_score(y_test, predictions))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() == ".json":
            import json
            destination.write_text(json.dumps(sanitize_for_json(frame.to_dict(orient="records")), indent=2), encoding="utf-8")
        else:
            frame.to_csv(destination, index=False)
    return frame
