from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .conversion import feature_matrix, to_numpy
from .contracts import ModelAdapter
from .lazy import import_api, require


def _validate_adapter(adapter: ModelAdapter) -> None:
    if not isinstance(adapter, ModelAdapter):
        raise TypeError("adapter must be a contracts.ModelAdapter instance")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("predictions must contain finite JSON numbers")
    return value


def _prediction_result(adapter: ModelAdapter, data: Any) -> dict[str, Any]:
    values = feature_matrix(data, name="data", ndim=2)
    predictions = to_numpy(adapter.predict(values))
    if predictions.ndim == 0 or predictions.shape[0] != values.shape[0]:
        raise ValueError("predictions must contain one result per input row")
    result: dict[str, Any] = {"predictions": _jsonable(predictions)}
    predict_proba = getattr(adapter, "predict_proba", None)
    if callable(predict_proba):
        try:
            probabilities = predict_proba(values)
        except NotImplementedError:
            probabilities = None
        if probabilities is not None:
            probability_values = to_numpy(probabilities)
            if probability_values.ndim == 0 or probability_values.shape[0] != values.shape[0]:
                raise ValueError("probabilities must contain one result per input row")
            result["probabilities"] = _jsonable(probability_values)
    return result


def _parse_rows(text: str) -> Any:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("input must be a JSON list of numeric rows")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("input must be valid JSON") from exc
    if isinstance(data, dict):
        data = data.get("data")
    if not isinstance(data, list):
        raise ValueError("input must be a JSON list of numeric rows")
    return data


def create_fastapi_app(adapter: ModelAdapter, title: str = "OncoVerse Inference") -> Any:
    """Create a FastAPI app with JSON prediction and health endpoints."""
    _validate_adapter(adapter)
    if not isinstance(title, str) or not title:
        raise ValueError("title must be a non-empty string")
    fastapi = require("fastapi")
    http_exception = import_api("fastapi", "HTTPException")
    app = fastapi.FastAPI(title=title)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    def predict(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or "data" not in payload:
            raise http_exception(status_code=422, detail="request body must contain 'data'")
        if not isinstance(payload["data"], list):
            raise http_exception(status_code=422, detail="'data' must be a list of numeric rows")
        try:
            return _prediction_result(adapter, payload["data"])
        except (TypeError, ValueError) as exc:
            raise http_exception(status_code=422, detail=str(exc)) from exc

    return app


def streamlit_predict(
    adapter: ModelAdapter,
    title: str = "OncoVerse Prediction",
    *,
    height: int = 160,
) -> dict[str, Any] | None:
    """Render a JSON text area and prediction in Streamlit."""
    _validate_adapter(adapter)
    if not isinstance(title, str) or not title:
        raise ValueError("title must be a non-empty string")
    if isinstance(height, bool) or not isinstance(height, int) or height < 1:
        raise ValueError("height must be a positive integer")
    streamlit = require("streamlit")
    streamlit.title(title)
    text = streamlit.text_area("Numeric rows as JSON", height=height)
    if not streamlit.button("Predict"):
        return None
    try:
        result = _prediction_result(adapter, _parse_rows(text))
    except (TypeError, ValueError) as exc:
        streamlit.error(str(exc))
        return None
    streamlit.write(result)
    return result


def create_gradio_interface(
    adapter: ModelAdapter,
    title: str = "OncoVerse Prediction",
    **kwargs: Any,
) -> Any:
    """Create a Gradio interface that parses JSON rows into predictions."""
    _validate_adapter(adapter)
    if not isinstance(title, str) or not title:
        raise ValueError("title must be a non-empty string")
    gradio = require("gradio")
    interface_class = import_api("gradio", "Interface")
    textbox_class = import_api("gradio", "Textbox")
    json_class = import_api("gradio", "JSON")

    def predict(text: str) -> dict[str, Any]:
        return _prediction_result(adapter, _parse_rows(text))

    options = dict(kwargs)
    options["analytics_enabled"] = False
    return interface_class(
        fn=predict,
        inputs=textbox_class(label="Numeric rows as JSON"),
        outputs=json_class(label="Predictions"),
        title=title,
        **options,
    )


__all__ = ["create_fastapi_app", "create_gradio_interface", "streamlit_predict"]
