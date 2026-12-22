from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from . import __version__
from .core.config import apply_overrides, load_config, load_settings
from .core.logging import configure_logging
from .core.paths import ARTIFACTS_DIR, PROJECT_ROOT, ensure_project_directories
from .core.reproducibility import set_random_seed
from .data.loader import dataset_summary, load_dataset
from .data.validation import validate_dataset
from .experiments.benchmark import benchmark_models
from .experiments.comparison import compare_experiments
from .experiments.experiment import ExperimentRunner
from .experiments.tracker import ExperimentTracker
from .inference.predictor import Predictor
from .models.checkpoint import load_checkpoint
from .utils.device import device_info
from .utils.helpers import sanitize_for_json


def _print_json(value: Any) -> None:
    print(json.dumps(sanitize_for_json(value), indent=2, ensure_ascii=False, default=str))


def command_inspect(args: argparse.Namespace) -> int:
    data = load_dataset(args.file)
    summary = dataset_summary(data, target=args.target)
    report = validate_dataset(data, target=args.target)
    result = {"summary": summary, "validation": report.to_dict()}
    if args.output:
        Path(args.output).write_text(json.dumps(sanitize_for_json(result), indent=2), encoding="utf-8")
    _print_json(result)
    return 0


def command_train(args: argparse.Namespace) -> int:
    overrides = list(args.set or [])
    for key, value in (("data.path", args.data), ("data.target", args.target), ("model.name", args.model), ("training.epochs", args.epochs), ("training.batch_size", args.batch_size), ("training.device", args.device), ("experiment.seed", args.seed)):
        if value is not None:
            overrides.append(f"{key}={value}")
    config = apply_overrides(load_config(args.config), overrides)
    record = ExperimentRunner(artifacts_dir=Path(args.artifacts_dir)).run(config, name=args.name)
    _print_json({"experiment_id": record["experiment_id"], "status": record["status"], "checkpoint": record.get("checkpoint"), "metrics": record.get("metrics")})
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    checkpoint = load_checkpoint(args.checkpoint)
    model = checkpoint["model"]
    data = load_dataset(args.input)
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Evaluation input must be a tabular file")
    if not args.target or args.target not in data.columns:
        raise ValueError("Provide --target with the ground-truth column in the evaluation file")
    y_raw = data.pop(args.target).to_numpy()
    preprocessor = checkpoint.get("preprocessor")
    X = preprocessor.transform(data) if preprocessor is not None else data.to_numpy(dtype=float)
    encoder = checkpoint.get("target_encoder")
    y = encoder.transform(y_raw) if encoder is not None else y_raw
    from .evaluation.evaluator import evaluate_model
    metrics = evaluate_model(
        model, X, y, task=model.task, output_dir=args.output_dir,
        prefix=args.name, threshold=args.threshold, generate_plots=not args.no_plots,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(sanitize_for_json(metrics), indent=2), encoding="utf-8")
    _print_json(metrics)
    return 0


def command_predict(args: argparse.Namespace) -> int:
    data = load_dataset(args.input)
    output = args.output or str(ARTIFACTS_DIR / "results" / "predictions.csv")
    path = Predictor(args.checkpoint).export(data, output, threshold=args.threshold)
    print(f"Predictions exported to {path}")
    return 0


def command_compare(args: argparse.Namespace) -> int:
    comparison = compare_experiments(args.experiments, output_path=args.output)
    print(comparison.to_string(index=False))
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    frame = benchmark_models(args.models, task=args.task, n_samples=args.samples, n_features=args.features, seed=args.seed, output_path=args.output)
    print("Synthetic benchmark data only; results are not oncology findings.")
    print(frame.to_string(index=False))
    return 0


def command_device(args: argparse.Namespace) -> int:
    _print_json(device_info(args.device))
    return 0


def command_experiments(args: argparse.Namespace) -> int:
    records = ExperimentTracker().list(status=args.status, limit=args.limit)
    _print_json({"count": len(records), "experiments": records})
    return 0


def command_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("oncoverse.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oncoverse", description="OncoVerse oncology AI research infrastructure")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    inspect_parser = subparsers.add_parser("inspect", help="Inspect a dataset")
    inspect_parser.add_argument("--file", required=True)
    inspect_parser.add_argument("--target")
    inspect_parser.add_argument("--output")
    inspect_parser.set_defaults(handler=command_inspect)
    train_parser = subparsers.add_parser("train", help="Run a configured experiment")
    train_parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    train_parser.add_argument("--data")
    train_parser.add_argument("--target")
    train_parser.add_argument("--model")
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--batch-size", type=int)
    train_parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--name")
    train_parser.add_argument("--artifacts-dir", default=str(ARTIFACTS_DIR))
    train_parser.add_argument("--set", action="append", default=[], help="Dotted configuration override, e.g. training.epochs=5")
    train_parser.set_defaults(handler=command_train)
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on labeled data")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--input", required=True)
    evaluate_parser.add_argument("--target", required=True)
    evaluate_parser.add_argument("--output")
    evaluate_parser.add_argument("--output-dir", default=str(ARTIFACTS_DIR / "results" / "evaluation"))
    evaluate_parser.add_argument("--name", default="evaluation")
    evaluate_parser.add_argument("--threshold", type=float, default=0.5)
    evaluate_parser.add_argument("--no-plots", action="store_true")
    evaluate_parser.set_defaults(handler=command_evaluate)
    predict_parser = subparsers.add_parser("predict", help="Run inference with a saved checkpoint")
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output")
    predict_parser.add_argument("--threshold", type=float, default=0.5)
    predict_parser.set_defaults(handler=command_predict)
    compare_parser = subparsers.add_parser("compare", help="Compare tracked experiments")
    compare_parser.add_argument("--experiments", nargs="*")
    compare_parser.add_argument("--output")
    compare_parser.set_defaults(handler=command_compare)
    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark models on clearly labeled synthetic data")
    benchmark_parser.add_argument("--models", nargs="*")
    benchmark_parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    benchmark_parser.add_argument("--samples", type=int, default=500)
    benchmark_parser.add_argument("--features", type=int, default=20)
    benchmark_parser.add_argument("--seed", type=int, default=42)
    benchmark_parser.add_argument("--output")
    benchmark_parser.set_defaults(handler=command_benchmark)
    device_parser = subparsers.add_parser("device", help="Show device and resource information")
    device_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    device_parser.set_defaults(handler=command_device)
    experiments_parser = subparsers.add_parser("experiments", help="List local experiments")
    experiments_parser.add_argument("--status")
    experiments_parser.add_argument("--limit", type=int)
    experiments_parser.set_defaults(handler=command_experiments)
    serve_parser = subparsers.add_parser("serve", help="Launch the local FastAPI service")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(handler=command_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    ensure_project_directories()
    settings = load_settings()
    configure_logging(settings.log_level)
    set_random_seed(settings.seed)
    if not arguments:
        from .core.logging import logger
        logger.info("OncoVerse %s initialized (environment=%s, seed=%d)", __version__, settings.environment, settings.seed)
        return 0
    parser = build_parser()
    args = parser.parse_args(arguments)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
