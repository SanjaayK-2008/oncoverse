from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
import re
from typing import Any


@dataclass(frozen=True)
class LibrarySpec:
    package: str
    import_name: str
    purpose: str
    essential: bool = False
    min_version: str | None = None
    extra: str | None = None


@dataclass(frozen=True)
class LibraryStatus:
    spec: LibrarySpec
    installed: bool
    available: bool
    version: str | None
    compatible: bool | None
    detail: str


def _spec(package, module, purpose, essential=False, minimum=None, extra=None):
    return LibrarySpec(package, module, purpose, essential, minimum, extra)


LIBRARIES = {
    spec.package: spec
    for spec in (
        _spec("numpy", "numpy", "N-dimensional arrays, linear algebra and random sampling", True, "1.24"),
        _spec("pandas", "pandas", "Tabular data loading and manipulation", minimum="2.0", extra="data"),
        _spec("polars", "polars", "Lazy and eager tabular data processing", minimum="0.20", extra="data"),
        _spec("scipy", "scipy", "Statistics, optimization, sparse, spatial and signal processing", minimum="1.10", extra="science"),
        _spec("matplotlib", "matplotlib", "Static scientific visualization", minimum="3.7", extra="visualization"),
        _spec("plotly", "plotly", "Interactive scientific visualization", minimum="5.15", extra="visualization"),
        _spec("scikit-learn", "sklearn", "Classical machine learning and model evaluation", minimum="1.3", extra="machine-learning"),
        _spec("statsmodels", "statsmodels", "Statistical models and inference", minimum="0.14", extra="statistics"),
        _spec("imbalanced-learn", "imblearn", "Resampling pipelines for imbalanced data", minimum="0.11", extra="machine-learning"),
        _spec("xgboost", "xgboost", "Gradient-boosted trees", minimum="1.7", extra="boosting"),
        _spec("lightgbm", "lightgbm", "Gradient-boosted trees", minimum="4.0", extra="boosting"),
        _spec("catboost", "catboost", "Categorical gradient-boosted trees", minimum="1.2", extra="boosting"),
        _spec("optuna", "optuna", "Hyperparameter optimization", minimum="3.3", extra="optimization"),
        _spec("lifelines", "lifelines", "Kaplan-Meier and Cox survival analysis", minimum="0.27", extra="survival"),
        _spec("scikit-survival", "sksurv", "Survival estimators and censored metrics", minimum="0.22", extra="survival"),
        _spec("torch", "torch", "Tensor computation and neural-network training", minimum="2.0", extra="deep-learning"),
        _spec("torchvision", "torchvision", "Image transforms, datasets and models", minimum="0.15", extra="deep-learning"),
        _spec("tensorflow", "tensorflow", "Optional TensorFlow deep-learning backend", minimum="2.12", extra="deep-learning"),
        _spec("keras", "keras", "Optional Keras model interface", minimum="3.0", extra="deep-learning"),
        _spec("timm", "timm", "Pretrained-capable image models and feature extraction", minimum="0.9", extra="deep-learning"),
        _spec("transformers", "transformers", "Transformer tokenizers and local model inference", minimum="4.30", extra="transformers"),
        _spec("torchmetrics", "torchmetrics", "PyTorch evaluation metrics", minimum="1.0", extra="deep-learning"),
        _spec("opencv-python", "cv2", "Computer-vision image processing", minimum="4.8", extra="imaging"),
        _spec("Pillow", "PIL", "Image decoding and preprocessing", minimum="10.0", extra="imaging"),
        _spec("scikit-image", "skimage", "Image processing, measurement and segmentation", minimum="0.21", extra="imaging"),
        _spec("albumentations", "albumentations", "Training-time image augmentation", minimum="1.3", extra="imaging"),
        _spec("monai", "monai", "Medical-image transformations and inference", minimum="1.2", extra="medical-imaging"),
        _spec("biopython", "Bio", "Sequence parsing and molecular sequence utilities", minimum="1.81", extra="genomics"),
        _spec("scanpy", "scanpy", "Single-cell analysis workflows", minimum="1.9", extra="single-cell"),
        _spec("anndata", "anndata", "Annotated genomic data matrices", minimum="0.10", extra="single-cell"),
        _spec("pydeseq2", "pydeseq2", "Differential expression for count matrices", minimum="0.4", extra="single-cell"),
        _spec("gseapy", "gseapy", "Gene-set enrichment and preranked analysis", minimum="1.1", extra="genomics"),
        _spec("pysam", "pysam", "VCF, BAM and FASTA access", minimum="0.22", extra="genomics"),
        _spec("scikit-bio", "skbio", "Bioinformatics diversity and distance analysis", minimum="0.6", extra="bioinformatics"),
        _spec("rdkit", "rdkit", "Molecular parsing, descriptors and fingerprints", minimum="2023.3", extra="chemistry"),
        _spec("networkx", "networkx", "Graph construction and network analysis", minimum="3.0", extra="graphs"),
        _spec("torch-geometric", "torch_geometric", "PyTorch Geometric graph models", minimum="2.3", extra="graphs"),
        _spec("dgl", "dgl", "Deep Graph Library models", minimum="1.1", extra="graphs"),
        _spec("shap", "shap", "Model-agnostic and tree explanations", minimum="0.43", extra="explainability"),
        _spec("captum", "captum", "PyTorch attribution methods", minimum="0.6", extra="explainability"),
        _spec("pymc", "pymc", "Probabilistic model construction and sampling", minimum="5.0", extra="bayesian"),
        _spec("arviz", "arviz", "Posterior diagnostics and summaries", minimum="0.16", extra="bayesian"),
        _spec("numpyro", "numpyro", "NumPy Bayesian inference", minimum="0.13", extra="bayesian"),
        _spec("mlflow", "mlflow", "Experiment and artifact tracking", minimum="2.5", extra="tracking"),
        _spec("dvc", "dvc", "Versioned data pipelines", minimum="3.0", extra="tracking"),
        _spec("wandb", "wandb", "Experiment and metric tracking", minimum="0.15", extra="tracking"),
        _spec("fastapi", "fastapi", "HTTP inference applications", minimum="0.100", extra="applications"),
        _spec("streamlit", "streamlit", "Interactive research applications", minimum="1.25", extra="applications"),
        _spec("gradio", "gradio", "Model demonstration interfaces", minimum="4.0", extra="applications"),
        _spec("h5py", "h5py", "HDF5 scientific data access", minimum="3.10", extra="data-formats"),
        _spec("zarr", "zarr", "Chunked N-dimensional scientific arrays", minimum="2.18", extra="data-formats"),
        _spec("pydicom", "pydicom", "DICOM medical imaging metadata and pixels", minimum="2.4", extra="data-formats"),
        _spec("nibabel", "nibabel", "NIfTI and related medical image volumes", minimum="5.2", extra="data-formats"),
        _spec("mne", "mne", "EEG/MEG electrophysiology analysis", minimum="1.6", extra="bci"),
        _spec("brainflow", "brainflow", "BrainFlow EEG hardware acquisition", minimum="5.0", extra="bci"),
        _spec("pylsl", "pylsl", "Lab Streaming Layer stream ingestion", minimum="1.17", extra="bci"),
        _spec("pyserial", "serial", "Serial and USB-serial communication", minimum="3.5", extra="hardware"),
        _spec("pyusb", "usb", "USB device access", minimum="1.2", extra="hardware"),
        _spec("bleak", "bleak", "Bluetooth Low Energy communication", minimum="0.21", extra="hardware"),
        _spec("paho-mqtt", "paho.mqtt.client", "MQTT messaging", minimum="2.0", extra="hardware"),
        _spec("websockets", "websockets", "WebSocket clients and servers", minimum="12.0", extra="hardware"),
        _spec("aiohttp", "aiohttp", "Asynchronous HTTP clients and servers", minimum="3.9", extra="hardware"),
        _spec("datasets", "datasets", "Hugging Face dataset access", minimum="2.19", extra="dataset-sources"),
        _spec("openml", "openml", "OpenML dataset access", minimum="0.12", extra="dataset-sources"),
        _spec("kagglehub", "kagglehub", "Kaggle dataset access", minimum="0.3", extra="dataset-sources"),
        _spec("onnx", "onnx", "Open Neural Network Exchange model export", minimum="1.16", extra="deployment"),
        _spec("onnxruntime", "onnxruntime", "ONNX model validation and CPU inference", minimum="1.18", extra="deployment"),
    )
}

_ALIASES = {spec.import_name: spec.package for spec in LIBRARIES.values()}
_ALIASES.update({"PIL": "Pillow", "Bio": "biopython", "cv2": "opencv-python", "sklearn": "scikit-learn"})


def get_library(package: str) -> LibrarySpec:
    try:
        return LIBRARIES[_ALIASES.get(package, package)]
    except KeyError as exc:
        raise KeyError(f"Unknown library {package!r}; choose a package from oncoverse.integrations.LIBRARIES") from exc


def _version_key(version: str) -> tuple[int, ...]:
    match = re.match(r"\s*(\d+(?:\.\d+)*)", version)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def version_satisfies(version: str | None, requirement: str | None) -> bool | None:
    if requirement is None:
        return True
    if version is None:
        return None
    match = re.fullmatch(r"(?:>=\s*)?(\d+(?:\.\d+)*)", requirement)
    if match is None:
        raise ValueError(f"Version requirements must be a number or >= number, got {requirement!r}")
    actual, required = _version_key(version), _version_key(match.group(1))
    width = max(len(actual), len(required))
    actual += (0,) * (width - len(actual))
    required += (0,) * (width - len(required))
    return actual >= required


def inspect_library(package: str) -> LibraryStatus:
    spec = get_library(package)
    try:
        version = importlib.metadata.version(spec.package)
        installed = True
    except importlib.metadata.PackageNotFoundError:
        version, installed = None, False
    try:
        available = importlib.util.find_spec(spec.import_name) is not None
    except (ImportError, AttributeError, ValueError):
        available = False
    compatible = version_satisfies(version, spec.min_version) if available else None
    if not available:
        detail = f"Optional package {spec.package!r} is not installed; import {spec.import_name!r} is unavailable."
    elif not installed:
        detail = f"{spec.import_name!r} is importable but distribution metadata is unavailable."
    elif compatible is False:
        detail = f"{spec.package} {version} does not satisfy {spec.min_version}."
    else:
        detail = f"{spec.package} {version} is available."
    return LibraryStatus(spec, installed, available, version, compatible, detail)


def library_statuses(available_only: bool = False) -> list[LibraryStatus]:
    statuses = [inspect_library(package) for package in LIBRARIES]
    return [status for status in statuses if not available_only or status.available]


def check_environment() -> dict[str, Any]:
    statuses = library_statuses()
    return {
        "python_available": True,
        "libraries": [
            {
                "package": status.spec.package,
                "import_name": status.spec.import_name,
                "version": status.version,
                "essential": status.spec.essential,
                "installed": status.installed,
                "available": status.available,
                "compatible": status.compatible,
                "extra": status.spec.extra,
                "purpose": status.spec.purpose,
                "detail": status.detail,
            }
            for status in statuses
        ],
    }


__all__ = [
    "LIBRARIES", "LibrarySpec", "LibraryStatus", "check_environment",
    "get_library", "inspect_library", "library_statuses", "version_satisfies",
]
