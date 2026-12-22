import os
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    configured = os.getenv("ONCOVERSE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    start = (start or Path(__file__).resolve()).resolve()
    candidates = [start, *start.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = find_project_root()
CONFIGS_DIR = Path(os.getenv("ONCOVERSE_CONFIGS_DIR", PROJECT_ROOT / "configs")).expanduser().resolve()
ARTIFACTS_DIR = Path(os.getenv("ONCOVERSE_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")).expanduser().resolve()
DATA_STORAGE_DIR = Path(os.getenv("ONCOVERSE_DATA_DIR", PROJECT_ROOT / "data_storage")).expanduser().resolve()
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
LOGS_DIR = ARTIFACTS_DIR / "logs"
RAW_DATA_DIR = DATA_STORAGE_DIR / "raw"
PROCESSED_DATA_DIR = DATA_STORAGE_DIR / "processed"


def ensure_project_directories() -> None:
    for directory in (
        CONFIGS_DIR,
        CHECKPOINTS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        LOGS_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (base or PROJECT_ROOT) / candidate
    return candidate.resolve()
