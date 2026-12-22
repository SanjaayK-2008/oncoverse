import os
import random
from numbers import Integral
from typing import Any

import numpy as np


def validate_random_seed(seed: int) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    value = int(seed)
    if not 0 <= value < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    return value


def set_random_seed(seed: int, *, deterministic: bool = True) -> dict[str, Any]:
    value = validate_random_seed(seed)
    random.seed(value)
    np.random.seed(value)
    os.environ.setdefault("PYTHONHASHSEED", str(value))
    result: dict[str, Any] = {"seed": value, "deterministic_requested": deterministic}
    try:
        import torch
    except ImportError:
        result["torch"] = "not installed"
        return result
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError) as exc:
            result["torch_determinism_warning"] = str(exc)
    else:
        torch.use_deterministic_algorithms(False)
    result["torch"] = "configured"
    result["cuda_available"] = torch.cuda.is_available()
    return result
