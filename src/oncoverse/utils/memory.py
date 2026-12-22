from __future__ import annotations

import gc
from typing import Any

from .device import get_memory_info


def memory_info() -> dict[str, Any]:
    return get_memory_info()


def cuda_memory_info(device: int | str = 0) -> dict[str, int] | None:
    import torch
    if not torch.cuda.is_available():
        return None
    index = torch.device(device).index or 0
    return {
        "allocated_bytes": torch.cuda.memory_allocated(index),
        "reserved_bytes": torch.cuda.memory_reserved(index),
        "total_bytes": torch.cuda.get_device_properties(index).total_memory,
    }


def empty_cuda_cache() -> bool:
    import torch
    if not torch.cuda.is_available():
        return False
    torch.cuda.empty_cache()
    return True


def collect_memory(*, cuda: bool = False) -> dict[str, Any]:
    gc.collect()
    emptied = empty_cuda_cache() if cuda else False
    return {"collected": True, "cuda_cache_emptied": emptied, "memory": memory_info()}
