"""Memory + dtype helpers shared across the framework."""

from __future__ import annotations

import gc
import logging

import torch

logger = logging.getLogger("flux_lora.memory")


def str_to_dtype(name: str) -> torch.dtype:
    """Map a human readable dtype string to a torch dtype."""
    name = (name or "").lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "no": torch.float32,
        "none": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unknown dtype '{name}'. Use one of {list(mapping)}.")
    return mapping[name]


def clear_memory() -> None:
    """Aggressively free Python + CUDA caches between heavy phases."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def gpu_memory_summary() -> str:
    """Return a one-line summary of per-device allocated/reserved memory (GB)."""
    if not torch.cuda.is_available():
        return "CUDA not available"
    parts = []
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        peak = torch.cuda.max_memory_allocated(i) / 1024**3
        parts.append(
            f"cuda:{i} alloc={alloc:.2f}GB reserved={reserved:.2f}GB peak={peak:.2f}GB"
        )
    return " | ".join(parts)


def log_gpu_memory(prefix: str = "") -> None:
    if torch.cuda.is_available():
        logger.info("%s%s", f"[{prefix}] " if prefix else "", gpu_memory_summary())


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
