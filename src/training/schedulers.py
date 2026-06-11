"""LR scheduler factory (delegates to diffusers' get_scheduler)."""

from __future__ import annotations

import logging

import torch

from ..config import SchedulerConfig

logger = logging.getLogger("flux_lora.scheduler")

# Map our config names to diffusers scheduler names.
_NAME_MAP = {
    "cosine": "cosine",
    "constant": "constant",
    "linear": "linear",
    "constant_with_warmup": "constant_with_warmup",
}


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: SchedulerConfig,
    num_training_steps: int,
    num_processes: int = 1,
):
    from diffusers.optimization import get_scheduler

    name = _NAME_MAP[cfg.name]
    # diffusers expects steps scaled by the number of processes when the
    # scheduler is stepped on every process.
    warmup = cfg.warmup_steps * num_processes
    total = num_training_steps * num_processes

    kwargs = {}
    if name == "cosine":
        kwargs["num_cycles"] = cfg.num_cycles

    logger.info(
        "Scheduler '%s' (warmup=%d, total=%d steps).", name, warmup, total
    )
    return get_scheduler(
        name,
        optimizer=optimizer,
        num_warmup_steps=warmup,
        num_training_steps=total,
        **kwargs,
    )
