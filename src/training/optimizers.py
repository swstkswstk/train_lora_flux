"""Optimizer factory: AdamW (torch) and AdamW8bit (bitsandbytes)."""

from __future__ import annotations

import logging
from typing import Iterable

import torch

from ..config import OptimizerConfig

logger = logging.getLogger("flux_lora.optimizer")


def build_optimizer(
    params: Iterable[torch.nn.Parameter], cfg: OptimizerConfig
) -> torch.optim.Optimizer:
    betas = (cfg.beta1, cfg.beta2)

    if cfg.name == "adamw8bit":
        try:
            import bitsandbytes as bnb

            logger.info("Using bitsandbytes AdamW8bit optimizer.")
            return bnb.optim.AdamW8bit(
                params,
                lr=cfg.learning_rate,
                betas=betas,
                weight_decay=cfg.weight_decay,
                eps=cfg.epsilon,
            )
        except ImportError:
            logger.warning(
                "bitsandbytes not available; falling back to torch AdamW."
            )

    logger.info("Using torch AdamW optimizer.")
    return torch.optim.AdamW(
        params,
        lr=cfg.learning_rate,
        betas=betas,
        weight_decay=cfg.weight_decay,
        eps=cfg.epsilon,
    )
