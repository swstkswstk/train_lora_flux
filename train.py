#!/usr/bin/env python
"""Training entrypoint.

Single GPU:
    python train.py --config configs/flux_dev_lora.yaml

Dual T4 (Kaggle) via Accelerate:
    accelerate launch --multi_gpu --num_processes 2 train.py \
        --config configs/flux_dev_lora.yaml

CLI flags override the matching YAML values (see --help).
"""

from __future__ import annotations

import argparse

from src.config import Config
from src.training.trainer import run_training
from src.utils.logging_utils import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Flux LoRA (Kaggle / dual T4).")
    p.add_argument("--config", required=True, help="Path to a YAML config file.")

    # Common overrides (optional).
    p.add_argument("--images_dir", help="Override dataset.images_dir.")
    p.add_argument("--trigger_word", help="Override dataset.trigger_word.")
    p.add_argument("--output_dir", help="Override checkpoint.output_dir.")
    p.add_argument("--run_name", help="Override logging.run_name.")
    p.add_argument("--epochs", type=int, help="Override training.epochs.")
    p.add_argument("--max_train_steps", type=int, help="Override training.max_train_steps.")
    p.add_argument("--rank", type=int, help="Override lora.rank.")
    p.add_argument("--alpha", type=int, help="Override lora.alpha.")
    p.add_argument("--learning_rate", type=float, help="Override optimizer.learning_rate.")
    p.add_argument("--resolution", type=int, help="Override dataset.resolution.")
    p.add_argument("--quantize", choices=["none", "int8", "nf4"], help="Override model.quantize.")
    p.add_argument("--no_caption", action="store_true", help="Disable auto-captioning.")
    p.add_argument("--resume_from", help="Resume LoRA weights from a checkpoint dir/file.")
    return p.parse_args()


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    if args.images_dir:
        cfg.dataset.images_dir = args.images_dir
    if args.trigger_word:
        cfg.dataset.trigger_word = args.trigger_word
    if args.output_dir:
        cfg.checkpoint.output_dir = args.output_dir
    if args.run_name:
        cfg.logging.run_name = args.run_name
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.max_train_steps is not None:
        cfg.training.max_train_steps = args.max_train_steps
    if args.rank is not None:
        cfg.lora.rank = args.rank
    if args.alpha is not None:
        cfg.lora.alpha = args.alpha
    if args.learning_rate is not None:
        cfg.optimizer.learning_rate = args.learning_rate
    if args.resolution is not None:
        cfg.dataset.resolution = args.resolution
    if args.quantize:
        cfg.model.quantize = args.quantize
    if args.no_caption:
        cfg.captioning.enabled = False
    if args.resume_from:
        cfg.checkpoint.resume_from = args.resume_from
    cfg.validate()
    return cfg


def main() -> None:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    cfg = apply_overrides(cfg, args)
    logger.info("Loaded config from %s (base_model=%s, rank=%d).",
                args.config, cfg.model.base_model, cfg.lora.rank)
    run_training(cfg)


if __name__ == "__main__":
    main()
