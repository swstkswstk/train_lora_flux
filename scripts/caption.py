#!/usr/bin/env python
"""Standalone auto-captioning CLI (Florence-2).

Run before training if you want to review/edit captions first:

    python scripts/caption.py --images_dir datasets/influencer \
        --trigger_word "ohwx woman" --overwrite

Captions are written as ``<image>.txt`` next to each image. The trigger word is
NOT baked into the .txt files - it is prepended at train time - so you can reuse
the same captions with different trigger words.
"""

from __future__ import annotations

import argparse

import torch

from src.config import CaptioningConfig
from src.dataset.captioning import caption_directory
from src.utils.logging_utils import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auto-caption an image folder.")
    p.add_argument("--images_dir", required=True)
    p.add_argument("--model_name", default="microsoft/Florence-2-large")
    p.add_argument("--task_prompt", default="<MORE_DETAILED_CAPTION>")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--prefix", default="")
    p.add_argument("--suffix", default="")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CaptioningConfig(
        enabled=True,
        method="florence2",
        model_name=args.model_name,
        task_prompt=args.task_prompt,
        max_new_tokens=args.max_new_tokens,
        overwrite_existing=args.overwrite,
        prefix=args.prefix,
        suffix=args.suffix,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = caption_directory(args.images_dir, cfg, device=device)
    logger.info("Wrote %d captions to %s", n, args.images_dir)


if __name__ == "__main__":
    main()
