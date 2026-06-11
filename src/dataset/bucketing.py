"""Aspect-ratio bucketing.

Flux (like SDXL) is trained on multiple aspect ratios. Rather than squashing
every image to a square, we generate a set of (w, h) buckets that all have
approximately the same pixel area as ``resolution**2`` and snap each image to
the bucket whose aspect ratio is closest. Images sharing a bucket can be
batched together because they share spatial dimensions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

logger = logging.getLogger("flux_lora.bucketing")


@dataclass
class Bucket:
    width: int
    height: int

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self.width, self.height)


def generate_buckets(
    resolution: int,
    step: int = 64,
    min_res: int = 512,
    max_res: int = 1536,
) -> List[Bucket]:
    """Generate buckets whose area ~= resolution**2, widths/heights on ``step`` grid."""
    target_area = resolution * resolution
    buckets: Dict[Tuple[int, int], Bucket] = {}

    width = min_res
    while width <= max_res:
        # height that keeps area close to target, snapped to the step grid
        height = int(round((target_area / width) / step) * step)
        height = max(min_res, min(max_res, height))
        buckets[(width, height)] = Bucket(width, height)
        width += step

    # Always include the exact square resolution.
    sq = (resolution, resolution)
    buckets[sq] = Bucket(*sq)

    ordered = sorted(buckets.values(), key=lambda b: b.aspect)
    logger.info(
        "Generated %d aspect-ratio buckets (res=%d, step=%d).",
        len(ordered), resolution, step,
    )
    return ordered


def find_bucket(width: int, height: int, buckets: List[Bucket]) -> Bucket:
    """Return the bucket whose aspect ratio is closest to the image."""
    aspect = width / height
    return min(buckets, key=lambda b: abs(b.aspect - aspect))
