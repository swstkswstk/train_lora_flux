"""Image preprocessing: auto-resize + smart/random crop to a target bucket.

Given a target (width, height) we first scale the image so it *covers* the
target (preserving aspect ratio, no distortion), then crop. ``random_crop``
picks a random valid offset for augmentation; otherwise a center crop is used
("smart" center crop keeps the subject - usually centred in influencer shots).
"""

from __future__ import annotations

import random
from typing import Tuple

from PIL import Image, ImageOps


def _resize_cover(image: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize so the image fully covers the target box, keeping aspect ratio."""
    src_w, src_h = image.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))
    return image.resize((new_w, new_h), Image.LANCZOS)


def resize_and_crop(
    image: Image.Image,
    target_w: int,
    target_h: int,
    random_crop: bool = False,
    flip_prob: float = 0.0,
) -> Image.Image:
    """Return an RGB image of exactly (target_w, target_h)."""
    image = ImageOps.exif_transpose(image)  # honour camera orientation
    if image.mode != "RGB":
        image = image.convert("RGB")

    if flip_prob > 0.0 and random.random() < flip_prob:
        image = ImageOps.mirror(image)

    resized = _resize_cover(image, target_w, target_h)
    res_w, res_h = resized.size

    max_x = res_w - target_w
    max_y = res_h - target_h
    if random_crop:
        left = random.randint(0, max_x) if max_x > 0 else 0
        top = random.randint(0, max_y) if max_y > 0 else 0
    else:
        left = max_x // 2
        top = max_y // 2

    return resized.crop((left, top, left + target_w, top + target_h))


def to_normalized_tensor(image: Image.Image):
    """PIL RGB -> float tensor in [-1, 1], shape (3, H, W). VAE expects this."""
    import numpy as np
    import torch

    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor * 2.0 - 1.0


def get_image_size(path: str) -> Tuple[int, int]:
    with Image.open(path) as img:
        return img.size
