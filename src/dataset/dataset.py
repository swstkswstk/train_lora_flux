"""Torch dataset + bucketed batch sampler for influencer LoRA training.

Responsibilities
----------------
* discover images (+ matching ``.txt`` captions),
* assign each image to an aspect-ratio bucket,
* apply caption augmentation (trigger word, shuffle, dropout, token dropout),
* apply image augmentation (flip, random crop),
* yield batches whose items share spatial dimensions (via ``BucketBatchSampler``),
* optionally hold out a validation split for early stopping.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Dict, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset, Sampler

from ..config import DatasetConfig
from .bucketing import Bucket, find_bucket, generate_buckets
from .captioning import IMAGE_EXTS
from .preprocess import resize_and_crop, to_normalized_tensor

logger = logging.getLogger("flux_lora.dataset")


class ImageCaptionDataset(Dataset):
    """Image + caption dataset with bucketing and augmentation.

    Each item is a dict: ``{"pixel_values": Tensor, "caption": str,
    "bucket_idx": int}``. Latent/text caching is handled at the trainer level.
    """

    def __init__(
        self,
        cfg: DatasetConfig,
        split: str = "train",
        val_indices: Optional[List[int]] = None,
        is_validation: bool = False,
    ):
        self.cfg = cfg
        self.is_validation = is_validation
        self.image_paths = self._discover_images(cfg.images_dir)
        if not self.image_paths:
            raise FileNotFoundError(
                f"No images found in '{cfg.images_dir}'. Expected files with "
                f"extensions {IMAGE_EXTS}."
            )

        # Build buckets and assign every image to one.
        if cfg.enable_bucketing:
            self.buckets = generate_buckets(
                cfg.resolution, cfg.bucket_step,
                cfg.min_bucket_resolution, cfg.max_bucket_resolution,
            )
        else:
            self.buckets = [Bucket(cfg.resolution, cfg.resolution)]

        self.item_bucket: List[int] = []
        self.captions: List[str] = []
        for path in self.image_paths:
            self.item_bucket.append(self._assign_bucket(path))
            self.captions.append(self._load_caption(path))

        logger.info(
            "Loaded %d images for %s split.",
            len(self.image_paths), "validation" if is_validation else "train",
        )

    # ----------------------------- discovery -------------------------------- #
    @staticmethod
    def _discover_images(images_dir: str) -> List[str]:
        if not os.path.isdir(images_dir):
            return []
        return sorted(
            os.path.join(images_dir, f)
            for f in os.listdir(images_dir)
            if f.lower().endswith(IMAGE_EXTS)
        )

    def _assign_bucket(self, path: str) -> int:
        try:
            with Image.open(path) as img:
                w, h = img.size
        except Exception:
            w = h = self.cfg.resolution
        bucket = find_bucket(w, h, self.buckets)
        return self.buckets.index(bucket)

    def _load_caption(self, path: str) -> str:
        txt_path = os.path.splitext(path)[0] + ".txt"
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return ""

    # --------------------------- caption augmentation ----------------------- #
    def _process_caption(self, caption: str) -> str:
        cfg = self.cfg
        trigger = (cfg.trigger_word or "").strip()

        # During validation we want deterministic, clean captions.
        if self.is_validation:
            return self._prepend_trigger(caption, trigger)

        # Whole-caption dropout: model learns the subject from images alone.
        if cfg.caption_dropout > 0 and random.random() < cfg.caption_dropout:
            return trigger if (trigger and cfg.keep_trigger_on_dropout) else ""

        tags = [t.strip() for t in caption.split(",") if t.strip()]

        # Per-token dropout.
        if cfg.token_dropout > 0:
            tags = [t for t in tags if random.random() >= cfg.token_dropout]

        # Tag shuffling.
        if cfg.caption_shuffle:
            random.shuffle(tags)

        processed = ", ".join(tags)
        return self._prepend_trigger(processed, trigger)

    @staticmethod
    def _prepend_trigger(caption: str, trigger: str) -> str:
        if not trigger:
            return caption
        if not caption:
            return trigger
        # Avoid duplicating the trigger if it already appears.
        if caption.lower().startswith(trigger.lower()):
            return caption
        return f"{trigger}, {caption}"

    # ------------------------------- torch API ------------------------------ #
    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        path = self.image_paths[idx]
        bucket = self.buckets[self.item_bucket[idx]]
        with Image.open(path) as img:
            image = resize_and_crop(
                img,
                bucket.width,
                bucket.height,
                random_crop=self.cfg.random_crop and not self.is_validation,
                flip_prob=0.0 if self.is_validation else self.cfg.flip_horizontal,
            )
        pixel_values = to_normalized_tensor(image)
        caption = self._process_caption(self.captions[idx])
        return {
            "pixel_values": pixel_values,
            "caption": caption,
            "bucket_idx": self.item_bucket[idx],
            "path": path,
        }


class BucketBatchSampler(Sampler):
    """Yields batches of indices that all belong to the same bucket.

    This guarantees every sample in a batch shares (H, W) so they can be stacked
    into a single tensor without padding.
    """

    def __init__(
        self,
        item_bucket: List[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.bucket_to_indices: Dict[int, List[int]] = {}
        for idx, b in enumerate(item_bucket):
            self.bucket_to_indices.setdefault(b, []).append(idx)

        self._num_batches = sum(
            self._batches_in(len(v)) for v in self.bucket_to_indices.values()
        )

    def _batches_in(self, n: int) -> int:
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        batches: List[List[int]] = []
        for indices in self.bucket_to_indices.values():
            indices = list(indices)
            if self.shuffle:
                random.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return self._num_batches


def collate_fn(batch: List[Dict]) -> Dict:
    import torch

    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    captions = [b["caption"] for b in batch]
    paths = [b["path"] for b in batch]
    return {"pixel_values": pixel_values, "captions": captions, "paths": paths}


def split_train_val(
    cfg: DatasetConfig, val_split: float, seed: int = 42
) -> Tuple[ImageCaptionDataset, Optional[ImageCaptionDataset]]:
    """Build train (+ optional validation) datasets.

    The validation dataset reuses the same image folder but disables
    augmentation and restricts itself to a deterministic held-out subset.
    """
    full = ImageCaptionDataset(cfg, is_validation=False)
    n = len(full)
    if val_split <= 0 or n < 4:
        return full, None

    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    n_val = max(1, int(round(n * val_split)))
    val_idx = set(indices[:n_val])

    train_paths = [p for i, p in enumerate(full.image_paths) if i not in val_idx]
    val_paths = [p for i, p in enumerate(full.image_paths) if i in val_idx]

    train_ds = _subset(cfg, train_paths, is_validation=False)
    val_ds = _subset(cfg, val_paths, is_validation=True)
    logger.info("Train/val split: %d train, %d val.", len(train_ds), len(val_ds))
    return train_ds, val_ds


def _subset(cfg: DatasetConfig, paths: List[str], is_validation: bool) -> ImageCaptionDataset:
    """Create a dataset restricted to an explicit list of image paths."""
    ds = ImageCaptionDataset.__new__(ImageCaptionDataset)
    ds.cfg = cfg
    ds.is_validation = is_validation
    ds.image_paths = paths
    if cfg.enable_bucketing:
        ds.buckets = generate_buckets(
            cfg.resolution, cfg.bucket_step,
            cfg.min_bucket_resolution, cfg.max_bucket_resolution,
        )
    else:
        ds.buckets = [Bucket(cfg.resolution, cfg.resolution)]
    ds.item_bucket = [ds._assign_bucket(p) for p in paths]
    ds.captions = [ds._load_caption(p) for p in paths]
    return ds
