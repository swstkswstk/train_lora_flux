"""Pre-computation of VAE latents + text embeddings.

Caching is what makes Flux LoRA training feasible on a 16GB T4: once latents and
caption embeddings are cached we free the VAE-encode path and the T5 encoder
(~9.5GB) from VRAM, leaving room for the quantized transformer + LoRA.

Trade-offs (documented for honesty):
* Image augmentation in cached mode is limited to horizontal flip (both
  orientations are cached as separate records). Random crop uses a deterministic
  center crop at cache time.
* Caption shuffle / token dropout are *not* applied in cached mode. Whole-caption
  dropout IS preserved by swapping in a single pre-computed "trigger-only" embed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from ..config import Config
from ..dataset.dataset import ImageCaptionDataset
from ..dataset.preprocess import resize_and_crop, to_normalized_tensor

logger = logging.getLogger("flux_lora.cache")


@dataclass
class CacheRecord:
    latents: torch.Tensor          # (C, H, W) cpu
    prompt_embeds: torch.Tensor    # (seq, 4096) cpu
    pooled: torch.Tensor           # (768,) cpu
    bucket_idx: int


class CachedTensorDataset(Dataset):
    def __init__(self, records: List[CacheRecord]):
        self.records = records

    @property
    def item_bucket(self) -> List[int]:
        return [r.bucket_idx for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> CacheRecord:
        return self.records[idx]


class CachedCollator:
    """Collate cached records, applying whole-caption dropout on the fly."""

    def __init__(
        self,
        drop_prompt_embeds: Optional[torch.Tensor],
        drop_pooled: Optional[torch.Tensor],
        caption_dropout: float,
        is_validation: bool,
    ):
        self.drop_prompt_embeds = drop_prompt_embeds
        self.drop_pooled = drop_pooled
        self.caption_dropout = caption_dropout
        self.is_validation = is_validation

    def __call__(self, batch: List[CacheRecord]) -> dict:
        import random

        latents = torch.stack([r.latents for r in batch])
        prompt_embeds_list = []
        pooled_list = []
        for r in batch:
            use_drop = (
                not self.is_validation
                and self.caption_dropout > 0
                and self.drop_prompt_embeds is not None
                and random.random() < self.caption_dropout
            )
            if use_drop:
                prompt_embeds_list.append(self.drop_prompt_embeds)
                pooled_list.append(self.drop_pooled)
            else:
                prompt_embeds_list.append(r.prompt_embeds)
                pooled_list.append(r.pooled)
        return {
            "latents": latents,
            "prompt_embeds": torch.stack(prompt_embeds_list),
            "pooled": torch.stack(pooled_list),
        }


@torch.no_grad()
def build_cache(
    model,
    dataset: ImageCaptionDataset,
    config: Config,
    cache_flip: bool = True,
) -> List[CacheRecord]:
    """Encode every image + caption in ``dataset`` into cached records.

    ``model`` must have its VAE and text encoders loaded.
    """
    records: List[CacheRecord] = []
    flip_prob = config.dataset.flip_horizontal
    do_flip = cache_flip and flip_prob > 0 and not dataset.is_validation

    for idx in range(len(dataset)):
        path = dataset.image_paths[idx]
        bucket = dataset.buckets[dataset.item_bucket[idx]]
        caption = dataset._prepend_trigger(
            dataset.captions[idx], (config.dataset.trigger_word or "").strip()
        )
        prompt_embeds, pooled, _ = model.encode_prompts([caption])
        prompt_embeds = prompt_embeds.squeeze(0).cpu()
        pooled = pooled.squeeze(0).cpu()

        with Image.open(path) as img:
            base = resize_and_crop(img, bucket.width, bucket.height,
                                   random_crop=False, flip_prob=0.0)
        variants = [base]
        if do_flip:
            variants.append(ImageOps.mirror(base))

        for variant in variants:
            pixel_values = to_normalized_tensor(variant).unsqueeze(0)
            latents = model.encode_images(pixel_values).squeeze(0).cpu()
            records.append(
                CacheRecord(
                    latents=latents,
                    prompt_embeds=prompt_embeds,
                    pooled=pooled,
                    bucket_idx=dataset.item_bucket[idx],
                )
            )

    logger.info(
        "Built cache: %d records from %d images (%s split).",
        len(records), len(dataset),
        "val" if dataset.is_validation else "train",
    )
    return records


@torch.no_grad()
def encode_dropout_caption(model, config: Config):
    """Pre-compute the single embed used for whole-caption dropout."""
    trigger = (config.dataset.trigger_word or "").strip()
    text = trigger if (trigger and config.dataset.keep_trigger_on_dropout) else ""
    prompt_embeds, pooled, _ = model.encode_prompts([text])
    return prompt_embeds.squeeze(0).cpu(), pooled.squeeze(0).cpu()
