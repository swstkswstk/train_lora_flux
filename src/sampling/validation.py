"""Validation sampling during training.

To keep VRAM low we *do not* reload the T5 encoder for sampling. Instead the
validation prompts are encoded once (while the text encoders are still loaded
for caption caching) and the embeddings are kept on CPU. At sample time a
lightweight ``FluxPipeline`` is assembled from the already-loaded transformer +
VAE (text encoders set to ``None``) and the cached embeddings are fed directly.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import torch

from ..config import Config

logger = logging.getLogger("flux_lora.validation")


class ValidationSampler:
    def __init__(self, config: Config, output_dir: str):
        self.config = config
        self.vcfg = config.validation
        self.samples_dir = os.path.join(output_dir, "samples")
        os.makedirs(self.samples_dir, exist_ok=True)
        # Cached embeddings: lists aligned with self.vcfg.prompts.
        self._prompt_embeds: List[torch.Tensor] = []
        self._pooled_embeds: List[torch.Tensor] = []
        self._ready = False

    @property
    def enabled(self) -> bool:
        return self.vcfg.enabled and len(self.vcfg.prompts) > 0

    def precompute_embeddings(self, model) -> None:
        """Encode validation prompts while text encoders are loaded; cache on CPU."""
        if not self.enabled:
            return
        logger.info("Pre-computing %d validation prompt embeddings.",
                    len(self.vcfg.prompts))
        for prompt in self.vcfg.prompts:
            prompt_embeds, pooled, _ = model.encode_prompts([prompt])
            self._prompt_embeds.append(prompt_embeds.cpu())
            self._pooled_embeds.append(pooled.cpu())
        self._ready = True

    def _build_pipeline(self, model):
        from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler

        # IMPORTANT: the pipeline calls scheduler.set_timesteps(), which mutates
        # the scheduler in place. Use an isolated copy so the training scheduler
        # (used by the flow-matching loss) keeps its full 1000-step schedule.
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            model.noise_scheduler.config
        )
        pipe = FluxPipeline(
            scheduler=scheduler,
            vae=model.vae,
            text_encoder=None,
            tokenizer=None,
            text_encoder_2=None,
            tokenizer_2=None,
            transformer=model._unwrapped(),
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe

    @torch.no_grad()
    def sample(self, model, step: int, metric_logger=None) -> List[str]:
        """Generate one image per validation prompt and save them to disk.

        Returns the list of written image paths.
        """
        if not self.enabled or not self._ready:
            return []
        if model.vae is None:
            logger.warning("VAE not loaded; skipping validation sampling.")
            return []

        transformer = model._unwrapped()
        was_training = transformer.training
        transformer.eval()

        pipe = self._build_pipeline(model)
        step_dir = os.path.join(self.samples_dir, f"step_{step:06d}")
        os.makedirs(step_dir, exist_ok=True)

        guidance = 0.0 if self.config.is_schnell else self.vcfg.guidance_scale
        written: List[str] = []
        generator = torch.Generator(device="cpu").manual_seed(self.vcfg.seed)

        for i, prompt in enumerate(self.vcfg.prompts):
            prompt_embeds = self._prompt_embeds[i].to(model.device, dtype=model.weight_dtype)
            pooled = self._pooled_embeds[i].to(model.device, dtype=model.weight_dtype)
            try:
                result = pipe(
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled,
                    num_inference_steps=self.vcfg.num_inference_steps,
                    guidance_scale=guidance,
                    height=self.vcfg.height,
                    width=self.vcfg.width,
                    num_images_per_prompt=self.vcfg.num_images_per_prompt,
                    generator=generator,
                )
            except Exception as exc:  # pragma: no cover - sampling is best-effort
                logger.error("Validation sampling failed for prompt %d: %s", i, exc)
                continue

            for j, image in enumerate(result.images):
                path = os.path.join(step_dir, f"prompt{i:02d}_img{j:02d}.png")
                image.save(path)
                written.append(path)
                if metric_logger is not None:
                    metric_logger.log_image(f"val/prompt_{i:02d}", image, step)

        if was_training:
            transformer.train()

        logger.info("Saved %d validation images to %s", len(written), step_dir)
        return written
