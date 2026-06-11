"""Flux backbone wrapper: loading, quantization, LoRA, and the training step.

The class deliberately loads components lazily and in stages so the trainer can:

1. load text encoders -> cache all caption embeddings -> free text encoders,
2. load VAE -> cache all image latents -> free VAE,
3. load the (NF4-quantized) transformer + LoRA and train.

This staged flow is what makes 12B-parameter Flux fit on a 16GB T4.

The flow-matching loss mirrors the official diffusers
``train_dreambooth_lora_flux.py`` so trained adapters behave identically to the
reference implementation.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch

from ..config import Config
from ..utils.memory import clear_memory, str_to_dtype
from . import lora as lora_utils
from .encoders import encode_prompts

logger = logging.getLogger("flux_lora.model")


class FluxModel:
    def __init__(self, config: Config, device: torch.device):
        self.config = config
        self.device = device
        self.weight_dtype = str_to_dtype(config.model.weight_dtype)
        self.max_sequence_length = 256 if config.is_schnell else 512

        # Components (loaded on demand).
        self.tokenizer = None          # CLIP tokenizer
        self.tokenizer_2 = None        # T5 tokenizer
        self.text_encoder = None       # CLIP
        self.text_encoder_2 = None     # T5
        self.vae = None
        self.transformer = None
        self.noise_scheduler = None

        # Cached VAE constants (kept after VAE is freed).
        self.vae_scale_factor = 8
        self.vae_shift_factor = 0.0
        self.vae_scaling_factor = 1.0

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _bnb_diffusers_config(self):
        from diffusers import BitsAndBytesConfig as DiffusersBnbConfig

        q = self.config.model.quantize
        if q == "nf4":
            return DiffusersBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.weight_dtype,
            )
        if q == "int8":
            return DiffusersBnbConfig(load_in_8bit=True)
        return None

    def _bnb_transformers_config(self):
        from transformers import BitsAndBytesConfig as TfBnbConfig

        if not self.config.model.quantize_text_encoder:
            return None
        q = self.config.model.quantize
        if q == "nf4":
            return TfBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.weight_dtype,
            )
        if q == "int8":
            return TfBnbConfig(load_in_8bit=True)
        return None

    def load_text_encoders(self) -> None:
        from transformers import (
            CLIPTextModel,
            CLIPTokenizer,
            T5EncoderModel,
            T5TokenizerFast,
        )

        path = self.config.model.pretrained_model_name_or_path
        rev = self.config.model.revision
        logger.info("Loading CLIP + T5 text encoders...")

        self.tokenizer = CLIPTokenizer.from_pretrained(
            path, subfolder="tokenizer", revision=rev
        )
        self.tokenizer_2 = T5TokenizerFast.from_pretrained(
            path, subfolder="tokenizer_2", revision=rev
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            path, subfolder="text_encoder", revision=rev, torch_dtype=self.weight_dtype
        ).to(self.device)
        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()

        tf_quant = self._bnb_transformers_config()
        if tf_quant is not None:
            self.text_encoder_2 = T5EncoderModel.from_pretrained(
                path, subfolder="text_encoder_2", revision=rev,
                quantization_config=tf_quant, torch_dtype=self.weight_dtype,
            )
        else:
            self.text_encoder_2 = T5EncoderModel.from_pretrained(
                path, subfolder="text_encoder_2", revision=rev,
                torch_dtype=self.weight_dtype,
            ).to(self.device)
        self.text_encoder_2.requires_grad_(False)
        self.text_encoder_2.eval()

    def load_vae(self) -> None:
        from diffusers import AutoencoderKL

        path = self.config.model.pretrained_model_name_or_path
        logger.info("Loading VAE...")
        self.vae = AutoencoderKL.from_pretrained(
            path, subfolder="vae", revision=self.config.model.revision,
            torch_dtype=self.weight_dtype,
        ).to(self.device)
        self.vae.requires_grad_(False)
        self.vae.eval()

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.vae_shift_factor = self.vae.config.shift_factor
        self.vae_scaling_factor = self.vae.config.scaling_factor

    def load_transformer(self) -> None:
        from diffusers import FluxTransformer2DModel, FlowMatchEulerDiscreteScheduler

        path = self.config.model.pretrained_model_name_or_path
        rev = self.config.model.revision
        logger.info("Loading Flux transformer (quantize=%s)...", self.config.model.quantize)

        diff_quant = self._bnb_diffusers_config()
        if diff_quant is not None:
            self.transformer = FluxTransformer2DModel.from_pretrained(
                path, subfolder="transformer", revision=rev,
                quantization_config=diff_quant, torch_dtype=self.weight_dtype,
            )
        else:
            self.transformer = FluxTransformer2DModel.from_pretrained(
                path, subfolder="transformer", revision=rev,
                torch_dtype=self.weight_dtype,
            ).to(self.device)

        self.transformer.requires_grad_(False)

        self.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            path, subfolder="scheduler", revision=rev
        )

        # Attach LoRA adapters (these are the only trainable params).
        lora_utils.attach_lora(self.transformer, self.config.lora)
        n_trainable = lora_utils.count_trainable_parameters(self.transformer)
        logger.info("LoRA attached: %d trainable parameters.", n_trainable)

    def setup_memory_optimizations(self) -> None:
        tcfg = self.config.training
        if tcfg.gradient_checkpointing and self.transformer is not None:
            self.transformer.enable_gradient_checkpointing()
            logger.info("Gradient checkpointing enabled.")
        if tcfg.enable_xformers and self.transformer is not None:
            try:
                self.transformer.enable_xformers_memory_efficient_attention()
                logger.info("xformers memory efficient attention enabled.")
            except Exception as exc:  # pragma: no cover - optional dep
                logger.warning("Could not enable xformers (%s).", exc)

    # ------------------------------------------------------------------ #
    # Freeing (staged loading)
    # ------------------------------------------------------------------ #
    def free_text_encoders(self) -> None:
        self.text_encoder = None
        self.text_encoder_2 = None
        clear_memory()
        logger.info("Text encoders freed from memory.")

    def free_vae(self) -> None:
        # Keep config constants; drop the weights.
        self.vae = None
        clear_memory()
        logger.info("VAE freed from memory.")

    # ------------------------------------------------------------------ #
    # Encoding
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def encode_prompts(self, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return encode_prompts(
            self.text_encoder, self.tokenizer,
            self.text_encoder_2, self.tokenizer_2,
            prompts, self.device, self.max_sequence_length,
        )

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """VAE-encode pixel values in [-1, 1] to scaled latents (model input)."""
        pixel_values = pixel_values.to(self.device, dtype=self.weight_dtype)
        latents = self.vae.encode(pixel_values).latent_dist.sample()
        latents = (latents - self.vae_shift_factor) * self.vae_scaling_factor
        return latents.to(dtype=self.weight_dtype)

    # ------------------------------------------------------------------ #
    # Flow-matching training step
    # ------------------------------------------------------------------ #
    def _get_sigmas(self, timesteps: torch.Tensor, n_dim: int, dtype) -> torch.Tensor:
        sigmas = self.noise_scheduler.sigmas.to(device=self.device, dtype=dtype)
        schedule_timesteps = self.noise_scheduler.timesteps.to(self.device)
        timesteps = timesteps.to(self.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def compute_loss(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Flux flow-matching loss for one (possibly cached) batch."""
        from diffusers import FluxPipeline
        from diffusers.training_utils import (
            compute_density_for_timestep_sampling,
            compute_loss_weighting_for_sd3,
        )

        tcfg = self.config.training
        latents = latents.to(self.device, dtype=self.weight_dtype)
        prompt_embeds = prompt_embeds.to(self.device, dtype=self.weight_dtype)
        pooled_prompt_embeds = pooled_prompt_embeds.to(self.device, dtype=self.weight_dtype)
        text_ids = text_ids.to(self.device, dtype=self.weight_dtype)

        bsz, channels, height, width = latents.shape
        noise = torch.randn_like(latents)

        # Positional ids for the latent patches.
        latent_image_ids = FluxPipeline._prepare_latent_image_ids(
            bsz, height // 2, width // 2, self.device, self.weight_dtype
        )

        # Sample timesteps via the configured density (logit-normal by default).
        u = compute_density_for_timestep_sampling(
            weighting_scheme=tcfg.weighting_scheme,
            batch_size=bsz,
            logit_mean=tcfg.logit_mean,
            logit_std=tcfg.logit_std,
            mode_scale=1.29,
        )
        indices = (u * self.noise_scheduler.config.num_train_timesteps).long()
        timesteps = self.noise_scheduler.timesteps[indices].to(self.device)

        # Add noise (flow matching interpolation).
        sigmas = self._get_sigmas(timesteps, latents.ndim, self.weight_dtype)
        noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

        packed = FluxPipeline._pack_latents(noisy_latents, bsz, channels, height, width)

        # Embedded guidance for Flux-dev only (schnell is guidance distilled).
        transformer = self._unwrapped()
        if getattr(transformer.config, "guidance_embeds", False):
            guidance = torch.full([1], tcfg.guidance_scale, device=self.device)
            guidance = guidance.expand(bsz)
        else:
            guidance = None

        model_pred = self.transformer(
            hidden_states=packed,
            timestep=timesteps / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            return_dict=False,
        )[0]

        model_pred = FluxPipeline._unpack_latents(
            model_pred,
            height=height * self.vae_scale_factor,
            width=width * self.vae_scale_factor,
            vae_scale_factor=self.vae_scale_factor,
        )

        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme=tcfg.weighting_scheme, sigmas=sigmas
        )
        target = noise - latents
        loss = torch.mean(
            (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(bsz, -1),
            dim=1,
        )
        return loss.mean()

    def _unwrapped(self):
        """Return the underlying transformer even when wrapped by DDP/accelerate."""
        m = self.transformer
        return getattr(m, "module", m)

    # ------------------------------------------------------------------ #
    # Trainable params + saving
    # ------------------------------------------------------------------ #
    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        return lora_utils.trainable_parameters(self.transformer)

    def save_lora(self, output_dir: str, weight_name: str = "lora.safetensors",
                  metadata: Optional[Dict] = None) -> str:
        return lora_utils.save_lora(
            self._unwrapped(), output_dir, weight_name=weight_name, metadata=metadata
        )
