"""LoRA construction, save and load helpers built on peft + diffusers.

Adapters are attached to the Flux transformer with peft. Weights are exported in
the standard diffusers LoRA format (``lora.safetensors``) so they load directly
in ``FluxPipeline.load_lora_weights`` and in ComfyUI / other tooling.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import torch
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict

from ..config import LoRAConfig


def build_lora_config(cfg: LoRAConfig) -> LoraConfig:
    return LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        init_lora_weights="gaussian",
        target_modules=cfg.target_modules,
    )


def attach_lora(transformer, cfg: LoRAConfig) -> None:
    """Add LoRA adapters to the transformer in-place."""
    transformer.add_adapter(build_lora_config(cfg))


def get_lora_state_dict(transformer) -> Dict[str, torch.Tensor]:
    """Extract the trainable LoRA weights as a plain (fp32) state dict."""
    state = get_peft_model_state_dict(transformer)
    return {k: v.detach().cpu().float() for k, v in state.items()}


def save_lora(
    transformer,
    output_dir: str,
    weight_name: str = "lora.safetensors",
    metadata: Optional[Dict] = None,
) -> str:
    """Save LoRA weights in diffusers format and write training metadata.

    Returns the path to the saved ``.safetensors`` file.
    """
    from diffusers import FluxPipeline

    os.makedirs(output_dir, exist_ok=True)
    lora_state_dict = get_lora_state_dict(transformer)

    FluxPipeline.save_lora_weights(
        save_directory=output_dir,
        transformer_lora_layers=lora_state_dict,
        weight_name=weight_name,
        safe_serialization=True,
    )

    if metadata is not None:
        meta_path = os.path.join(output_dir, "training_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return os.path.join(output_dir, weight_name)


def trainable_parameters(transformer) -> List[torch.nn.Parameter]:
    return [p for p in transformer.parameters() if p.requires_grad]


def count_trainable_parameters(transformer) -> int:
    return sum(p.numel() for p in transformer.parameters() if p.requires_grad)
