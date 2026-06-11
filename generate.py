#!/usr/bin/env python
"""Inference: generate images from a trained Flux LoRA.

Examples
--------
Flux Dev:
    python generate.py \
        --base flux-dev \
        --lora outputs/influencer_dev_r32/lora.safetensors \
        --prompt "ohwx woman, studio portrait, soft light, photorealistic" \
        --num_images 4 --steps 30 --guidance 3.5

Flux Schnell (4 steps, guidance 0):
    python generate.py --base flux-schnell \
        --lora outputs/run/lora.safetensors \
        --prompt "ohwx woman in a cafe, instagram photo" --steps 4 --guidance 0

On a single 16GB T4 keep --quantize nf4 and --cpu_offload (defaults).
"""

from __future__ import annotations

import argparse
import os

import torch

from src.utils.logging_utils import get_logger

logger = get_logger()

BASE_MODELS = {
    "flux-dev": "black-forest-labs/FLUX.1-dev",
    "flux-schnell": "black-forest-labs/FLUX.1-schnell",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate images from a Flux LoRA.")
    p.add_argument("--base", choices=list(BASE_MODELS), default="flux-dev")
    p.add_argument("--model_path", help="Override the HF model id / local path.")
    p.add_argument("--lora", required=True, help="Path to lora.safetensors.")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative_prompt", default=None)
    p.add_argument("--num_images", type=int, default=4)
    p.add_argument("--steps", type=int, default=None, help="Inference steps.")
    p.add_argument("--guidance", type=float, default=None, help="Guidance scale.")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="outputs/generated")
    p.add_argument("--quantize", choices=["none", "nf4", "int8"], default="nf4")
    p.add_argument("--cpu_offload", action="store_true", default=True,
                   help="Enable model CPU offload (recommended for T4).")
    p.add_argument("--no_cpu_offload", dest="cpu_offload", action="store_false")
    return p.parse_args()


def _diffusers_quant(quantize: str):
    if quantize == "none":
        return None
    from diffusers import BitsAndBytesConfig

    if quantize == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def _transformers_quant(quantize: str):
    if quantize == "none":
        return None
    from transformers import BitsAndBytesConfig

    if quantize == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return BitsAndBytesConfig(load_in_8bit=True)


def build_pipeline(args):
    from diffusers import FluxPipeline, FluxTransformer2DModel
    from transformers import T5EncoderModel

    model_id = args.model_path or BASE_MODELS[args.base]
    dtype = torch.bfloat16

    components = {}
    diff_q = _diffusers_quant(args.quantize)
    if diff_q is not None:
        logger.info("Loading quantized transformer (%s)...", args.quantize)
        components["transformer"] = FluxTransformer2DModel.from_pretrained(
            model_id, subfolder="transformer", quantization_config=diff_q,
            torch_dtype=dtype,
        )
        tf_q = _transformers_quant(args.quantize)
        components["text_encoder_2"] = T5EncoderModel.from_pretrained(
            model_id, subfolder="text_encoder_2", quantization_config=tf_q,
            torch_dtype=dtype,
        )

    pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype, **components)

    logger.info("Loading LoRA weights from %s", args.lora)
    pipe.load_lora_weights(args.lora)
    # LoRA strength is applied per-call via joint_attention_kwargs={"scale": ...}.

    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=False)
    return pipe


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    is_schnell = args.base == "flux-schnell"
    steps = args.steps if args.steps is not None else (4 if is_schnell else 30)
    guidance = args.guidance if args.guidance is not None else (0.0 if is_schnell else 3.5)

    pipe = build_pipeline(args)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(args.seed)

    logger.info("Generating %d image(s) | steps=%d guidance=%.1f", args.num_images, steps, guidance)
    images = pipe(
        prompt=args.prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        height=args.height,
        width=args.width,
        num_images_per_prompt=args.num_images,
        generator=generator,
        joint_attention_kwargs={"scale": args.lora_scale},
    ).images

    for i, image in enumerate(images):
        path = os.path.join(args.out, f"gen_{i:03d}.png")
        image.save(path)
        logger.info("Saved %s", path)
    logger.info("Done. %d images in %s", len(images), args.out)


if __name__ == "__main__":
    main()
