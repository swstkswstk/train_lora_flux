"""Auto captioning.

A small interface (``BaseCaptioner``) keeps the rest of the codebase agnostic
to the captioning backend. Florence-2 is the default implementation; JoyCaption
or BLIP can be added by implementing the same ``caption(image) -> str`` method.

Captions are written next to each image as ``<name>.txt`` so they can be edited
by hand afterwards and are reused on subsequent runs.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from PIL import Image

from ..config import CaptioningConfig
from ..utils.memory import clear_memory

logger = logging.getLogger("flux_lora.captioning")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


class BaseCaptioner:
    """Interface every captioner implements."""

    def caption(self, image: Image.Image) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def unload(self) -> None:
        """Free model weights from VRAM/RAM."""
        clear_memory()


class Florence2Captioner(BaseCaptioner):
    """Microsoft Florence-2 captioner via transformers.

    Florence-2 is lightweight (~0.8B for large) and produces detailed,
    photorealistic captions that work well for influencer datasets.
    """

    def __init__(self, cfg: CaptioningConfig, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.cfg = cfg
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        logger.info("Loading Florence-2 model '%s'...", cfg.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=self.dtype, trust_remote_code=True
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            cfg.model_name, trust_remote_code=True
        )
        self.model.eval()

    def caption(self, image: Image.Image) -> str:
        import torch

        if image.mode != "RGB":
            image = image.convert("RGB")
        prompt = self.cfg.task_prompt
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")
        inputs = {
            k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
            for k, v in inputs.items()
        }
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=self.cfg.max_new_tokens,
                num_beams=3,
                do_sample=False,
            )
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            text, task=prompt, image_size=(image.width, image.height)
        )
        caption = parsed.get(prompt, "")
        if isinstance(caption, dict):  # some tasks return dicts
            caption = caption.get("caption", "")
        return str(caption).strip()

    def unload(self) -> None:
        del self.model
        self.model = None
        super().unload()


def build_captioner(cfg: CaptioningConfig, device: str = "cuda") -> Optional[BaseCaptioner]:
    if not cfg.enabled or cfg.method == "none":
        return None
    if cfg.method == "florence2":
        return Florence2Captioner(cfg, device=device)
    raise ValueError(
        f"Unknown captioning method '{cfg.method}'. Supported: 'florence2', 'none'."
    )


def _list_images(images_dir: str) -> List[str]:
    return sorted(
        os.path.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(IMAGE_EXTS)
    )


def _format_caption(raw: str, cfg: CaptioningConfig) -> str:
    parts = [p for p in (cfg.prefix, raw, cfg.suffix) if p]
    return " ".join(parts).strip()


def caption_directory(
    images_dir: str,
    cfg: CaptioningConfig,
    device: str = "cuda",
) -> int:
    """Generate ``.txt`` captions for every image in ``images_dir``.

    Returns the number of captions written. Skips images that already have a
    caption unless ``cfg.overwrite_existing`` is set. The model is unloaded
    afterwards so VRAM is freed before training starts.
    """
    images = _list_images(images_dir)
    if not images:
        logger.warning("No images found in %s", images_dir)
        return 0

    captioner = build_captioner(cfg, device=device)
    if captioner is None:
        logger.info("Captioning disabled; using existing .txt files only.")
        return 0

    written = 0
    try:
        for path in images:
            txt_path = os.path.splitext(path)[0] + ".txt"
            if os.path.exists(txt_path) and not cfg.overwrite_existing:
                continue
            try:
                with Image.open(path) as img:
                    raw = captioner.caption(img)
            except Exception as exc:  # pragma: no cover
                logger.error("Failed to caption %s: %s", path, exc)
                continue
            caption = _format_caption(raw, cfg)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(caption)
            written += 1
            logger.info("[%d/%d] %s -> %s", written, len(images),
                        os.path.basename(path), caption[:80])
    finally:
        captioner.unload()

    logger.info("Captioning complete: %d new captions written.", written)
    return written
