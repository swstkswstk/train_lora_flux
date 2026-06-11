"""Text-encoding helpers for Flux (CLIP-L pooled + T5-XXL sequence embeds).

These mirror the logic inside ``diffusers`` ``FluxPipeline`` so that embeddings
produced here are identical to what the pipeline would compute at inference.
Kept standalone so the trainer can pre-compute + cache embeddings and then free
the (very large) T5 encoder from VRAM - essential for fitting Flux on a T4.
"""

from __future__ import annotations

from typing import List, Tuple

import torch


@torch.no_grad()
def encode_with_clip(
    text_encoder,
    tokenizer,
    prompts: List[str],
    device: torch.device,
) -> torch.Tensor:
    """Return CLIP pooled embeddings, shape (B, 768)."""
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_overflowing_tokens=False,
        return_length=False,
        return_tensors="pt",
    )
    outputs = text_encoder(
        text_inputs.input_ids.to(device), output_hidden_states=False
    )
    pooled = outputs.pooler_output
    return pooled.to(dtype=text_encoder.dtype, device=device)


@torch.no_grad()
def encode_with_t5(
    text_encoder,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    max_sequence_length: int = 512,
) -> torch.Tensor:
    """Return T5 sequence embeddings, shape (B, seq_len, 4096)."""
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_length=False,
        return_overflowing_tokens=False,
        return_tensors="pt",
    )
    embeds = text_encoder(text_inputs.input_ids.to(device))[0]
    return embeds.to(dtype=text_encoder.dtype, device=device)


@torch.no_grad()
def encode_prompts(
    clip_text_encoder,
    clip_tokenizer,
    t5_text_encoder,
    t5_tokenizer,
    prompts: List[str],
    device: torch.device,
    max_sequence_length: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full Flux text conditioning.

    Returns
    -------
    prompt_embeds: (B, seq_len, 4096) from T5
    pooled_prompt_embeds: (B, 768) from CLIP
    text_ids: (seq_len, 3) positional ids (all zeros for text tokens)
    """
    pooled = encode_with_clip(clip_text_encoder, clip_tokenizer, prompts, device)
    prompt_embeds = encode_with_t5(
        t5_text_encoder, t5_tokenizer, prompts, device, max_sequence_length
    )
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=prompt_embeds.dtype)
    return prompt_embeds, pooled, text_ids
