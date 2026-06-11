"""End-to-end training orchestration with Accelerate.

Pipeline:
    caption -> datasets -> cache latents+embeds -> free encoders ->
    load quantized transformer + LoRA -> train (grad-accum, mixed precision,
    checkpointing, sampling, early stopping) -> export lora.safetensors.

Supports single GPU and dual-T4 DDP transparently via ``accelerate launch``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from datetime import datetime
from typing import List, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from ..config import Config
from ..dataset.captioning import caption_directory
from ..dataset.dataset import BucketBatchSampler, split_train_val
from ..models.flux_model import FluxModel
from ..sampling.validation import ValidationSampler
from ..utils.logging_utils import MetricLogger, get_logger
from ..utils.memory import clear_memory, gpu_memory_summary, reset_peak_memory
from .cache import (
    CachedCollator,
    CachedTensorDataset,
    build_cache,
    encode_dropout_caption,
)
from .early_stopping import EarlyStopping
from .optimizers import build_optimizer
from .schedulers import build_scheduler

logger = get_logger()


class Trainer:
    def __init__(self, config: Config):
        self.config = config

        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            mixed_precision=config.training.mixed_precision,
        )
        # Pin each process to its own GPU before any model loads (QLoRA + DDP).
        if torch.cuda.is_available():
            torch.cuda.set_device(self.accelerator.local_process_index)

        set_seed(config.training.seed)

        self.run_name = config.logging.run_name or self._auto_run_name()
        self.output_dir = os.path.join(config.checkpoint.output_dir, self.run_name)
        self.ckpt_dir = os.path.join(self.output_dir, "checkpoints")
        if self.accelerator.is_main_process:
            os.makedirs(self.ckpt_dir, exist_ok=True)

        self.model = FluxModel(config, self.accelerator.device)
        self.validation_sampler = ValidationSampler(config, self.output_dir)
        self.early_stopping = EarlyStopping(
            patience=config.validation.early_stopping_patience,
            min_delta=config.validation.early_stopping_min_delta,
            enabled=config.validation.early_stopping,
        )
        self.metric_logger: Optional[MetricLogger] = None

        # Filled during preparation.
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.optimizer = None
        self.lr_scheduler = None
        self.text_ids: Optional[torch.Tensor] = None
        self.max_train_steps = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _auto_run_name(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.config.model.base_model}_r{self.config.lora.rank}_{ts}"

    # ------------------------------------------------------------------ #
    # Preparation
    # ------------------------------------------------------------------ #
    def prepare(self) -> None:
        acc = self.accelerator
        cfg = self.config

        # 1) Captioning (main process only, then sync).
        if cfg.captioning.enabled and acc.is_main_process:
            caption_directory(cfg.dataset.images_dir, cfg.captioning,
                              device=str(acc.device))
            clear_memory()
        acc.wait_for_everyone()

        # 2) Datasets / split.
        train_ds, val_ds = split_train_val(
            cfg.dataset, cfg.validation.val_split, seed=cfg.training.seed
        )

        # 3) Load encoders + VAE for the caching pass.
        self.model.load_text_encoders()
        self.model.load_vae()

        # 4) Validation prompt + dropout embeds (need text encoders).
        self.validation_sampler.precompute_embeddings(self.model)
        drop_pe, drop_pool = encode_dropout_caption(self.model, cfg)

        # 5) Cache latents + caption embeds.
        if acc.is_main_process:
            logger.info("Building train cache (mem: %s)", gpu_memory_summary())
        train_records = build_cache(self.model, train_ds, cfg, cache_flip=True)
        val_records = (
            build_cache(self.model, val_ds, cfg, cache_flip=False) if val_ds else []
        )

        # text_ids are constant; derive from any record.
        seq_len = train_records[0].prompt_embeds.shape[0]
        self.text_ids = torch.zeros(seq_len, 3)

        # 6) Free the text encoders (keep small VAE for sampling).
        self.model.free_text_encoders()

        # 7) Build dataloaders over the cached tensors.
        self._build_dataloaders(train_records, val_records, drop_pe, drop_pool)

        # 8) Load transformer + LoRA + memory optimizations.
        self.model.load_transformer()
        self.model.setup_memory_optimizations()
        self._cast_lora_fp32()

        if cfg.checkpoint.resume_from:
            self._load_lora_weights(cfg.checkpoint.resume_from)

        # 9) Optimizer + scheduler.
        steps_per_epoch = math.ceil(
            len(self.train_loader) / cfg.training.gradient_accumulation_steps
        )
        self.max_train_steps = (
            cfg.training.max_train_steps or cfg.training.epochs * steps_per_epoch
        )
        self.optimizer = build_optimizer(self.model.trainable_parameters(), cfg.optimizer)
        self.lr_scheduler = build_scheduler(
            self.optimizer, cfg.scheduler, self.max_train_steps, acc.num_processes
        )

        # 10) Accelerate prepare (DDP wrap + device placement of dataloaders).
        (
            self.model.transformer,
            self.optimizer,
            self.train_loader,
            self.lr_scheduler,
        ) = acc.prepare(
            self.model.transformer, self.optimizer, self.train_loader, self.lr_scheduler
        )
        if self.val_loader is not None:
            self.val_loader = acc.prepare(self.val_loader)

        # 11) Logging sinks (main process only).
        self.metric_logger = MetricLogger(
            log_dir=self.output_dir,
            use_tensorboard=cfg.logging.tensorboard,
            use_csv=cfg.logging.csv,
            is_main_process=acc.is_main_process,
        )
        if acc.is_main_process:
            cfg.save(os.path.join(self.output_dir, "config_used.yaml"))
            logger.info("Prepared. max_train_steps=%d | %s",
                        self.max_train_steps, gpu_memory_summary())

    def _cast_lora_fp32(self) -> None:
        # Keep LoRA params in fp32 for stable optimization on top of a
        # quantized/bf16 frozen base.
        try:
            from diffusers.training_utils import cast_training_params

            cast_training_params(self.model.transformer, dtype=torch.float32)
        except Exception as exc:  # pragma: no cover
            logger.warning("cast_training_params failed: %s", exc)

    def _build_dataloaders(self, train_records, val_records, drop_pe, drop_pool) -> None:
        cfg = self.config
        train_set = CachedTensorDataset(train_records)
        train_sampler = BucketBatchSampler(
            train_set.item_bucket, cfg.training.batch_size, shuffle=True, drop_last=False
        )
        train_collate = CachedCollator(
            drop_pe, drop_pool, cfg.dataset.caption_dropout, is_validation=False
        )
        self.train_loader = DataLoader(
            train_set, batch_sampler=train_sampler, collate_fn=train_collate,
            num_workers=0, pin_memory=True,
        )

        if val_records:
            val_set = CachedTensorDataset(val_records)
            val_sampler = BucketBatchSampler(
                val_set.item_bucket, cfg.training.batch_size, shuffle=False, drop_last=False
            )
            val_collate = CachedCollator(None, None, 0.0, is_validation=True)
            self.val_loader = DataLoader(
                val_set, batch_sampler=val_sampler, collate_fn=val_collate,
                num_workers=0, pin_memory=True,
            )

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def train(self) -> None:
        acc = self.accelerator
        cfg = self.config
        reset_peak_memory()

        transformer = self.model.transformer
        transformer.train()
        params = self.model.trainable_parameters()

        if acc.is_main_process:
            logger.info("Starting training: %d steps.", self.max_train_steps)
        start_time = time.time()
        running_loss = 0.0
        loss_count = 0
        progress_done = False

        for epoch in range(cfg.training.epochs):
            for batch in self.train_loader:
                with acc.accumulate(transformer):
                    loss = self.model.compute_loss(
                        batch["latents"],
                        batch["prompt_embeds"],
                        batch["pooled"],
                        self.text_ids,
                    )
                    acc.backward(loss)
                    if acc.sync_gradients:
                        acc.clip_grad_norm_(params, cfg.optimizer.max_grad_norm)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                running_loss += loss.detach().item()
                loss_count += 1

                if acc.sync_gradients:
                    self.global_step += 1
                    avg_loss = running_loss / max(loss_count, 1)
                    running_loss, loss_count = 0.0, 0
                    self._on_step(avg_loss, epoch)

                    if self.global_step >= self.max_train_steps or self.early_stopping.should_stop:
                        progress_done = True
                        break
            if progress_done:
                break

        elapsed = time.time() - start_time
        if acc.is_main_process:
            logger.info("Training finished in %.1f min | peak %s",
                        elapsed / 60.0, gpu_memory_summary())
        self._finalize(elapsed)

    def _on_step(self, avg_loss: float, epoch: int) -> None:
        acc = self.accelerator
        cfg = self.config
        step = self.global_step

        if step % cfg.logging.log_every == 0 and acc.is_main_process and self.metric_logger:
            lr = self.lr_scheduler.get_last_lr()[0]
            self.metric_logger.log(
                {"train/loss": avg_loss, "train/lr": lr, "train/epoch": epoch}, step
            )
            logger.info("step %d/%d | loss %.4f | lr %.2e",
                        step, self.max_train_steps, avg_loss, lr)

        # Validation loss + early stopping.
        if (
            self.val_loader is not None
            and cfg.validation.eval_every > 0
            and step % cfg.validation.eval_every == 0
        ):
            val_loss = self._evaluate()
            if acc.is_main_process and self.metric_logger:
                self.metric_logger.log({"val/loss": val_loss}, step)
                logger.info("step %d | val_loss %.4f", step, val_loss)
            is_best = self.early_stopping.is_best(val_loss)
            self.early_stopping.update(val_loss, step)
            if is_best and acc.is_main_process:
                self.best_val_loss = val_loss
                self._save_lora(os.path.join(self.output_dir, "best"),
                                extra={"val_loss": val_loss})

        # Periodic sampling.
        if (
            self.validation_sampler.enabled
            and cfg.validation.sample_every > 0
            and step % cfg.validation.sample_every == 0
            and acc.is_main_process
        ):
            self.validation_sampler.sample(self.model, step, self.metric_logger)
            clear_memory()

        # Checkpointing.
        if cfg.checkpoint.save_every > 0 and step % cfg.checkpoint.save_every == 0 \
                and acc.is_main_process:
            self._save_checkpoint(step)

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Deterministic validation loss (fixed RNG for comparability)."""
        transformer = self.model.transformer
        was_training = transformer.training
        transformer.eval()

        rng_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.config.validation.seed)

        total, n = 0.0, 0
        for batch in self.val_loader:
            loss = self.model.compute_loss(
                batch["latents"], batch["prompt_embeds"], batch["pooled"], self.text_ids
            )
            gathered = self.accelerator.gather(loss.detach().repeat(1))
            total += gathered.mean().item()
            n += 1

        torch.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if was_training:
            transformer.train()
        return total / max(n, 1)

    # ------------------------------------------------------------------ #
    # Saving
    # ------------------------------------------------------------------ #
    def _metadata(self, extra: Optional[dict] = None) -> dict:
        cfg = self.config
        meta = {
            "base_model": cfg.model.base_model,
            "pretrained_model_name_or_path": cfg.model.pretrained_model_name_or_path,
            "trigger_word": cfg.dataset.trigger_word,
            "lora_rank": cfg.lora.rank,
            "lora_alpha": cfg.lora.alpha,
            "resolution": cfg.dataset.resolution,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "learning_rate": cfg.optimizer.learning_rate,
            "optimizer": cfg.optimizer.name,
            "scheduler": cfg.scheduler.name,
            "quantize": cfg.model.quantize,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "framework": "flux-lora-kaggle",
        }
        if extra:
            meta.update(extra)
        return meta

    def _save_lora(self, directory: str, extra: Optional[dict] = None) -> str:
        path = self.model.save_lora(
            directory, weight_name="lora.safetensors", metadata=self._metadata(extra)
        )
        logger.info("Saved LoRA -> %s", path)
        return path

    def _save_checkpoint(self, step: int) -> None:
        ckpt = os.path.join(self.ckpt_dir, f"step_{step:06d}")
        self._save_lora(ckpt, extra={"checkpoint_step": step})
        self._prune_checkpoints()

    def _prune_checkpoints(self) -> None:
        limit = self.config.checkpoint.save_total_limit
        if limit <= 0:
            return
        ckpts = sorted(
            (d for d in os.listdir(self.ckpt_dir)
             if d.startswith("step_") and os.path.isdir(os.path.join(self.ckpt_dir, d))),
        )
        for stale in ckpts[:-limit]:
            shutil.rmtree(os.path.join(self.ckpt_dir, stale), ignore_errors=True)

    def _finalize(self, elapsed: float) -> None:
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            self._save_lora(
                self.output_dir,
                extra={"training_seconds": round(elapsed, 1),
                       "early_stopped": self.early_stopping.should_stop},
            )
            if self.metric_logger:
                self.metric_logger.close()
        self.accelerator.end_training()

    # ------------------------------------------------------------------ #
    # Resume (LoRA warm-start only)
    # ------------------------------------------------------------------ #
    def _load_lora_weights(self, path: str) -> None:
        try:
            from diffusers import FluxPipeline

            if os.path.isdir(path):
                weight_file = os.path.join(path, "lora.safetensors")
            else:
                weight_file = path
            state = FluxPipeline.lora_state_dict(weight_file)
            self.model.transformer.load_state_dict(state, strict=False)
            logger.info("Resumed LoRA weights from %s", weight_file)
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to resume LoRA weights from %s: %s", path, exc)


def run_training(config: Config) -> None:
    trainer = Trainer(config)
    trainer.prepare()
    trainer.train()
