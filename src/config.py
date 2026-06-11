"""Configuration system for the Flux LoRA training framework.

A single YAML file fully describes a training run. The YAML is parsed into a
nested set of dataclasses so the rest of the codebase gets typed, validated
access to every option (instead of passing dictionaries around).

Adding a new backbone (SDXL, SD 1.5) later only requires extending
``ModelConfig.base_model`` and the model factory in ``src/models``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import yaml


# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    # "flux-dev" or "flux-schnell" today. SDXL / SD1.5 are reserved for later.
    base_model: str = "flux-dev"
    pretrained_model_name_or_path: str = "black-forest-labs/FLUX.1-dev"
    revision: Optional[str] = None
    # dtype used for the frozen backbone weights ("bf16" | "fp16" | "fp32")
    weight_dtype: str = "bf16"
    # Quantize the 12B transformer so it fits a 16GB T4. "nf4" (QLoRA-style) is
    # the default and recommended for Kaggle T4s. "int8" | "none" also allowed.
    quantize: str = "nf4"
    # T5-XXL is ~9.5GB; quantizing it saves VRAM during the (cached) encode pass.
    quantize_text_encoder: bool = True


@dataclass
class LoRAConfig:
    rank: int = 32
    alpha: int = 32
    dropout: float = 0.05
    # Which transformer sub-modules receive LoRA adapters.
    target_modules: List[str] = field(
        default_factory=lambda: [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
            "ff.net.0.proj",
            "ff.net.2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
        ]
    )
    # Train the CLIP text encoder LoRA as well (kept off by default for T4 VRAM).
    train_text_encoder: bool = False


@dataclass
class DatasetConfig:
    # Folder of images (+ optional .txt caption files with matching names).
    images_dir: str = "datasets/influencer"
    # A word/phrase prepended to every caption that the LoRA learns to bind to.
    trigger_word: Optional[str] = None
    resolution: int = 1024
    # Aspect ratio bucketing.
    enable_bucketing: bool = True
    bucket_step: int = 64
    min_bucket_resolution: int = 512
    max_bucket_resolution: int = 1536
    # Caching VAE latents / text embeds to disk speeds up T4 epochs hugely.
    cache_latents: bool = True
    num_workers: int = 2
    # --- augmentation / overfitting prevention ---
    caption_dropout: float = 0.05      # probability of using an empty caption
    caption_shuffle: bool = True       # shuffle comma separated caption tags
    token_dropout: float = 0.0         # probability of dropping individual tags
    flip_horizontal: float = 0.5       # probability of horizontal flip
    random_crop: bool = True           # random (vs. center) crop within a bucket
    keep_trigger_on_dropout: bool = True


@dataclass
class CaptioningConfig:
    enabled: bool = True
    # "florence2" | "none". JoyCaption can be slotted in via the same interface.
    method: str = "florence2"
    model_name: str = "microsoft/Florence-2-large"
    task_prompt: str = "<MORE_DETAILED_CAPTION>"
    max_new_tokens: int = 256
    overwrite_existing: bool = False
    prefix: str = ""   # text prepended to every generated caption
    suffix: str = ""   # text appended to every generated caption


@dataclass
class OptimizerConfig:
    # "adamw" | "adamw8bit"
    name: str = "adamw8bit"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    max_grad_norm: float = 1.0


@dataclass
class SchedulerConfig:
    # "cosine" | "constant" | "linear" | "constant_with_warmup"
    name: str = "cosine"
    warmup_steps: int = 50
    num_cycles: float = 0.5


@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    mixed_precision: str = "bf16"          # "bf16" | "fp16" | "no"
    gradient_checkpointing: bool = True
    enable_xformers: bool = True
    cpu_offload: bool = False              # text encoders / vae offload to CPU
    seed: int = 42
    max_train_steps: Optional[int] = None  # overrides epochs when set
    # Flow-matching timestep sampling (Flux).
    weighting_scheme: str = "logit_normal"  # "logit_normal" | "uniform" | "sigma_sqrt"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    guidance_scale: float = 1.0            # embedded guidance for Flux-dev


@dataclass
class ValidationConfig:
    enabled: bool = True
    prompts: List[str] = field(default_factory=list)
    sample_every: int = 200
    num_images_per_prompt: int = 1
    height: int = 1024
    width: int = 1024
    guidance_scale: float = 3.5            # inference guidance
    num_inference_steps: int = 28
    seed: int = 1234
    # Validation-loss based early stopping.
    early_stopping: bool = True
    early_stopping_patience: int = 5       # evaluations without improvement
    early_stopping_min_delta: float = 1e-4
    val_split: float = 0.1                 # fraction of images held out for loss
    eval_every: int = 200                  # steps between validation-loss evals


@dataclass
class CheckpointConfig:
    output_dir: str = "outputs"
    save_every: int = 500
    save_total_limit: int = 3              # keep N most recent intermediate ckpts
    resume_from: Optional[str] = None


@dataclass
class LoggingConfig:
    tensorboard: bool = True
    csv: bool = True
    log_every: int = 10
    project_name: str = "flux-lora"
    run_name: Optional[str] = None


# --------------------------------------------------------------------------- #
# Root config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    captioning: CaptioningConfig = field(default_factory=CaptioningConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # ----------------------------- loaders --------------------------------- #
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        section_types = {
            "model": ModelConfig,
            "lora": LoRAConfig,
            "dataset": DatasetConfig,
            "captioning": CaptioningConfig,
            "optimizer": OptimizerConfig,
            "scheduler": SchedulerConfig,
            "training": TrainingConfig,
            "validation": ValidationConfig,
            "checkpoint": CheckpointConfig,
            "logging": LoggingConfig,
        }
        kwargs = {}
        for key, dc_type in section_types.items():
            section = raw.get(key, {}) or {}
            valid_fields = {f for f in dc_type.__dataclass_fields__}
            unknown = set(section) - valid_fields
            if unknown:
                raise ValueError(f"Unknown keys in '{key}' config: {sorted(unknown)}")
            kwargs[key] = dc_type(**section)
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    # ----------------------------- validation ------------------------------ #
    def validate(self) -> None:
        if self.model.base_model not in ("flux-dev", "flux-schnell"):
            raise ValueError(
                f"Unsupported base_model '{self.model.base_model}'. "
                "Only 'flux-dev' and 'flux-schnell' are implemented."
            )
        if self.model.quantize not in ("none", "int8", "nf4"):
            raise ValueError(
                f"Unsupported quantize '{self.model.quantize}'. "
                "Use 'nf4', 'int8' or 'none'."
            )
        if self.optimizer.name not in ("adamw", "adamw8bit"):
            raise ValueError(f"Unsupported optimizer '{self.optimizer.name}'.")
        if self.scheduler.name not in (
            "cosine",
            "constant",
            "linear",
            "constant_with_warmup",
        ):
            raise ValueError(f"Unsupported scheduler '{self.scheduler.name}'.")
        if self.lora.rank <= 0:
            raise ValueError("lora.rank must be > 0")
        if not 0.0 <= self.dataset.caption_dropout <= 1.0:
            raise ValueError("dataset.caption_dropout must be in [0, 1]")

    @property
    def is_schnell(self) -> bool:
        return self.model.base_model == "flux-schnell"
