# Flux LoRA Kaggle

A **minimal, modular, Kaggle-compatible** framework for training high-quality
**Flux LoRA** models - purpose-built for **AI influencers / virtual characters**
from 40-50 images, running on **dual NVIDIA T4** GPUs via Accelerate.

Inspired by [AI Toolkit](https://github.com/ostris/ai-toolkit) but stripped down
to a single job: *train a reusable, photorealistic, face-consistent Flux LoRA.*

No web UI, no Gradio, no API server, no agents - just clean training code.

---

## Features

- **Backbones:** Flux.1 Dev and Flux.1 Schnell (Diffusers ecosystem).
- **Fits a 16GB T4** via NF4 (QLoRA-style) quantization of the 12B transformer.
- **Dual-T4 data parallelism** through `accelerate launch`.
- **Dataset pipeline:** Florence-2 auto-captioning, trigger token, auto-resize,
  smart center/random crop, aspect-ratio bucketing.
- **Overfitting prevention:** caption dropout/shuffle, token dropout, horizontal
  flip, random crop, LoRA dropout.
- **Memory:** gradient checkpointing, mixed precision, gradient accumulation,
  xformers, latent + text-embed caching (frees T5 from VRAM), optional CPU offload.
- **Validation:** periodic sample generation + validation-loss early stopping.
- **Checkpointing** every N steps with `save_total_limit` pruning.
- **Logging:** TensorBoard + CSV.
- **Export:** `lora.safetensors` (diffusers format) + `training_metadata.json`.
- **Inference:** `generate.py` for Flux Dev and Schnell.
- **Extensible:** SDXL / SD 1.5 can be added behind the same `Config`/model factory.

---

## Project structure

```
flux-lora-kaggle/
├── configs/                 # YAML run configs (flux_dev_lora.yaml, flux_schnell_lora.yaml)
├── datasets/                # your images go here (datasets/influencer/)
├── src/
│   ├── config.py            # typed config dataclasses + YAML loader
│   ├── dataset/             # captioning, bucketing, preprocess, dataset
│   ├── models/              # FluxModel, LoRA, text encoders
│   ├── training/            # trainer, optimizers, schedulers, cache, early stopping
│   ├── sampling/            # validation sampler
│   └── utils/               # logging + memory helpers
├── scripts/caption.py       # standalone captioning CLI
├── outputs/                 # checkpoints, samples, lora.safetensors
├── notebooks/kaggle_train.ipynb
├── train.py                 # training entrypoint
├── generate.py              # inference entrypoint
├── requirements.txt
└── README.md
```

---

## Quick start (local / single GPU)

```bash
pip install -r requirements.txt

# 1. put images in datasets/influencer/
# 2. (optional) caption them
python scripts/caption.py --images_dir datasets/influencer --overwrite

# 3. train
python train.py --config configs/flux_dev_lora.yaml --trigger_word "ohwx woman"

# 4. generate
python generate.py --base flux-dev \
  --lora outputs/<run_name>/lora.safetensors \
  --prompt "ohwx woman, studio portrait, photorealistic" --num_images 4
```

---

## Kaggle setup guide

1. **Notebook settings**
   - Accelerator: **GPU T4 x2**
   - Internet: **On** (to download Flux weights)
2. **Hugging Face token** (Flux.1-dev is gated): *Add-ons -> Secrets -> `HF_TOKEN`*.
   (Flux.1-schnell is ungated and needs no token.)
3. **Attach your images** as a Kaggle Dataset (mounts at `/kaggle/input/...`).
4. Open `notebooks/kaggle_train.ipynb` and run the cells top to bottom:
   **Setup -> Dataset loading -> Captioning -> Train -> Inference -> Export**.

The notebook writes a ready-made `accelerate` config for dual T4 and launches
data-parallel training across both GPUs.

---

## Dataset preparation guide

Put images in `datasets/influencer/`. Optional captions are `.txt` files with the
same base name (`001.jpg` -> `001.txt`).

Recommended composition for one influencer (40-50 images):

| Category           | Count | Notes                               |
|--------------------|-------|-------------------------------------|
| Close-up face      | 10-12 | Sharp, varied expressions           |
| Half / upper body  | 12-15 | Different outfits + backgrounds      |
| Full body          | 8-10  | Various poses                        |
| Lighting variety   | 5-8   | Indoor, outdoor, golden hour, studio |
| Angle variety      | 5-8   | Front, 3/4, profile                  |

**Most important factor: a consistent face.** Avoid sunglasses, heavy filters,
motion blur, and occlusions.

> Do **not** put the trigger word inside the `.txt` captions. It is prepended at
> train time (`dataset.trigger_word`) so the same captions are reusable.

---

## Captioning workflow

Auto-captioning uses **Florence-2** (`<MORE_DETAILED_CAPTION>`), which produces
detailed natural-language captions that suit photorealistic characters.

```bash
python scripts/caption.py --images_dir datasets/influencer --overwrite
```

- Captions are saved as `.txt` next to each image - **review/edit them**.
- During training, captions are augmented (whole-caption dropout) and the trigger
  word is prepended automatically.
- To swap in JoyCaption/BLIP later, implement `BaseCaptioner` in
  `src/dataset/captioning.py` and register it in `build_captioner`.

---

## Training workflow

Edit `configs/flux_dev_lora.yaml` (set `trigger_word` and `validation.prompts`),
then:

```bash
python train.py --config configs/flux_dev_lora.yaml
```

What happens under the hood:
1. Caption any uncaptioned images (Florence-2).
2. Build train/val split; cache **VAE latents + caption embeddings** to free the
   T5 encoder (~9.5GB) from VRAM.
3. Load the **NF4-quantized** Flux transformer, attach LoRA (fp32 adapters).
4. Train with grad accumulation, mixed precision, gradient checkpointing.
5. Every `sample_every` steps -> validation images in `outputs/<run>/samples/`.
6. Every `eval_every` steps -> validation loss + early stopping; best LoRA saved.
7. Every `save_every` steps -> checkpoint in `outputs/<run>/checkpoints/`.
8. On finish -> `outputs/<run>/lora.safetensors` + `training_metadata.json`.

Useful CLI overrides: `--rank --alpha --learning_rate --epochs --max_train_steps
--resolution --quantize --run_name --no_caption --resume_from`.

Monitor with TensorBoard:

```bash
tensorboard --logdir outputs/<run_name>/tensorboard
```

---

## Multi-GPU workflow (dual T4)

```bash
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
  train.py --config configs/flux_dev_lora.yaml
```

or with the provided Kaggle config file:

```bash
accelerate launch --config_file accelerate_dualt4.yaml \
  train.py --config configs/flux_dev_lora.yaml
```

- Uses **DistributedDataParallel**: each T4 holds its own NF4 transformer + LoRA
  and processes half the batch; LoRA gradients are all-reduced each step.
- Effective batch size = `batch_size x gradient_accumulation x num_gpus`.
- Captioning + caching run on the main process, then sync.

---

## Inference workflow

```bash
# Flux Dev (quality)
python generate.py --base flux-dev \
  --lora outputs/<run>/lora.safetensors \
  --prompt "ohwx woman, luxury fashion editorial, elegant dress, photorealistic" \
  --num_images 4 --steps 30 --guidance 3.5 --seed 42

# Flux Schnell (fast, 4 steps)
python generate.py --base flux-schnell \
  --lora outputs/<run>/lora.safetensors \
  --prompt "ohwx woman in a cafe, instagram photo" --steps 4 --guidance 0
```

Defaults keep `--quantize nf4` and `--cpu_offload` on so a single T4 can run
inference. Use `--lora_scale` to tune adapter strength (0.7-1.1 typical).

---

## Recommended settings by dataset size

| Images | rank | alpha | epochs | grad_accum | LR     | Notes                                  |
|--------|------|-------|--------|-----------|--------|----------------------------------------|
| ~20    | 16   | 16    | 30     | 4         | 1e-4   | Higher epochs to compensate; watch overfit |
| ~50    | 32   | 32    | 20     | 8         | 1e-4   | **Sweet spot** for an influencer        |
| ~100   | 32-64| 32-64 | 12-16  | 8         | 8e-5   | Lower LR, more data = more steps anyway |

Target **~1500-3000 image-steps** total (images_seen = records x epochs). With
flip caching your record count is ~2x the image count.

---

## Overfitting prevention

Enabled by default and tunable in the `dataset:` config block:

- **Caption dropout** (`caption_dropout: 0.05`) - sometimes train on trigger-only
  so the subject is learned from pixels, improving prompt flexibility.
- **Caption shuffle / token dropout** - vary tag order/content (non-cached mode).
- **Horizontal flip** (`flip_horizontal: 0.5`) - cached as extra mirrored records.
- **Random crop** - augment framing within a bucket.
- **LoRA dropout** (`lora.dropout: 0.05`).

Watch the validation samples and `val/loss` curve; if faces start to "bake in"
backgrounds or lose flexibility, reduce epochs or raise caption dropout.

---

## Memory & speed benchmarks (estimates)

Measured/estimated on a **single NVIDIA T4 (16GB)**, Flux.1-dev, NF4 transformer,
1024x1024, `batch_size=1`, gradient checkpointing on, AdamW8bit. Numbers are
indicative - actual values vary with Kaggle's driver/library versions.

| Config             | Peak VRAM | Speed (T4) | 50 imgs x 20 ep (1 GPU) | (Dual T4) |
|--------------------|-----------|------------|--------------------------|-----------|
| 1024, **rank 16**  | ~10.5 GB  | ~3.2 s/it  | ~1.8 h                   | ~1.0 h    |
| 1024, **rank 32**  | ~11.0 GB  | ~3.4 s/it  | ~1.9 h                   | ~1.05 h   |
| 1024, **rank 64**  | ~11.8 GB  | ~3.8 s/it  | ~2.1 h                   | ~1.15 h   |

Notes:
- *it = one forward+backward at bs=1.* "50 imgs x 20 ep" assumes flip caching
  (~100 records) -> ~2000 forward/backward passes.
- **Dual T4** roughly halves wall-clock (DDP scales ~1.8x).
- VRAM is dominated by the NF4 base (~7GB) + checkpointed activations; LoRA rank
  changes the total only marginally.
- T5 is freed after caching, so it does not count toward training-phase VRAM.

### T4 performance tip
T4 (Turing) has **fp16 tensor cores but no native bf16**. The default config uses
`bf16` for numerical safety with Flux + NF4. If you want more speed and your run
is stable, switch to fp16 in the config:

```yaml
model:   { weight_dtype: fp16 }
training:{ mixed_precision: fp16 }
```

---

## Recommended configuration for maximum face consistency + photorealism

> **Flux.1-dev, rank 32 / alpha 32, 1024 res, LR 1e-4 cosine, AdamW8bit,
> NF4 quantization, ~40-50 well-captioned images, ~2000-2500 image-steps.**

Rationale:
- **Flux Dev > Schnell** for fidelity (Schnell is distilled; great for speed,
  weaker for fine identity detail). Train on Dev for the keeper LoRA.
- **Rank 32** captures identity + skin/texture detail without the overfitting and
  VRAM cost of rank 64. Rank 16 can lose fine facial detail; rank 64 rarely beats
  32 for a single subject and is slower.
- **alpha == rank** (scale 1.0) is a stable, well-understood starting point.
- **1024 resolution** is essential for photorealistic skin and eyes.
- **Caption dropout 0.05 + flip** keep the face flexible across poses/outfits.
- **Cosine schedule + 50 warmup steps** for smooth convergence.
- Inference: `guidance 3.5`, `steps 30`, `lora_scale 0.8-1.0`. Lower the scale
  slightly if the identity over-dominates the prompt.

---

## Extending to SDXL / SD 1.5 (future)

The architecture isolates backbone specifics in `src/models/`. To add SDXL:
1. Add `"sdxl"` to `ModelConfig.base_model` (and validation).
2. Implement an `SDXLModel` mirroring `FluxModel`'s interface
   (`load_*`, `encode_prompts`, `encode_images`, `compute_loss`, `save_lora`).
3. Add a model factory switch in the trainer.
No changes needed to the dataset, logging, checkpointing, or CLI layers.

---

## Troubleshooting

- **OOM on T4:** ensure `quantize: nf4`, `gradient_checkpointing: true`,
  `batch_size: 1`; reduce `resolution` to 768; set `cpu_offload: true`.
- **`Cannot access gated repo` for Flux.1-dev:** accept the license on HF and set
  `HF_TOKEN`. Or use `configs/flux_schnell_lora.yaml` (ungated).
- **bf16 slow on T4:** see the *T4 performance tip* (use fp16).
- **xformers fails to load:** set `training.enable_xformers: false`; the model
  falls back to PyTorch SDPA.
- **NaN loss with fp16:** keep `weight_dtype: bf16`/`mixed_precision: bf16`
  (LoRA params are already kept in fp32).
- **DDP error about "unused parameters" / gradient checkpointing on dual T4:**
  launch with `accelerate launch --multi_gpu --num_processes 2
  --dynamo_backend no` and, if it persists, add a
  `DistributedDataParallelKwargs(find_unused_parameters=True)` handler in
  `Trainer.__init__` (one-line change) - LoRA-on-all-blocks usually avoids this.

---

## License

Provided for research/educational use. Respect the licenses of Flux.1-dev/schnell
and any base models you download.
# train_lora_flux
