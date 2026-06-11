# Datasets

Place your training images in a subfolder here, e.g. `datasets/influencer/`.

```
datasets/
└── influencer/
    ├── 001.jpg
    ├── 001.txt        # optional caption (auto-generated if missing)
    ├── 002.png
    ├── 002.txt
    └── ...
```

## Rules

- **Supported formats:** `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
- **Captions** are plain `.txt` files with the *same base name* as the image.
  If a caption is missing and `captioning.enabled: true`, Florence-2 generates one.
- **Do NOT** put the trigger word in the `.txt` files. It is prepended
  automatically at train time (`dataset.trigger_word`), so the same captions can
  be reused with different trigger words.

## Recommended dataset for an AI influencer (40-50 images)

| Category            | Count | Notes                                            |
|---------------------|-------|--------------------------------------------------|
| Close-up face       | 10-12 | Sharp, well-lit, varied expressions              |
| Half / upper body   | 12-15 | Different outfits + backgrounds                  |
| Full body           | 8-10  | Various poses                                    |
| Different lighting  | 5-8   | Indoor, outdoor, golden hour, studio             |
| Different angles    | 5-8   | Front, 3/4, profile                              |

Keep the **face consistent** across all images - this is the single biggest
driver of LoRA quality. Avoid heavy filters, sunglasses, or occlusions.

Image content is git-ignored; only this README is tracked.
