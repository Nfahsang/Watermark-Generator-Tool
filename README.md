# Watermark Generator Tool

Python tool that generates a paired dataset of watermarked/clean images for training a watermark-removal ML model.

## How it works

1. **Input** — clean photos in `data/No Watermark/`
2. **Output** — watermarked copies in `data/Watermark/` with identical filenames
3. Each image gets a randomly configured watermark (text, position, opacity, size, color, rotation) to maximise dataset variety

## Watermark types generated

- **Single text watermark** (~80%) — placed in corners, center, or random position with slight or diagonal rotation
- **Tiled watermark** (~20%) — repeating diagonal pattern across the whole image

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Generate watermarks

```bash
# Default paths: data/No Watermark → data/Watermark
python generate_watermarks.py

# Custom paths
python generate_watermarks.py --input "data/No Watermark" --output "data/Watermark"

# Reproducible run (fixed seed)
python generate_watermarks.py --seed 42

# Re-run and overwrite existing output files
python generate_watermarks.py --overwrite
```

### Split into train / validate sets

After generating watermarks, create an 80/20 train-validate split:

```bash
python split_dataset.py
```

This copies images into:

```
data/
  train/
    no_watermark/
    watermark/
  validate/
    no_watermark/
    watermark/
```

Options:

```bash
python split_dataset.py --val-ratio 0.15 --seed 42
```

## Data directory layout

```
data/
  No Watermark/    ← original clean images (not pushed to GitHub)
  Watermark/       ← generated watermarked images (not pushed to GitHub)
  train/           ← training split (created by split_dataset.py)
  validate/        ← validation split (created by split_dataset.py)
```

> The entire `data/` directory is excluded from Git via `.gitignore`.

## Dependencies

- [Pillow](https://python-pillow.org/) — image processing
