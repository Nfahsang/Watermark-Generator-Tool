"""
Watermark Generator Tool
========================
Reads images from data/No Watermark/, applies randomly generated watermarks,
and outputs paired images to data/Watermark/ with identical filenames.

Designed to produce diverse training data for a watermark removal ML model.

Usage:
    python generate_watermarks.py
    python generate_watermarks.py --input "data/No Watermark" --output "data/Watermark"
    python generate_watermarks.py --seed 42
"""

import os
import random
import argparse
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageFont


# --- Watermark text pool ---
WATERMARK_TEXTS = [
    "© Photography",
    "© Photographer",
    "SAMPLE",
    "PROOF",
    "© 2024",
    "© 2025",
    "All Rights Reserved",
    "Not For Distribution",
    "PREVIEW",
    "Watermark",
    "© Studio",
    "Lightroom Export",
    "Do Not Copy",
    "© NcK Photography",
    "nckphotography.com",
    "photo-studio.com",
    "DRAFT",
    "© Copyrighted",
]

# Windows system fonts to try (in order of preference)
FONT_CANDIDATES = [
    "arial.ttf",
    "arialbd.ttf",
    "calibri.ttf",
    "calibrib.ttf",
    "trebuc.ttf",
    "verdana.ttf",
    "tahoma.ttf",
    "georgia.ttf",
]

WINDOWS_FONT_DIR = Path("C:/Windows/Fonts")


def load_font(size: int):
    """Load a system font at the given size, falling back to default."""
    for name in FONT_CANDIDATES:
        path = WINDOWS_FONT_DIR / name
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return ImageFont.load_default()


def apply_text_watermark(image: Image.Image, rng: random.Random) -> Image.Image:
    """
    Apply a single randomly configured text watermark to a copy of the image.

    Randomises: text, position, opacity, font size, color, and rotation.
    """
    img = image.convert("RGBA")
    width, height = img.size

    # -- Randomise watermark parameters --
    text = rng.choice(WATERMARK_TEXTS)

    # Font size: 1.5% – 6% of the shorter image dimension
    min_dim = min(width, height)
    font_size = rng.randint(int(min_dim * 0.015), int(min_dim * 0.06))
    font_size = max(font_size, 12)

    font = load_font(font_size)

    # Color: white, black, or light gray (common real-world watermark colors)
    base_color = rng.choice([
        (255, 255, 255),  # white
        (0,   0,   0),    # black
        (200, 200, 200),  # light gray
        (180, 180, 180),  # medium gray
    ])

    # Opacity: 30% – 80% (semi-transparent, realistic)
    opacity = rng.randint(80, 200)  # out of 255

    # Rotation: mostly slight tilts, occasionally diagonal
    rotation_mode = rng.choice(["flat", "slight", "diagonal"])
    if rotation_mode == "flat":
        rotation = 0
    elif rotation_mode == "slight":
        rotation = rng.uniform(-15, 15)
    else:
        rotation = rng.choice([rng.uniform(-45, -30), rng.uniform(30, 45)])

    # -- Create the watermark layer --
    watermark_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(watermark_layer)

    # Measure text dimensions
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Position: weighted toward corners and center
    position_mode = rng.choice([
        "bottom_right", "bottom_right",  # most common in real photography
        "bottom_left",
        "top_right",
        "top_left",
        "center",
        "random",
    ])
    margin = int(min_dim * 0.03)

    if position_mode == "bottom_right":
        x = width - text_w - margin
        y = height - text_h - margin
    elif position_mode == "bottom_left":
        x = margin
        y = height - text_h - margin
    elif position_mode == "top_right":
        x = width - text_w - margin
        y = margin
    elif position_mode == "top_left":
        x = margin
        y = margin
    elif position_mode == "center":
        x = (width - text_w) // 2
        y = (height - text_h) // 2
    else:  # random
        x = rng.randint(margin, max(margin + 1, width - text_w - margin))
        y = rng.randint(margin, max(margin + 1, height - text_h - margin))

    # Draw text onto the watermark layer
    color_with_alpha = (*base_color, opacity)
    draw.text((x, y), text, font=font, fill=color_with_alpha)

    # Rotate the watermark layer if needed
    if rotation != 0:
        watermark_layer = watermark_layer.rotate(rotation, resample=Image.BICUBIC, expand=False)

    # Composite onto the image
    result = Image.alpha_composite(img, watermark_layer)
    return result.convert("RGB")


def apply_tiled_watermark(image: Image.Image, rng: random.Random) -> Image.Image:
    """
    Apply a repeating tiled text watermark across the entire image.
    Used ~20% of the time for variety.
    """
    img = image.convert("RGBA")
    width, height = img.size

    text = rng.choice(WATERMARK_TEXTS)
    min_dim = min(width, height)
    font_size = rng.randint(int(min_dim * 0.025), int(min_dim * 0.05))
    font_size = max(font_size, 14)

    font = load_font(font_size)
    base_color = rng.choice([(255, 255, 255), (200, 200, 200)])
    opacity = rng.randint(40, 100)
    rotation = rng.choice([30, 45, -30, -45])

    watermark_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(watermark_layer)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    step_x = text_w + int(min_dim * 0.08)
    step_y = text_h + int(min_dim * 0.08)

    color_with_alpha = (*base_color, opacity)

    for row_y in range(-step_y, height + step_y, step_y):
        offset = (text_w // 2) if ((row_y // step_y) % 2 == 0) else 0
        for row_x in range(-step_x + offset, width + step_x, step_x):
            draw.text((row_x, row_y), text, font=font, fill=color_with_alpha)

    watermark_layer = watermark_layer.rotate(rotation, resample=Image.BICUBIC, expand=False)
    result = Image.alpha_composite(img, watermark_layer)
    return result.convert("RGB")


def process_image(src_path: Path, dst_path: Path, rng: random.Random) -> None:
    """Load an image, apply a random watermark, and save to dst_path."""
    with Image.open(src_path) as img:
        # ~20% chance of tiled watermark, 80% single watermark
        if rng.random() < 0.20:
            result = apply_tiled_watermark(img, rng)
        else:
            result = apply_text_watermark(img, rng)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(dst_path, quality=95)


def generate_watermarks(input_dir: Path, output_dir: Path, seed: Optional[int], overwrite: bool) -> None:
    """Process all images in input_dir and write watermarked versions to output_dir."""
    rng = random.Random(seed)

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    image_files = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in supported])

    if not image_files:
        print(f"No supported images found in: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(image_files)
    skipped = 0
    processed = 0

    for i, src in enumerate(image_files, 1):
        dst = output_dir / src.name
        if dst.exists() and not overwrite:
            skipped += 1
            print(f"  [{i}/{total}] Skipping (exists): {src.name}")
            continue

        print(f"  [{i}/{total}] Processing: {src.name}")
        try:
            process_image(src, dst, rng)
            processed += 1
        except Exception as e:
            print(f"    ERROR: {e}")

    print(f"\nDone. Processed: {processed}  Skipped: {skipped}  Total: {total}")
    print(f"Output directory: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate watermarked versions of images for ML training data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/No Watermark"),
        help='Input directory of clean images (default: "data/No Watermark")',
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/Watermark"),
        help='Output directory for watermarked images (default: "data/Watermark")',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible watermark generation (default: random)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip existing)",
    )
    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output

    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        raise SystemExit(1)

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Seed:   {args.seed if args.seed is not None else 'random'}")
    print()

    generate_watermarks(input_dir, output_dir, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
