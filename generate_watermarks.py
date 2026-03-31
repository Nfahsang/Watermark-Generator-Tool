"""
Watermark Generator Tool
========================
Reads images from data/No Watermark/, applies randomly generated watermarks,
and outputs:
  - Watermarked images  →  data/Watermark/
  - Binary masks        →  data/Watermark_Mask/   (255 = watermark pixel)
  - Per-image metadata  →  data/metadata.json

Watermark styles:
  plain_text        — semi-transparent text
  outlined_text     — text with a contrasting stroke border
  background_text   — text on a semi-transparent bar
  logo (circle/box) — geometric stamp with centered text
  tiled             — repeating diagonal text across the full image

Usage:
    python generate_watermarks.py
    python generate_watermarks.py --input "data/No Watermark" --output "data/Watermark"
    python generate_watermarks.py --seed 42
"""

import json
import random
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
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

# Shorter texts that fit well inside logo shapes
LOGO_TEXTS = [
    "SAMPLE", "PROOF", "DRAFT", "PREVIEW",
    "© 2024", "© 2025", "© Studio", "VOID",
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


def get_region_brightness(img: Image.Image, x: int, y: int, w: int, h: int) -> float:
    """Return average luminance (0–255) of a region in an RGBA image."""
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img.width, x + w), min(img.height, y + h)
    if x2 <= x1 or y2 <= y1:
        return 128.0
    region = img.crop((x1, y1, x2, y2)).convert("L")
    pixels = list(region.getdata())
    return sum(pixels) / len(pixels)


def pick_contrasting_color(
    bg_brightness: float, rng: random.Random
) -> Tuple[int, int, int]:
    """
    Return a watermark color that contrasts with the background brightness.

    Light background  → dark text (black / dark gray)
    Dark background   → light text (white / light gray)
    Mid-tone          → whichever direction gives more contrast
    """
    if bg_brightness > 150:
        return rng.choice([(0, 0, 0), (30, 30, 30), (60, 60, 60)])
    elif bg_brightness < 105:
        return rng.choice([(255, 255, 255), (215, 215, 215), (190, 190, 190)])
    else:
        if bg_brightness >= 128:
            return rng.choice([(0, 0, 0), (30, 30, 30), (255, 255, 255)])
        else:
            return rng.choice([(255, 255, 255), (230, 230, 230), (0, 0, 0)])


# ---------------------------------------------------------------------------
# Placement helpers shared by all watermark styles
# ---------------------------------------------------------------------------

def _random_rotation(rng: random.Random) -> float:
    """Return a random rotation angle: flat, slight tilt, or diagonal."""
    mode = rng.choice(["flat", "slight", "diagonal"])
    if mode == "flat":
        return 0.0
    if mode == "slight":
        return rng.uniform(-15, 15)
    return rng.choice([rng.uniform(-45, -30), rng.uniform(30, 45)])


def _rotated_size(cw: int, ch: int, rotation: float) -> Tuple[int, int]:
    """Return the bounding-box dimensions of a (cw × ch) canvas after rotation."""
    if rotation == 0.0:
        return cw, ch
    dummy = Image.new("RGBA", (cw, ch))
    return dummy.rotate(rotation, expand=True, resample=Image.BICUBIC).size


def _compute_placement(
    img: Image.Image,
    canvas_w: int,
    canvas_h: int,
    rotation: float,
    rng: random.Random,
) -> Tuple[int, int, int, int]:
    """
    Choose a placement position so the rotated canvas fits entirely within the
    image. Returns (x, y, placed_w, placed_h).
    """
    rot_w, rot_h = _rotated_size(canvas_w, canvas_h, rotation)
    width, height = img.size
    min_dim = min(width, height)
    margin = int(min_dim * 0.02)

    safe_x_max = max(margin, width - rot_w - margin)
    safe_y_max = max(margin, height - rot_h - margin)

    pos = rng.choice([
        "bottom_right", "bottom_right",   # weighted: most common in photography
        "bottom_left",
        "top_right",
        "top_left",
        "center",
        "random",
    ])

    if pos == "bottom_right":
        x, y = width - rot_w - margin, height - rot_h - margin
    elif pos == "bottom_left":
        x, y = margin, height - rot_h - margin
    elif pos == "top_right":
        x, y = width - rot_w - margin, margin
    elif pos == "top_left":
        x, y = margin, margin
    elif pos == "center":
        x, y = (width - rot_w) // 2, (height - rot_h) // 2
    else:
        x = rng.randint(margin, safe_x_max)
        y = rng.randint(margin, safe_y_max)

    x = max(0, min(x, max(0, width - rot_w)))
    y = max(0, min(y, max(0, height - rot_h)))
    return x, y, rot_w, rot_h


def _build_layer(
    img: Image.Image,
    canvas: Image.Image,
    x: int,
    y: int,
    rotation: float,
) -> Image.Image:
    """Rotate canvas and paste at (x, y) onto a full-image transparent layer."""
    if rotation != 0.0:
        canvas = canvas.rotate(rotation, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    layer.paste(canvas, (x, y))
    return layer


def _finish(
    img: Image.Image,
    layer: Image.Image,
    meta: Dict[str, Any],
) -> Tuple[Image.Image, Image.Image, Dict]:
    """
    Composite watermark layer onto image, extract binary mask, return results.

    Returns:
        rgb_result  — final watermarked image (RGB)
        mask        — binary mask: 255 = watermark pixel, 0 = background (L mode)
        meta        — metadata dict
    """
    mask = layer.split()[3].point(lambda p: 255 if p > 20 else 0)
    result = Image.alpha_composite(img, layer).convert("RGB")
    return result, mask, meta


# ---------------------------------------------------------------------------
# Watermark styles
# ---------------------------------------------------------------------------

def apply_plain_text_watermark(
    image: Image.Image, rng: random.Random
) -> Tuple[Image.Image, Image.Image, Dict]:
    """Semi-transparent text watermark."""
    img = image.convert("RGBA")
    min_dim = min(img.width, img.height)

    text = rng.choice(WATERMARK_TEXTS)
    font_size = max(16, rng.randint(int(min_dim * 0.03), int(min_dim * 0.07)))
    font = load_font(font_size)
    opacity = rng.randint(170, 255)
    rotation = _random_rotation(rng)
    padding = max(4, int(font_size * 0.3))

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bb = probe.textbbox((0, 0), text, font=font)
    cw = bb[2] - bb[0] + padding * 2
    ch = bb[3] - bb[1] + padding * 2

    x, y, rw, rh = _compute_placement(img, cw, ch, rotation, rng)
    color = pick_contrasting_color(get_region_brightness(img, x, y, rw, rh), rng)

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((padding, padding), text, font=font, fill=(*color, opacity))
    layer = _build_layer(img, canvas, x, y, rotation)

    return _finish(img, layer, {
        "watermark_type": "text",
        "style": "plain",
        "bbox": [x, y, rw, rh],
        "opacity": opacity,
        "color": list(color),
        "rotation": round(rotation, 2),
        "text": text,
    })


def apply_outlined_text_watermark(
    image: Image.Image, rng: random.Random
) -> Tuple[Image.Image, Image.Image, Dict]:
    """Text watermark with a contrasting stroke outline for extra visibility."""
    img = image.convert("RGBA")
    min_dim = min(img.width, img.height)

    text = rng.choice(WATERMARK_TEXTS)
    font_size = max(16, rng.randint(int(min_dim * 0.03), int(min_dim * 0.07)))
    font = load_font(font_size)
    opacity = rng.randint(180, 255)
    rotation = _random_rotation(rng)
    stroke_w = max(1, font_size // 12)
    padding = max(4, stroke_w + int(font_size * 0.2))

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bb = probe.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    cw = bb[2] - bb[0] + padding * 2
    ch = bb[3] - bb[1] + padding * 2

    x, y, rw, rh = _compute_placement(img, cw, ch, rotation, rng)
    bg = get_region_brightness(img, x, y, rw, rh)

    # Fill and stroke are opposites of each other, both contrasting the background
    if bg > 128:
        fill_color, stroke_color = (255, 255, 255), (0, 0, 0)
    else:
        fill_color, stroke_color = (0, 0, 0), (255, 255, 255)

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text(
        (padding, padding), text, font=font,
        fill=(*fill_color, opacity),
        stroke_width=stroke_w,
        stroke_fill=(*stroke_color, opacity),
    )
    layer = _build_layer(img, canvas, x, y, rotation)

    return _finish(img, layer, {
        "watermark_type": "text",
        "style": "outlined",
        "bbox": [x, y, rw, rh],
        "opacity": opacity,
        "color": list(fill_color),
        "stroke_color": list(stroke_color),
        "rotation": round(rotation, 2),
        "text": text,
    })


def apply_background_text_watermark(
    image: Image.Image, rng: random.Random
) -> Tuple[Image.Image, Image.Image, Dict]:
    """Text on a semi-transparent filled background bar."""
    img = image.convert("RGBA")
    min_dim = min(img.width, img.height)

    text = rng.choice(WATERMARK_TEXTS)
    font_size = max(16, rng.randint(int(min_dim * 0.03), int(min_dim * 0.07)))
    font = load_font(font_size)
    text_opacity = rng.randint(200, 255)
    bar_opacity = rng.randint(140, 210)
    rotation = _random_rotation(rng)
    h_pad = max(6, int(font_size * 0.5))
    v_pad = max(4, int(font_size * 0.3))

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bb = probe.textbbox((0, 0), text, font=font)
    cw = bb[2] - bb[0] + h_pad * 2
    ch = bb[3] - bb[1] + v_pad * 2

    x, y, rw, rh = _compute_placement(img, cw, ch, rotation, rng)
    bg = get_region_brightness(img, x, y, rw, rh)

    if bg > 128:
        bar_color, text_color = (20, 20, 20), (255, 255, 255)
    else:
        bar_color, text_color = (235, 235, 235), (0, 0, 0)

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (cw - 1, ch - 1)], fill=(*bar_color, bar_opacity))
    draw.text((h_pad, v_pad), text, font=font, fill=(*text_color, text_opacity))
    layer = _build_layer(img, canvas, x, y, rotation)

    return _finish(img, layer, {
        "watermark_type": "text",
        "style": "background_bar",
        "bbox": [x, y, rw, rh],
        "opacity": text_opacity,
        "color": list(text_color),
        "bar_color": list(bar_color),
        "rotation": round(rotation, 2),
        "text": text,
    })


def apply_logo_watermark(
    image: Image.Image, rng: random.Random
) -> Tuple[Image.Image, Image.Image, Dict]:
    """
    Geometric logo-style stamp: either a circle or box outline with centered text.
    Simulates company logo / official stamp watermarks.
    """
    img = image.convert("RGBA")
    min_dim = min(img.width, img.height)

    text = rng.choice(LOGO_TEXTS)
    logo_size = rng.randint(int(min_dim * 0.10), int(min_dim * 0.20))
    font_size = max(12, int(logo_size * 0.28))
    font = load_font(font_size)
    opacity = rng.randint(180, 255)
    rotation = _random_rotation(rng)
    style = rng.choice(["circle_stamp", "box_stamp"])
    stroke_w = max(2, logo_size // 25)

    cw = ch = logo_size
    x, y, rw, rh = _compute_placement(img, cw, ch, rotation, rng)
    color = pick_contrasting_color(get_region_brightness(img, x, y, rw, rh), rng)

    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Measure text to center it inside the shape
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx, ty = (cw - tw) // 2, (ch - th) // 2

    if style == "circle_stamp":
        inset = stroke_w
        draw.ellipse(
            [(inset, inset), (cw - inset - 1, ch - inset - 1)],
            outline=(*color, opacity),
            width=stroke_w,
        )
    else:  # box_stamp: double-border rectangle
        draw.rectangle(
            [(stroke_w, stroke_w), (cw - stroke_w - 1, ch - stroke_w - 1)],
            outline=(*color, opacity),
            width=stroke_w,
        )
        inset2 = stroke_w * 3
        if inset2 < cw // 2 and inset2 < ch // 2:
            draw.rectangle(
                [(inset2, inset2), (cw - inset2 - 1, ch - inset2 - 1)],
                outline=(*color, opacity),
                width=max(1, stroke_w // 2),
            )

    draw.text((tx, ty), text, font=font, fill=(*color, opacity))
    layer = _build_layer(img, canvas, x, y, rotation)

    return _finish(img, layer, {
        "watermark_type": "logo",
        "style": style,
        "bbox": [x, y, rw, rh],
        "opacity": opacity,
        "color": list(color),
        "rotation": round(rotation, 2),
        "text": text,
    })


def apply_tiled_watermark(
    image: Image.Image, rng: random.Random
) -> Tuple[Image.Image, Image.Image, Dict]:
    """Repeating tiled text watermark across the entire image."""
    img = image.convert("RGBA")
    width, height = img.size
    min_dim = min(width, height)

    text = rng.choice(WATERMARK_TEXTS)
    font_size = max(14, rng.randint(int(min_dim * 0.025), int(min_dim * 0.05)))
    font = load_font(font_size)
    color = pick_contrasting_color(
        get_region_brightness(img, 0, 0, width, height), rng
    )
    opacity = rng.randint(90, 160)
    rotation = rng.choice([30, 45, -30, -45])

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    step_x = tw + int(min_dim * 0.08)
    step_y = th + int(min_dim * 0.08)

    for row_y in range(-step_y, height + step_y, step_y):
        offset = (tw // 2) if ((row_y // step_y) % 2 == 0) else 0
        for row_x in range(-step_x + offset, width + step_x, step_x):
            draw.text((row_x, row_y), text, font=font, fill=(*color, opacity))

    layer = layer.rotate(rotation, resample=Image.BICUBIC, expand=False)

    return _finish(img, layer, {
        "watermark_type": "tiled",
        "style": "tiled",
        "bbox": [0, 0, width, height],
        "opacity": opacity,
        "color": list(color),
        "rotation": rotation,
        "text": text,
    })


# ---------------------------------------------------------------------------
# Processing pipeline
# ---------------------------------------------------------------------------

def process_image(
    src_path: Path,
    dst_path: Path,
    mask_path: Path,
    rng: random.Random,
) -> Optional[Dict]:
    """Load an image, apply a random watermark, save result + mask, return metadata."""
    with Image.open(src_path) as img:
        roll = rng.random()
        if roll < 0.15:
            result, mask, meta = apply_tiled_watermark(img, rng)
        elif roll < 0.30:
            result, mask, meta = apply_logo_watermark(img, rng)
        elif roll < 0.50:
            result, mask, meta = apply_background_text_watermark(img, rng)
        elif roll < 0.70:
            result, mask, meta = apply_outlined_text_watermark(img, rng)
        else:
            result, mask, meta = apply_plain_text_watermark(img, rng)

    meta["filename"] = src_path.name
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(dst_path, quality=95)
    mask.save(mask_path)  # saved as PNG (lossless binary)
    return meta


def generate_watermarks(
    input_dir: Path,
    output_dir: Path,
    mask_dir: Path,
    seed: Optional[int],
    overwrite: bool,
) -> None:
    """Process all images in input_dir and write watermarks, masks, and metadata."""
    rng = random.Random(seed)

    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    image_files = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in supported])

    if not image_files:
        print(f"No supported images found in: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    total = len(image_files)
    skipped = processed = 0
    new_meta = []

    for i, src in enumerate(image_files, 1):
        dst = output_dir / src.name
        mask_dst = mask_dir / (src.stem + ".png")

        if dst.exists() and not overwrite:
            skipped += 1
            print(f"  [{i}/{total}] Skipping (exists): {src.name}")
            continue

        print(f"  [{i}/{total}] Processing: {src.name}")
        try:
            meta = process_image(src, dst, mask_dst, rng)
            if meta:
                new_meta.append(meta)
            processed += 1
        except Exception as e:
            print(f"    ERROR: {e}")

    # Merge with any existing metadata (e.g. from a previous partial run)
    meta_path = output_dir.parent / "metadata.json"
    existing_meta = []
    if meta_path.exists() and not overwrite:
        with open(meta_path, "r") as f:
            existing_meta = json.load(f)
    with open(meta_path, "w") as f:
        json.dump(existing_meta + new_meta, f, indent=2)

    print(f"\nDone. Processed: {processed}  Skipped: {skipped}  Total: {total}")
    print(f"Watermarks : {output_dir}")
    print(f"Masks      : {mask_dir}")
    print(f"Metadata   : {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate watermarked images + binary masks for ML training."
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
        "--mask-output",
        type=Path,
        default=Path("data/Watermark_Mask"),
        help='Output directory for binary masks (default: "data/Watermark_Mask")',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible generation (default: random)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files (default: skip existing)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input directory not found: {args.input}")
        raise SystemExit(1)

    print(f"Input     : {args.input}")
    print(f"Output    : {args.output}")
    print(f"Masks     : {args.mask_output}")
    print(f"Seed      : {args.seed if args.seed is not None else 'random'}")
    print()

    generate_watermarks(args.input, args.output, args.mask_output, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
