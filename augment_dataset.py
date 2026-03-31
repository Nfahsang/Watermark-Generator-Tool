"""
Dataset Augmenter
=================
Expands the training set by generating augmented copies of each pair.
Only augments the TRAIN split (never validation — val must stay clean).

Three augmentations are applied to every pair:
  _flip   — horizontal flip
  _crop   — random 80–98% crop resized back to original dimensions
  _jpeg   — JPEG re-compression at quality 70–90 (simulates real-world artifacts)

Each augmentation is applied identically to the watermarked image, the clean
image, and the mask (when present), so the pairing is preserved exactly.

Inputs  (data/train/):
    no_watermark/       clean images
    watermark/          watermarked images
    watermark_mask/     binary masks (optional)

Outputs: augmented pairs written into the same train subdirectories.

Usage:
    python augment_dataset.py
    python augment_dataset.py --train-dir data/train --seed 42
    python augment_dataset.py --overwrite
"""

import io
import random
import argparse
from pathlib import Path
from typing import Optional
from PIL import Image


SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
AUG_TAGS = ("_flip", "_crop", "_jpeg")


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Re-compress an image through JPEG at the given quality level."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def _augment_triple(
    no_wm: Image.Image,
    wm: Image.Image,
    mask: Optional[Image.Image],
    rng: random.Random,
):
    """
    Yield (tag, no_wm_aug, wm_aug, mask_aug) for each augmentation.
    All three images receive exactly the same spatial transform.
    """
    orig_size = no_wm.size

    # --- 1. Horizontal flip ---
    yield (
        "_flip",
        no_wm.transpose(Image.FLIP_LEFT_RIGHT),
        wm.transpose(Image.FLIP_LEFT_RIGHT),
        mask.transpose(Image.FLIP_LEFT_RIGHT) if mask else None,
    )

    # --- 2. Random crop + resize ---
    w, h = orig_size
    scale = rng.uniform(0.80, 0.98)
    crop_w, crop_h = int(w * scale), int(h * scale)
    left = rng.randint(0, w - crop_w)
    top = rng.randint(0, h - crop_h)
    box = (left, top, left + crop_w, top + crop_h)
    yield (
        "_crop",
        no_wm.crop(box).resize(orig_size, Image.LANCZOS),
        wm.crop(box).resize(orig_size, Image.LANCZOS),
        mask.crop(box).resize(orig_size, Image.NEAREST) if mask else None,
    )

    # --- 3. JPEG re-compression ---
    quality = rng.randint(70, 90)
    yield (
        "_jpeg",
        _jpeg_roundtrip(no_wm, quality),
        _jpeg_roundtrip(wm, quality),
        mask,  # mask is a binary PNG — not JPEG-compressed
    )


def augment_dataset(
    train_dir: Path,
    seed: Optional[int],
    overwrite: bool,
) -> None:
    no_wm_dir = train_dir / "no_watermark"
    wm_dir    = train_dir / "watermark"
    mask_dir  = train_dir / "watermark_mask"
    has_masks = mask_dir.exists()

    if not no_wm_dir.exists() or not wm_dir.exists():
        print(f"Error: Expected subdirectories not found in {train_dir}")
        raise SystemExit(1)

    # Collect source files, excluding any previously generated augmentations
    source_files = sorted(
        p.name for p in no_wm_dir.iterdir()
        if p.suffix.lower() in SUPPORTED
        and not any(p.stem.endswith(tag) for tag in AUG_TAGS)
    )

    if not source_files:
        print(f"No source images found in {no_wm_dir}")
        return

    rng = random.Random(seed)
    total = len(source_files)
    added = skipped = errors = 0

    print(f"Source pairs : {total}")
    print(f"Masks        : {'yes' if has_masks else 'not found — skipped'}")
    print(f"Augmentations: {len(AUG_TAGS)} per pair  ({', '.join(AUG_TAGS)})")
    print()

    for i, name in enumerate(source_files, 1):
        stem = Path(name).stem
        ext  = Path(name).suffix

        try:
            no_wm_img = Image.open(no_wm_dir / name).convert("RGB")
            wm_img    = Image.open(wm_dir    / name).convert("RGB")
            mask_img  = (
                Image.open(mask_dir / (stem + ".png")).convert("L")
                if has_masks else None
            )
        except Exception as e:
            print(f"  [{i}/{total}] LOAD ERROR {name}: {e}")
            errors += 1
            continue

        for tag, aug_no_wm, aug_wm, aug_mask in _augment_triple(no_wm_img, wm_img, mask_img, rng):
            aug_name = f"{stem}{tag}{ext}"
            dst_no_wm = no_wm_dir / aug_name
            dst_wm    = wm_dir    / aug_name

            if dst_no_wm.exists() and not overwrite:
                skipped += 1
                continue

            aug_no_wm.save(dst_no_wm, quality=95)
            aug_wm.save(dst_wm, quality=95)

            if has_masks and aug_mask is not None:
                aug_mask.save(mask_dir / f"{stem}{tag}.png")

            added += 1

        if i % 500 == 0:
            print(f"  [{i}/{total}] processed...")

    print(f"\nDone.")
    print(f"  Added   : {added} augmented pairs")
    print(f"  Skipped : {skipped} (already exist)")
    print(f"  Errors  : {errors}")
    print(f"  Train directory: {train_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Augment training pairs with flips, crops, and JPEG compression."
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/train"),
        help='Training split directory (default: "data/train")',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentations (default: 42)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing augmented files (default: skip existing)",
    )
    args = parser.parse_args()

    if not args.train_dir.exists():
        print(f"Error: Train directory not found: {args.train_dir}")
        raise SystemExit(1)

    print(f"Train dir : {args.train_dir}")
    print(f"Seed      : {args.seed}")
    print()

    augment_dataset(args.train_dir, args.seed, args.overwrite)


if __name__ == "__main__":
    main()
