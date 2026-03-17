"""
Dataset Splitter
================
Splits paired image data into train and validation sets.

Reads from:
    data/No Watermark/   (clean images)
    data/Watermark/      (watermarked images)

Outputs to:
    data/train/no_watermark/
    data/train/watermark/
    data/validate/no_watermark/
    data/validate/watermark/

Files are COPIED (not moved), so originals are preserved.

Usage:
    python split_dataset.py
    python split_dataset.py --val-ratio 0.15 --seed 42
"""

import argparse
import random
import shutil
from pathlib import Path
from typing import Optional


def split_dataset(
    no_wm_dir: Path,
    wm_dir: Path,
    output_dir: Path,
    val_ratio: float,
    seed: Optional[int],
) -> None:
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

    # Collect filenames present in BOTH directories
    no_wm_files = {p.name for p in no_wm_dir.iterdir() if p.suffix.lower() in supported}
    wm_files = {p.name for p in wm_dir.iterdir() if p.suffix.lower() in supported}
    paired = sorted(no_wm_files & wm_files)

    if not paired:
        print("Error: No paired images found (same filename in both directories).")
        raise SystemExit(1)

    rng = random.Random(seed)
    rng.shuffle(paired)

    val_count = max(1, int(len(paired) * val_ratio))
    val_files = set(paired[:val_count])
    train_files = set(paired[val_count:])

    # Create output directories
    train_no_wm = output_dir / "train" / "no_watermark"
    train_wm   = output_dir / "train" / "watermark"
    val_no_wm  = output_dir / "validate" / "no_watermark"
    val_wm     = output_dir / "validate" / "watermark"

    for d in [train_no_wm, train_wm, val_no_wm, val_wm]:
        d.mkdir(parents=True, exist_ok=True)

    def copy_split(files: set, no_wm_dst: Path, wm_dst: Path, label: str) -> None:
        for name in sorted(files):
            shutil.copy2(no_wm_dir / name, no_wm_dst / name)
            shutil.copy2(wm_dir / name, wm_dst / name)
        print(f"  {label:10s}: {len(files)} images")

    print(f"Total paired images : {len(paired)}")
    print(f"Validation ratio    : {val_ratio:.0%}")
    print()
    copy_split(train_files, train_no_wm, train_wm,   "train")
    copy_split(val_files,   val_no_wm,   val_wm,     "validate")
    print()
    print(f"Output directory: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split paired watermark dataset into train/validate sets."
    )
    parser.add_argument(
        "--no-watermark-dir",
        type=Path,
        default=Path("data/No Watermark"),
        help='Clean images directory (default: "data/No Watermark")',
    )
    parser.add_argument(
        "--watermark-dir",
        type=Path,
        default=Path("data/Watermark"),
        help='Watermarked images directory (default: "data/Watermark")',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Root output directory for train/validate splits (default: data/)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Fraction of images to use for validation (default: 0.20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42)",
    )
    args = parser.parse_args()

    for d in [args.no_watermark_dir, args.watermark_dir]:
        if not d.exists():
            print(f"Error: Directory not found: {d}")
            raise SystemExit(1)

    split_dataset(
        args.no_watermark_dir,
        args.watermark_dir,
        args.output_dir,
        args.val_ratio,
        args.seed,
    )


if __name__ == "__main__":
    main()
