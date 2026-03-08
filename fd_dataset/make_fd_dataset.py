"""Create 3-channel Frame-Difference datasets for YOLO training.

Follows Peng et al. "A Simple Detector with Frame Dynamics is a Strong
Tracker" (CVPRW 2025), Equation 1:

    x_fd = cat(x_t,  x_t - x_{t-1},  x_t - x_{t-2})

Signed diffs are shifted by +128 so zero-diff maps to mid-gray (128).
NO percentile clipping, NO rescaling, NO normalization.

Recipes
-------
fd3_signed       : Paper Eq.1 — cat(x_t, x_t-x_{t-1}+128, x_t-x_{t-2}+128)
fd5_short_long   : CH0=x_t, CH1=avg(|t-t-1|,|t-t+1|), CH2=avg(|t-t-2|,|t-t+2|)
fd5_weighted     : CH0=x_t, CH1=0.7|t-t-1|+0.3|t-t-2|, CH2=0.7|t-t+1|+0.3|t-t+2|
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


RECIPES = ("fd3_signed", "fd5_short_long", "fd5_weighted")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create 3-ch FD dataset for YOLO.")
    p.add_argument("--data-root", required=True,
                    help="Original dataset root (contains images/ and labels/).")
    p.add_argument("--output-root", required=True,
                    help="Output root for generated dataset.")
    p.add_argument("--recipe", choices=RECIPES, required=True,
                    help="FD recipe to use.")
    p.add_argument("--target", default="thermal",
                    help="Subfolder under each sequence (default: thermal).")
    p.add_argument("--splits", nargs="*", default=["train", "val"],
                    help="Splits to process (default: train val).")
    p.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing output files.")
    p.add_argument("--link-labels", action="store_true",
                    help="Symlink labels/ from source into output.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def list_sequences(data_root: Path, split: str) -> list[str]:
    seq_root = data_root / "images" / split
    if not seq_root.is_dir():
        return []
    return sorted(d.name for d in seq_root.iterdir() if d.is_dir())


def list_frames(seq_dir: Path) -> list[Path]:
    imgs = [p for p in seq_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]

    def _key(p: Path):
        try:
            return int(p.stem)
        except ValueError:
            return p.stem

    return sorted(imgs, key=_key)


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.uint8)


def save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


# ---------------------------------------------------------------------------
# Diff primitives — NO postprocessing
# ---------------------------------------------------------------------------

def signed_diff_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) + 128, clamped to [0, 255].  128 = no change."""
    return np.clip(a.astype(np.int16) - b.astype(np.int16) + 128,
                   0, 255).astype(np.uint8)


def absdiff_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b|, naturally in [0, 255]."""
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).astype(np.uint8)


def avg_absdiff_u8(a1: np.ndarray, b1: np.ndarray,
                   a2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """(|a1-b1| + |a2-b2|) / 2, stays in [0, 255]."""
    d1 = np.abs(a1.astype(np.int16) - b1.astype(np.int16))
    d2 = np.abs(a2.astype(np.int16) - b2.astype(np.int16))
    return ((d1 + d2) // 2).astype(np.uint8)


def weighted_absdiff_u8(a1: np.ndarray, b1: np.ndarray,
                        a2: np.ndarray, b2: np.ndarray,
                        w1: float = 0.7, w2: float = 0.3) -> np.ndarray:
    """w1*|a1-b1| + w2*|a2-b2|, w1+w2=1.0, stays in [0, 255]."""
    d1 = np.abs(a1.astype(np.int16) - b1.astype(np.int16)).astype(np.float32)
    d2 = np.abs(a2.astype(np.int16) - b2.astype(np.int16)).astype(np.float32)
    return np.clip(w1 * d1 + w2 * d2, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Build 3-channel images for a whole sequence
# ---------------------------------------------------------------------------

def build_sequence(frames: list[np.ndarray], recipe: str) -> list[np.ndarray]:
    n = len(frames)
    outputs: list[np.ndarray] = []

    for i in range(n):
        t   = frames[i]
        tm1 = frames[i - 1] if i >= 1 else frames[0]
        tm2 = frames[i - 2] if i >= 2 else tm1
        tp1 = frames[i + 1] if i + 1 < n else frames[-1]
        tp2 = frames[i + 2] if i + 2 < n else tp1

        if recipe == "fd3_signed":
            # Paper Eq.1: cat(x_t, x_t - x_{t-1}, x_t - x_{t-2})
            # Signed diffs shifted +128 for uint8 storage
            ch0 = t
            ch1 = signed_diff_u8(t, tm1)
            ch2 = signed_diff_u8(t, tm2)

        elif recipe == "fd5_short_long":
            # 5-frame symmetric absolute diffs
            # CH1: avg(|t-t-1|, |t-t+1|)  short-range
            # CH2: avg(|t-t-2|, |t-t+2|)  long-range
            ch0 = t
            ch1 = avg_absdiff_u8(t, tm1, t, tp1)
            ch2 = avg_absdiff_u8(t, tm2, t, tp2)

        elif recipe == "fd5_weighted":
            # 5-frame weighted absolute diffs
            # CH1: 0.7*|t-t-1| + 0.3*|t-t-2|  past motion
            # CH2: 0.7*|t-t+1| + 0.3*|t-t+2|  future motion
            ch0 = t
            ch1 = weighted_absdiff_u8(t, tm1, t, tm2)
            ch2 = weighted_absdiff_u8(t, tp1, t, tp2)

        else:
            raise ValueError(f"Unknown recipe: {recipe}")

        outputs.append(np.stack([ch0, ch1, ch2], axis=-1))

    return outputs


# ---------------------------------------------------------------------------
# Symlink helpers
# ---------------------------------------------------------------------------

def symlink_dir(src: Path, dst: Path) -> None:
    if not src.exists() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=True)


# ---------------------------------------------------------------------------
# Process one sequence
# ---------------------------------------------------------------------------

def process_sequence(
    data_root: Path,
    output_root: Path,
    split: str,
    seq: str,
    target: str,
    recipe: str,
    overwrite: bool,
    link_labels: bool,
) -> int:
    src_dir = data_root / "images" / split / seq / target
    if not src_dir.is_dir():
        src_dir = data_root / "images" / split / seq

    frame_paths = list_frames(src_dir)
    if not frame_paths:
        raise RuntimeError(f"No frames in {src_dir}")

    gray = [read_gray(p) for p in frame_paths]
    rgb_stack = build_sequence(gray, recipe)

    out_dir = output_root / "images" / split / seq / target
    written = 0
    for fp, rgb in zip(frame_paths, rgb_stack):
        out_path = out_dir / fp.name
        if out_path.exists() and not overwrite:
            continue
        save_rgb(out_path, rgb)
        written += 1

    # symlink annotations & labels
    symlink_dir(
        data_root / "annotations" / split / seq / target,
        output_root / "annotations" / split / seq / target,
    )
    if link_labels:
        symlink_dir(
            data_root / "labels" / split / seq / target,
            output_root / "labels" / split / seq / target,
        )

    return written


# ---------------------------------------------------------------------------
# YAML writer
# ---------------------------------------------------------------------------

def write_yaml(path: Path, output_root: Path) -> None:
    path.write_text(
        f"path: {output_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: person\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    output_root = Path(args.output_root).resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(f"Invalid --data-root: {data_root}")

    total = 0
    for split in args.splits:
        for seq in list_sequences(data_root, split):
            n = process_sequence(
                data_root=data_root,
                output_root=output_root,
                split=split,
                seq=seq,
                target=args.target,
                recipe=args.recipe,
                overwrite=args.overwrite,
                link_labels=args.link_labels,
            )
            total += n
            print(f"  {split}/{seq}: {n} images")

    if "train" in args.splits and "val" in args.splits:
        write_yaml(output_root / "fd.yaml", output_root)

    print(f"\nDone: {total} images written to {output_root} (recipe={args.recipe})")


if __name__ == "__main__":
    main()
