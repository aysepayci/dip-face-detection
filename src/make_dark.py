"""Make a darker copy of an image to rehearse the live demo with a "low-light" test image.

This is only a practice tool (NOT part of the experiments): it simulates under-exposure with
    out = 255 * (factor * in / 255) ^ gamma
factor < 1 removes light, gamma > 1 darkens the mid tones more than the highlights.

Usage (from the repository root):
  python src/make_dark.py path/to/image.jpg                  # -> path/to/image_dark.jpg
  python src/make_dark.py image.jpg --factor 0.3 --gamma 1.5 --out results/demo/test_dark.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--factor", type=float, default=0.35)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    img = cv2.imread(str(a.image))
    if img is None:
        raise SystemExit(f"Could not read {a.image}")
    x = (img.astype(np.float32) / 255.0) * a.factor
    out = np.clip(255.0 * np.power(x, a.gamma), 0, 255).astype(np.uint8)
    dst = a.out or a.image.with_name(a.image.stem + "_dark.jpg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    g0, g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(), cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
    print(f"{dst}  mean brightness {g0:.1f} -> {g1:.1f}")


if __name__ == "__main__":
    main()
