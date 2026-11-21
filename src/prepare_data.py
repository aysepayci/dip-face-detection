"""Step 0 - Data preparation: data/raw_originals -> data/images

Downscales the original photos so that the long side is 1600 px and writes them to
data/images. The ground-truth boxes (annotation.csv) were drawn on these 1600 px images.

Usage (from the repository root):
  python src/prepare_data.py           # (re)creates data/images
  python src/prepare_data.py --check   # writes nothing, compares with the existing data/images
"""
import argparse

import cv2
import numpy as np

import config as C
from preprocess import resize_max_side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Do not write; compare with the existing data/images")
    args = ap.parse_args()

    files = sorted(C.RAW_ORIGINALS_DIR.glob("*.jpg"))
    if not files:
        raise SystemExit(f"No original images found in {C.RAW_ORIGINALS_DIR}")
    C.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'file':14s} {'original':>11s} -> {'new':>10s}  {'mean brightness (orig -> new)':>30s}")
    worst = 0.0
    for src in files:
        img = cv2.imread(str(src))
        out = resize_max_side(img)
        y0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()
        y1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
        line = (f"{src.name:14s} {img.shape[1]:>5d}x{img.shape[0]:<5d} -> {out.shape[1]:>4d}x{out.shape[0]:<5d}"
                f"  {y0:8.2f} -> {y1:8.2f} ({y1 - y0:+.2f})")
        if args.check:
            ref = cv2.imread(str(C.IMAGES_DIR / src.name))
            if ref is None or ref.shape != out.shape:
                line += "  !! SIZE MISMATCH"
            else:
                # data/images is stored as JPEG, so an exact match is not expected;
                # same size + small difference means the labels are valid.
                d = np.abs(ref.astype(int) - out.astype(int)).mean()
                worst = max(worst, d)
                line += f"  | mean diff to data/images {d:.2f}"
        else:
            cv2.imwrite(str(C.IMAGES_DIR / src.name), out, [cv2.IMWRITE_JPEG_QUALITY, C.JPEG_QUALITY])
        print(line)

    if args.check:
        print(f"\nCheck finished. If all sizes match, the labels are valid. Largest mean pixel difference: {worst:.2f}")
    else:
        print(f"\n{len(files)} images written -> {C.IMAGES_DIR}")


if __name__ == "__main__":
    main()
