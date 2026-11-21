"""Preprocessing: size standardisation.

Every image is downscaled, keeping its aspect ratio, so that its long side is at most
MAX_SIDE (1600) pixels. Smaller images are not upscaled. No cropping; colour and
brightness are not changed.

The same function is used for the dataset (prepare_data.py) and for new images in the
live demo (demo.py).
"""
import cv2
import numpy as np

from config import MAX_SIDE


def resize_max_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:              # already small enough: leave it
        return bgr.copy()
    new_w, new_h = round(w * scale), round(h * scale)
    # INTER_AREA: recommended for downscaling; each new pixel is the area-weighted
    # average of the old pixels it covers (prevents aliasing).
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
