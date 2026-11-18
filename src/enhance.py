"""Image enhancement methods.

All three methods are applied only to the brightness channel of the colour image
(Y in the YCrCb colour space). The colours are not changed; YOLO uses the colour
image and Haar uses its grey version (which is ~ the Y channel), so both detectors
see the same enhancement.
"""
import cv2
import numpy as np

from config import BC_ALPHA, BC_BETA, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID


# ------------------------------------------------------------------
# Helper: apply an operation to the Y channel only
# ------------------------------------------------------------------
def apply_on_y(bgr: np.ndarray, channel_fn) -> np.ndarray:
    """BGR -> YCrCb, apply channel_fn to Y, convert back to BGR."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_new = channel_fn(y)
    return cv2.cvtColor(cv2.merge([y_new, cr, cb]), cv2.COLOR_YCrCb2BGR)


# ------------------------------------------------------------------
# 1) Brightness and contrast adjustment
# ------------------------------------------------------------------
def brightness_contrast(y: np.ndarray, alpha: float = BC_ALPHA, beta: float = BC_BETA) -> np.ndarray:
    """out = clip(alpha * in + beta, 0, 255)"""
    out = alpha * y.astype(np.float32) + beta
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------
# 2) Histogram equalisation - OUR OWN IMPLEMENTATION (no ready-made function)
# ------------------------------------------------------------------
def equalize_hist_manual(y: np.ndarray) -> np.ndarray:
    """Global histogram equalisation.

    Steps:
      1. Histogram: how many pixels have each intensity value (0-255)
      2. CDF: cumulative sum of the histogram
      3. Look-up table: lut[v] = round((cdf[v] - cdf_min) / (N - cdf_min) * 255)
      4. Replace every pixel by its value in the table
    """
    if y.dtype != np.uint8:
        raise ValueError("Expected an 8-bit (uint8) single-channel image")

    n_pixels = y.size

    # 1. Histogram (256 bins)
    hist = np.bincount(y.ravel(), minlength=256)

    # 2. Cumulative distribution function (CDF)
    cdf = np.cumsum(hist)

    # First non-zero CDF value (CDF of the darkest intensity present in the image)
    cdf_min = cdf[np.flatnonzero(hist)[0]]

    # Edge case: an image with a single intensity cannot be equalised
    if n_pixels == cdf_min:
        return y.copy()

    # 3. Look-up table
    lut = (cdf - cdf_min) / (n_pixels - cdf_min) * 255.0
    lut = np.clip(np.rint(lut), 0, 255).astype(np.uint8)

    # 4. Apply the table
    return lut[y]


# ------------------------------------------------------------------
# 3) CLAHE (contrast limited adaptive histogram equalisation) - OpenCV
# ------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)


def clahe(y: np.ndarray) -> np.ndarray:
    return _clahe.apply(y)


# ------------------------------------------------------------------
# Condition name -> enhanced colour image
# ------------------------------------------------------------------
def enhance(bgr: np.ndarray, condition: str) -> np.ndarray:
    """condition: 'raw' | 'bc' | 'he' | 'clahe'"""
    if condition == "raw":
        return bgr.copy()
    if condition == "bc":
        return apply_on_y(bgr, brightness_contrast)
    if condition == "he":
        return apply_on_y(bgr, equalize_hist_manual)
    if condition == "clahe":
        return apply_on_y(bgr, clahe)
    raise ValueError(f"Unknown condition: {condition}")
