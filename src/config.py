"""All fixed settings of the project in one place.

These values were chosen BEFORE running the experiments and are not tuned
on the results. To change a parameter (e.g. during the live demo), edit it
here; every script reads it from this file.
"""
from pathlib import Path

# ---- Folders ----
ROOT = Path(__file__).resolve().parents[1]
RAW_ORIGINALS_DIR = ROOT / "data" / "raw_originals"   # original photos, untouched
IMAGES_DIR = ROOT / "data" / "images"                 # experiment images (long side 1600 px)
ENHANCED_DIR = ROOT / "data" / "enhanced"             # bc/, he/, clahe/
ANNOTATIONS = ROOT / "data" / "annotation.csv"        # ground-truth boxes (makesense.ai export)
IMAGE_INFO = ROOT / "data" / "image_info.csv"         # per-image info (category, brightness, ...)
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
BOXES_DIR = RESULTS_DIR / "boxes"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
VIS_DIR = RESULTS_DIR / "vis"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ---- Preprocessing (size standardisation) ----
# Images are downscaled so that the long side is at most 1600 px (never upscaled).
MAX_SIDE = 1600
JPEG_QUALITY = 95

# ---- Image enhancement ----
# Brightness/contrast: out = clip(alpha * in + beta)
# Rationale: move the face brightness of low-light images (16-47) to the mid range (~60-100).
BC_ALPHA = 1.3
BC_BETA = 40

# CLAHE: standard values from the OpenCV documentation
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Experimental conditions (tables and figures use this order)
CONDITIONS = ["raw", "bc", "he", "clahe"]
CATEGORIES = ["normal", "low", "small"]

# ---- Detectors ----
DETECTORS = ["haar", "yolo"]

HAAR_XML = MODELS_DIR / "haarcascade_frontalface_default.xml"
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (24, 24)

YOLO_WEIGHTS = MODELS_DIR / "yolov11n-face.pt"
YOLO_CONF = 0.25      # Ultralytics default confidence threshold
YOLO_NMS_IOU = 0.7    # Ultralytics default NMS IoU threshold
YOLO_IMGSZ = 1280
YOLO_DEVICE = "cpu"

# Number of untimed warm-up runs before measuring (the first call is slower
# because of memory allocation / model initialisation).
WARMUP_RUNS = 1

# ---- Evaluation ----
IOU_THRESHOLD = 0.50


def condition_dir(condition: str) -> Path:
    """Folder that holds the images of a condition."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    return IMAGES_DIR if condition == "raw" else ENHANCED_DIR / condition


def list_images(folder: Path):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
