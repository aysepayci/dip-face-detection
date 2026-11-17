"""Projenin tüm sabit ayarları tek yerde.

Bu değerler deneylerden ÖNCE belirlenmiştir; sonuçlara bakılarak değiştirilmez.
"""
from pathlib import Path

# ---- Klasörler ----
ROOT = Path(__file__).resolve().parents[1]
RAW_ORIGINALS_DIR = ROOT / "data" / "raw_originals"
IMAGES_DIR = ROOT / "data" / "images"
ENHANCED_DIR = ROOT / "data" / "enhanced"
ANNOTATIONS = ROOT / "data" / "annotation.csv"
IMAGE_INFO = ROOT / "data" / "image_info.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# ---- Ön işleme (boyut standardizasyonu) ----
# Tüm görüntüler uzun kenar en fazla 1600 px olacak şekilde küçültülür (büyütme yapılmaz).
MAX_SIDE = 1600
JPEG_QUALITY = 95

# ---- Görüntü iyileştirme ----
# Parlaklık/kontrast: çıkış = clip(alpha * giriş + beta)
# Seçim gerekçesi: low görsellerdeki yüz parlaklığını (16–47) orta bölgeye (≈60–100) taşımak.
BC_ALPHA = 1.3
BC_BETA = 40

# CLAHE: OpenCV dokümantasyonundaki standart değerler
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Deneydeki koşullar (sıra tablolarda bu şekilde görünür)
CONDITIONS = ["raw", "bc", "he", "clahe"]

# ---- Dedektörler (bir sonraki adımda kullanılacak) ----
HAAR_XML = MODELS_DIR / "haarcascade_frontalface_default.xml"
HAAR_SCALE_FACTOR = 1.1
HAAR_MIN_NEIGHBORS = 5
HAAR_MIN_SIZE = (24, 24)

YOLO_WEIGHTS = MODELS_DIR / "yolov11n-face.pt"
YOLO_CONF = 0.25
YOLO_IMGSZ = 1280
YOLO_DEVICE = "cpu"

# ---- Değerlendirme ----
IOU_THRESHOLD = 0.50
