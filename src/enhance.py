"""Görüntü iyileştirme yöntemleri.

Üç yöntem de renkli görüntünün yalnızca parlaklık kanalına (YCrCb uzayındaki Y)
uygulanır. Böylece renkler bozulmaz; YOLO renkli görüntüyü, Haar ise bu görüntünün
gri hâlini (≈ Y kanalı) kullanır ve iki dedektör aynı iyileştirmeyi görmüş olur.
"""
import cv2
import numpy as np

from config import BC_ALPHA, BC_BETA, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID


# ------------------------------------------------------------------
# Yardımcı: bir işlemi yalnızca Y kanalına uygula
# ------------------------------------------------------------------
def apply_on_y(bgr: np.ndarray, channel_fn) -> np.ndarray:
    """BGR görüntüyü YCrCb'ye çevirir, channel_fn'i Y kanalına uygular, BGR'ye geri döner."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_new = channel_fn(y)
    return cv2.cvtColor(cv2.merge([y_new, cr, cb]), cv2.COLOR_YCrCb2BGR)


# ------------------------------------------------------------------
# 1) Parlaklık ve kontrast ayarı
# ------------------------------------------------------------------
def brightness_contrast(y: np.ndarray, alpha: float = BC_ALPHA, beta: float = BC_BETA) -> np.ndarray:
    """çıkış = clip(alpha * giriş + beta, 0, 255)"""
    out = alpha * y.astype(np.float32) + beta
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------
# 2) Histogram eşitleme — KENDİ UYGULAMAMIZ (hazır fonksiyon kullanılmadan)
# ------------------------------------------------------------------
def equalize_hist_manual(y: np.ndarray) -> np.ndarray:
    """Global histogram eşitleme.

    Adımlar:
      1. Histogram: her parlaklık değerinin (0–255) kaç pikselde geçtiği
      2. CDF: histogramın birikimli toplamı
      3. Dönüşüm tablosu: lut[v] = round((cdf[v] - cdf_min) / (N - cdf_min) * 255)
      4. Her pikseli tablodaki karşılığıyla değiştir
    """
    if y.dtype != np.uint8:
        raise ValueError("8-bit (uint8) tek kanallı görüntü bekleniyor")

    n_pixels = y.size

    # 1. Histogram (256 kutu)
    hist = np.bincount(y.ravel(), minlength=256)

    # 2. Kümülatif dağılım (CDF)
    cdf = np.cumsum(hist)

    # Sıfır olmayan ilk CDF değeri (görüntüdeki en koyu tonun CDF'i)
    cdf_min = cdf[np.flatnonzero(hist)[0]]

    # Kenar durum: görüntü tek renkten oluşuyorsa eşitlenecek bir şey yok
    if n_pixels == cdf_min:
        return y.copy()

    # 3. Dönüşüm tablosu (look-up table)
    lut = (cdf - cdf_min) / (n_pixels - cdf_min) * 255.0
    lut = np.clip(np.rint(lut), 0, 255).astype(np.uint8)

    # 4. Tabloyu uygula
    return lut[y]


# ------------------------------------------------------------------
# 3) CLAHE (adaptif histogram eşitleme) — OpenCV fonksiyonu
# ------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)


def clahe(y: np.ndarray) -> np.ndarray:
    return _clahe.apply(y)


# ------------------------------------------------------------------
# Koşul adı -> renkli görüntü dönüştüren fonksiyon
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
    raise ValueError(f"Bilinmeyen koşul: {condition}")
