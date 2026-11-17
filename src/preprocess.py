"""Ön işleme: boyut standardizasyonu.

Tüm görüntüler, en-boy oranı korunarak uzun kenarı en fazla MAX_SIDE (1600) piksel
olacak şekilde küçültülür. Daha küçük görüntüler büyütülmez. Kırpma yapılmaz,
renk ve parlaklık değiştirilmez.

Bu fonksiyon hem veri seti hazırlığında (prepare_data.py) hem de canlı gösterimde
(hocanın vereceği yeni görselde) aynen kullanılır.
"""
import cv2
import numpy as np

from config import MAX_SIDE


def resize_max_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:              # zaten yeterince küçük: dokunma
        return bgr.copy()
    new_w, new_h = round(w * scale), round(h * scale)
    # INTER_AREA: küçültme için önerilen yöntem; her yeni piksel, kapsadığı
    # eski piksellerin alan ağırlıklı ortalamasıdır (aliasing'i önler).
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
