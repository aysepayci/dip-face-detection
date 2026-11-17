"""Adım 0 – Veri hazırlığı: data/raw_originals -> data/images

Orijinal fotoğrafları uzun kenar 1600 px olacak şekilde küçültür ve
data/images klasörüne yazar. Referans etiketler (annotation.csv) bu
1600 px'lik görüntüler üzerinde çizilmiştir.

Kullanım (repo kök klasöründen):
  python src/prepare_data.py           # data/images'ı (yeniden) üretir
  python src/prepare_data.py --check   # hiçbir şey yazmadan, mevcut data/images ile karşılaştırır
"""
import argparse

import cv2
import numpy as np

import config as C
from preprocess import resize_max_side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Yazmadan mevcut data/images ile karşılaştır")
    args = ap.parse_args()

    files = sorted(C.RAW_ORIGINALS_DIR.glob("*.jpg"))
    if not files:
        raise SystemExit(f"Orijinal görüntü bulunamadı: {C.RAW_ORIGINALS_DIR}")
    C.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'dosya':14s} {'orijinal':>11s} -> {'yeni':>10s}  {'ort. parlaklık (orij -> yeni)':>30s}")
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
                line += "  !! BOYUT UYUŞMUYOR"
            else:
                # data/images JPEG olarak kaydedildiği için birebir aynılık beklenmez;
                # boyut aynı ve fark küçükse etiketler geçerlidir.
                d = np.abs(ref.astype(int) - out.astype(int)).mean()
                worst = max(worst, d)
                line += f"  | data/images ile ort. fark {d:.2f}"
        else:
            cv2.imwrite(str(C.IMAGES_DIR / src.name), out, [cv2.IMWRITE_JPEG_QUALITY, C.JPEG_QUALITY])
        print(line)

    if args.check:
        print(f"\nKontrol bitti. Tüm boyutlar eşleşiyorsa etiketler geçerlidir. En büyük ort. piksel farkı: {worst:.2f}")
    else:
        print(f"\n{len(files)} görüntü yazıldı -> {C.IMAGES_DIR}")


if __name__ == "__main__":
    main()
