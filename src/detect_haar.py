"""Adım 2a – Haar Cascade (Viola–Jones) ile yüz tespiti.

Görselleri okur, gri tona çevirir, Haar Cascade ile yüzleri bulur ve sonuçları
YOLO çıktısıyla (detect.py) AYNI JSON formatında kaydeder. Böylece ortak
evaluate.py iki dedektörü aynı kodla ve aynı metriklerle değerlendirir.

Çıktılar:
  results/boxes/haar_<koşul>.json      tespit kutuları + görsel başına süre
  results/vis/haar/<koşul>/<görsel>    kutuların çizildiği görseller
  results/cropped_faces/haar_<koşul>/  (--save-crops ile) kırpılmış yüzler

Parametreler src/config.py'den gelir (scaleFactor=1.1, minNeighbors=5, minSize=24x24).

Kullanım (repo kök klasöründen):
  python src/detect_haar.py                 # ham görseller (data/images)
  python src/detect_haar.py --show          # her görseli pencerede göster (q: çık)
  python src/detect_haar.py --save-crops    # tespit edilen yüzleri ayrıca kırpıp kaydet
  python src/detect_haar.py --condition he  # (ileride) data/enhanced/he üzerinde çalıştır
"""
import argparse
import csv
import json
import platform
import time
from collections import defaultdict

import cv2

import config as C


def parse_args():
    ap = argparse.ArgumentParser(description="Haar Cascade ile yüz tespiti")
    ap.add_argument("--condition", default="raw", choices=C.CONDITIONS,
                    help="raw: data/images, diğerleri: data/enhanced/<koşul> (varsayılan: raw)")
    ap.add_argument("--show", action="store_true",
                    help="Her görseli pencerede göster; bir tuşla devam, q ile çık")
    ap.add_argument("--save-crops", action="store_true",
                    help="Tespit edilen yüzleri results/cropped_faces/haar_<koşul>/ klasörüne kaydet")
    return ap.parse_args()


def source_dir(condition):
    return C.IMAGES_DIR if condition == "raw" else C.ENHANCED_DIR / condition


def gt_counts():
    """Görsel başına referans yüz sayısı (yalnızca görselleştirmede yazdırmak için)."""
    counts = defaultdict(int)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            counts[r["image_name"]] += 1
    return counts


def main():
    args = parse_args()
    src = source_dir(args.condition)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise SystemExit(f"Görsel bulunamadı: {src}")

    cascade = cv2.CascadeClassifier(str(C.HAAR_XML))
    if cascade.empty():
        raise SystemExit(f"Haar modeli yüklenemedi: {C.HAAR_XML} (OpenCV 4.x kullandığınızdan emin olun)")

    run = f"haar_{args.condition}"
    json_path = C.RESULTS_DIR / "boxes" / f"{run}.json"
    vis_dir = C.RESULTS_DIR / "vis" / "haar" / args.condition
    crop_dir = C.RESULTS_DIR / "cropped_faces" / run
    json_path.parent.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_crops:
        crop_dir.mkdir(parents=True, exist_ok=True)

    n_gt = gt_counts()
    print("=" * 60)
    print(f"Haar Cascade | koşul: {args.condition} | {len(files)} görsel | kaynak: {src}")
    print(f"scaleFactor={C.HAAR_SCALE_FACTOR}, minNeighbors={C.HAAR_MIN_NEIGHBORS}, minSize={C.HAAR_MIN_SIZE}")
    print(f"CPU: {platform.processor() or platform.machine()}")
    print("=" * 60)

    all_det, total = {}, 0
    for i, path in enumerate(files, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"Uyarı: okunamadı, atlandı: {path.name}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Süre yalnızca tespit adımını ölçer (gri dönüşüm ve dosya okuma hariç)
        t0 = time.perf_counter()
        faces = cascade.detectMultiScale(gray, scaleFactor=C.HAAR_SCALE_FACTOR,
                                         minNeighbors=C.HAAR_MIN_NEIGHBORS, minSize=C.HAAR_MIN_SIZE)
        ms = (time.perf_counter() - t0) * 1000

        dets, vis = [], img.copy()
        for k, (x, y, w, h) in enumerate(faces, 1):
            x, y, w, h = int(x), int(y), int(w), int(h)
            dets.append({
                "bbox_xyxy": [x, y, x + w, y + h],
                "bbox_xywh": [x, y, w, h],
                "confidence": 1.0,   # Haar güven skoru üretmez
            })
            if args.save_crops:
                cv2.imwrite(str(crop_dir / f"{path.stem}_face_{k}.jpg"), img[y:y + h, x:x + w])
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(vis, f"Predicted Faces: {len(dets)}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        cv2.putText(vis, f"Real Faces: {n_gt.get(path.name, 0)}", (30, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imwrite(str(vis_dir / path.name), vis)

        all_det[path.name] = {"image_path": str(path), "num_faces": len(dets),
                              "time_ms": round(ms, 2), "detections": dets}
        total += len(dets)
        print(f"[{i}/{len(files)}] {path.name}: {len(dets)} yüz (GT {n_gt.get(path.name, 0)}), {ms:.1f} ms")

        if args.show:
            win = f"Haar - {path.name}"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 800, 600)
            cv2.imshow(win, vis)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == ord("q"):
                print("q ile durduruldu. JSON yalnızca işlenen görselleri içerir; değerlendirme eksik olur!")
                break

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_det, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print(f"Toplam {total} yüz | kutular: {json_path} | görseller: {vis_dir}")
    if args.save_crops:
        print(f"Kırpılmış yüzler: {crop_dir}")
    print("Değerlendirme için: python src/evaluate.py")


if __name__ == "__main__":
    main()
