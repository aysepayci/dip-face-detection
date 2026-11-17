"""
YOLOv11n-face ile Yüz Tespiti (Face Detection) Scripti
Proje: Zorlu Görüntüleme Koşullarında Yüz Tespiti: Haar Cascade vs YOLO
"""

import argparse
import json
from pathlib import Path
import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv11 ile Yüz Tespiti")
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolov11n-face.pt",
        help="Model dosyasının yolu (varsayılan: models/yolov11n-face.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="data/images",
        help="Girdi görseli veya görsellerin bulunduğu klasör (varsayılan: data/images)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Güven (confidence) eşiği (varsayılan: 0.25)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Girdi görüntü boyutu (varsayılan: 1280)",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        default=True,
        help="Tespit sonuçlarını içeren görselleri kaydet (results/vis/yolo/)",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        default=True,
        help="Tespit kutularını JSON olarak kaydet (results/boxes/yolo_boxes.json)",
    )
    parser.add_argument(
        "--vis-dir",
        type=str,
        default="results/vis/yolo",
        help="Görselleştirme çıktılarının kaydedileceği klasör",
    )
    parser.add_argument(
        "--json-path",
        type=str,
        default="results/boxes/yolo_boxes.json",
        help="Kutu koordinatlarının kaydedileceği JSON dosyası yolu",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Çalışma cihazı ('cpu', '0', 'cuda' vb.)",
    )
    return parser.parse_args()


def detect_faces(args):
    # Model yolunu ve kaynak klasörü kontrol et
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Girdi yolu bulunamadı: {source_path}")

    # Görüntü dosyalarını topla
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if source_path.is_file():
        image_files = [source_path]
    else:
        image_files = sorted(
            [p for p in source_path.iterdir() if p.suffix.lower() in valid_extensions]
        )

    if not image_files:
        print(f"Uyarı: {source_path} içerisinde geçerli görsel bulunamadı.")
        return

    print("=" * 60)
    print("YOLOv11 Face Detection Başlatılıyor")
    print(f"Model      : {model_path}")
    print(f"Görsel Sayısı: {len(image_files)}")
    print(f"Parametreler: conf={args.conf}, imgsz={args.imgsz}")
    print("=" * 60)

    # Modeli yükle
    model = YOLO(str(model_path))

    # Çıktı klasörlerini oluştur
    if args.save_vis:
        vis_dir = Path(args.vis_dir)
        vis_dir.mkdir(parents=True, exist_ok=True)

    if args.save_json:
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)

    all_detections = {}
    total_faces_detected = 0

    for idx, img_path in enumerate(image_files, start=1):
        # Tahmin yap
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes
        detected_count = len(boxes)
        total_faces_detected += detected_count

        img_detections = []

        # Orijinal görseli yükle (görselleştirme için)
        img_bgr = None
        if args.save_vis:
            img_bgr = cv2.imread(str(img_path))

        print(f"[{idx}/{len(image_files)}] {img_path.name} -> {detected_count} yüz tespit edildi.")

        # Kutuları işle
        if detected_count > 0:
            for box in boxes:
                # Koordinatlar: xyxy -> [xmin, ymin, xmax, ymax]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf_score = float(box.conf[0])

                # annotation.csv formatı ile uyumlu [x, y, w, h]
                w = x2 - x1
                h = y2 - y1

                img_detections.append({
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "bbox_xywh": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "confidence": round(conf_score, 4),
                })

                # Bounding box çiz
                if args.save_vis and img_bgr is not None:
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                    cv2.rectangle(img_bgr, (ix1, iy1), (ix2, iy2), (0, 255, 0), 2)
                    label = f"face {conf_score:.2f}"
                    t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(
                        img_bgr,
                        (ix1, iy1 - t_size[1] - 6),
                        (ix1 + t_size[0], iy1),
                        (0, 255, 0),
                        -1,
                    )
                    cv2.putText(
                        img_bgr,
                        label,
                        (ix1, iy1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        2,
                    )

        all_detections[img_path.name] = {
            "image_path": str(img_path),
            "num_faces": detected_count,
            "detections": img_detections,
        }

        # Görseli kaydet
        if args.save_vis and img_bgr is not None:
            out_img_path = Path(args.vis_dir) / img_path.name
            cv2.imwrite(str(out_img_path), img_bgr)

    # JSON dosyasına kaydet
    if args.save_json:
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(all_detections, f, indent=2, ensure_ascii=False)
        print(f"\nTespit kutuları kaydedildi: {args.json_path}")

    if args.save_vis:
        print(f"Çizili görseller kaydedildi: {args.vis_dir}")

    print("=" * 60)
    print(f"Tamamlandı! Toplam tespit edilen yüz sayısı: {total_faces_detected}")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    detect_faces(args)
