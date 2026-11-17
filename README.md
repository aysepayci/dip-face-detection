# Zorlu Görüntüleme Koşullarında Yüz Tespiti: Haar Cascade vs YOLO

Dijital Görüntü İşleme dersi proje ödevi. Klasik bir yüz dedektörü (Haar Cascade / Viola–Jones) ile yüz için eğitilmiş bir YOLO modeli; ham, parlaklık/kontrast ayarlı, histogram eşitlenmiş ve CLAHE uygulanmış görüntülerde karşılaştırılır.


## Grup üyeleri

| Öğrenci No | Ad Soyad |


## Klasör yapısı

```
data/
  images/               # Deneyde kullanılan görseller (uzun kenar 1600 px)
  enhanced/             # İyileştirilmiş görseller: bc/, he/, clahe/ (run_enhance.py üretir)
  annotation.csv         # Referans kutular (makesense.ai export, piksel koordinatı)
  image_info.csv        # Görsel bazında bilgiler (kategori, boyut, parlaklık, yüz sayısı...)
models/
  haarcascade_frontalface_default.xml
  yolov11n-face.pt
src/                    # Kaynak kod
results/
  boxes/                # Dedektör çıktıları (json)
  tables/               # Metrik tabloları (csv)
  figures/              # Grafikler
  vis/                  # Kutuların çizildiği görseller
docs/                   # Word belgesi
```

## Veri seti

- 19 görsel, 52 yüz — 3 kategori:

| Kategori | Görsel | Yüz | Median yüz yüksekliği (px) | Yüz parlaklığı (0–255) |
|---|---|---|---|---|
| normal | 7 | 22 | 188–509 | 110–140 |
| low (düşük ışık) | 5 | 12 | 104–463 | 16–47 |
| small (küçük yüz) | 7 | 18 | 33–65 | 52–146 |

- **Ön işleme:** Tüm görseller en-boy oranı korunarak uzun kenar 1600 px olacak şekilde küçültülmüştür (`cv2.INTER_AREA`, JPEG kalite 95).
- **Etiketleme:** makesense.ai, tek sınıf `face`. Kural: kutu alnın başladığı yerden (başörtülüde başörtüsü çizgisi) çene ucuna, yanaktan/kulaktan kulağa; iki göz veya yüzün en az yarısı görünüyorsa yüz sayılır; ayna yansıması yüz sayılır.
- Tüm kişilerden bilgilendirilmiş onam alınmıştır.

## Kullanılan hazır modeller

| Bileşen | Ad / sürüm | Kaynak | Lisans / eğitim verisi |
|---|---|---|---|
| Klasik dedektör | `haarcascade_frontalface_default.xml` (OpenCV 4.10.0) | https://github.com/opencv/opencv/tree/4.x/data/haarcascades | OpenCV lisansı; Viola & Jones (2001) |
| YOLO yüz dedektörü | `yolov11n-face.pt` (release 1.0.0) | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt | GPL-3.0; WIDER FACE üzerinde eğitilmiş |
| Framework | `ultralytics` | https://github.com/ultralytics/ultralytics | AGPL-3.0 |

Model dosyaları `models/` klasöründe hazırdır. SHA-256:
- `haarcascade_frontalface_default.xml`: `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`
- `yolov11n-face.pt`: `9420a9d4933940d2202f511d45df1750e3c1546dd9efc7a3985caae3bbbf7ed2`

## Kurulum

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

> OpenCV 5.x kullanmayın; Haar cascade XML dosyaları ve `CascadeClassifier` 5.x'te contrib modülüne taşınmıştır.

## Çalıştırma

Tüm komutlar repo kök klasöründen çalıştırılır. Sabit ayarlar `src/config.py` dosyasındadır.

| Adım | Komut | Ne yapar |
|---|---|---|
| 0 | `python src/prepare_data.py --check` | `data/raw_originals` → uzun kenar 1600 px; mevcut `data/images` ile karşılaştırır (`--check` olmadan çalıştırılırsa `data/images`'ı yeniden üretir) |
| 1 | `python src/run_enhance.py` | 3 iyileştirme yöntemini uygular (`data/enhanced/`), ölçümleri `results/tables/`, şekilleri `results/figures/` klasörüne yazar |
| 2a | `python src/detect_haar.py` | Haar Cascade ile ham görsellerde tespit → `results/boxes/haar_raw.json`, çizili görseller `results/vis/haar/raw/` (`--show`: pencerede göster, `--save-crops`: yüzleri kırp) |
| 2b | `python src/detect.py --json-path results/boxes/yolo_raw.json` | YOLO ile ham görsellerde tespit → `results/boxes/yolo_raw.json`, çizili görseller `results/vis/yolo/` |
| 3 | `python src/evaluate.py` | `results/boxes/` içindeki tüm JSON'ları IoU ≥ 0.50 ile değerlendirir: Precision, Recall, F1, MAE, ort. IoU, süre → `results/tables/detection_*.csv`, `results/figures/detection_*.png` |

Deney notları ve gözlemler: `results/NOTES.md`

## Yapay zekâ kullanım beyanı

_(Doldurulacak: hangi kısımlarda AI desteği kullanıldı, ekip neyi kontrol etti/değiştirdi.)_
