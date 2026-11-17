# Deney Notları

Her adımın ne yaptığı, sonuçları ve gözlemleri burada tutulur. Word belgesindeki Sonuçlar ve Tartışma bölümleri bu notlardan yazılacak.

---

## Adım 0 – Ön işleme: boyut standardizasyonu

**Kod:** `src/preprocess.py` (`resize_max_side`), `src/prepare_data.py`
**Komut:** `python src/prepare_data.py --check`

- Orijinaller `data/raw_originals/` klasöründe (değiştirilmeden saklanıyor).
- Uzun kenarı 1600 px'ten büyük olan 11 görüntü `cv2.INTER_AREA` ile küçültüldü; diğer 8 görüntünün boyutu değişmedi. Kırpma yok, büyütme yok.
- **Ölçüm:** 19 görüntünün hiçbirinde ortalama parlaklık 0.01'den fazla değişmedi (gri tonlama, 0–255). Parlaklık standart sapması (global kontrast) en fazla ≈1.5 birim değişti (small_02: 58.0 → 56.5; ince ayrıntıların ortalanmasından).
- `--check` çıktısı: script'in ürettiği görüntülerin boyutları `data/images` ile 19/19 birebir aynı → etiketler geçerli. Piksel farkı ortalama ≤1.65; bunun nedeni `data/images`'ın JPEG (kalite 95) olarak kaydedilmiş olması.
- **Neden "ham" sayılır:** Deneydeki "ham" koşulu, *iyileştirme uygulanmamış* demektir. Boyut standardizasyonu dört koşulun (ham, B/C, HE, CLAHE) hepsinden önce yapılan ortak bir adımdır; deneyin değişkeni değildir ve parlaklık dağılımını değiştirmez (yukarıdaki ölçüm).
- **Canlı gösterim:** Hocanın vereceği görsele de aynı `resize_max_side` fonksiyonu uygulanacak.

---

## Adım 1 – Görüntü iyileştirme (17.11.2026)

**Komut:** `python src/run_enhance.py`

**Ne yapıldı**
- 19 görselin her birine 3 yöntem uygulandı. Çıktılar `data/enhanced/bc|he|clahe/` klasörlerinde, dosya adları ham görsellerle aynı.
- Tüm işlemler YCrCb uzayının Y (parlaklık) kanalına uygulandı; renk kanallarına dokunulmadı.
- Parametreler (`src/config.py`), sonuçlara bakılmadan önce sabitlendi:
  - Parlaklık/kontrast: α = 1.3, β = 40
  - Histogram eşitleme: kendi kodumuz (`equalize_hist_manual`), parametresiz
  - CLAHE: clipLimit = 2.0, tileGridSize = (8, 8)

**Üretilen dosyalar**
- `results/tables/enhancement_per_image.csv`: görsel × koşul bazında yüz parlaklığı, kontrast, doygunluk
- `results/tables/enhancement_summary.csv`: kategori × koşul özeti
- `results/tables/he_validation.csv`: kendi HE kodumuz ile `cv2.equalizeHist` karşılaştırması
- `results/figures/enhancement_low_01.png`, `enhancement_normal_01.png`, `enhancement_small_04.png`

> Ölçüm notu: Buradaki yüz parlaklığı, bir görseldeki tüm yüz kutularının piksellerinin birlikte ortalamasıdır (büyük yüz daha çok ağırlık taşır). `image_info.csv`'deki `mean_face_brightness` ise kutu ortalamalarının ortalamasıdır. Bu yüzden ham değerler arasında birkaç birimlik fark olabilir.

### 1.1 Kendi histogram eşitleme kodumuzun doğrulaması

Kendi kodumuz ile `cv2.equalizeHist` aynı Y kanalında karşılaştırıldı. **19 görselin tamamında piksellerin %100'ü birebir aynı** (ortalama mutlak fark 0, en büyük fark 0). `cv2.equalizeHist` yalnızca bu karşılaştırmada kullanıldı; deneylerde kendi kodumuz kullanılıyor.

### 1.2 Yüz bölgesi parlaklığı (0–255): kategori × koşul

| Kategori | Ham | B/C | HE (kendi) | CLAHE |
|---|---|---|---|---|
| Normal | 126 [111–147] | 195 [182–210] | 117 [58–150] | 135 [123–147] |
| Düşük ışık | 33 [16–50] | 83 [61–105] | 145 [102–200] | 65 [36–88] |
| Küçük yüz | 90 [49–146] | 154 [103–206] | 86 [10–147] | 87 [48–152] |

Köşeli parantez: kategorideki en düşük ve en yüksek görsel değeri.

### 1.3 Yüz bölgesi kontrastı (piksellerin standart sapması, ortalama)

| Kategori | Ham | B/C | HE (kendi) | CLAHE |
|---|---|---|---|---|
| Normal | 48.5 | 53.2 | 61.0 | 64.2 |
| Düşük ışık | 17.0 | 22.1 | 43.6 | 36.8 |
| Küçük yüz | 34.0 | 40.2 | 45.2 | 40.2 |

Doygunluk (yüz piksellerinin ≥250 olan oranı, ortalama): normal kategoride B/C'de **%5.1**, diğer tüm koşul ve kategorilerde ≤%0.7.

### 1.4 Gözlemler

1. **B/C, düşük ışıkta yüzleri hedeflenen aralığa taşıdı** (33 → 83). Ancak aynı dönüşüm normal görsellerde yüzleri beyaza kesti (normal_01'de yüz detayları kayboluyor). Tek bir sabit doğrusal dönüşüm iki durumu birden iyileştiremiyor.
2. **HE, düşük ışıkta yüzleri en çok aydınlatan yöntem oldu** (33 → 145) ve kontrastı 2,5 katına çıkardı. Fakat:
   - Histogram "tarak" görünümüne dönüştü: 256 ton yerine az sayıda tona yayılıyor ve tonlar arasında boşluklar oluşuyor. Karanlık görselde az sayıdaki tonun geniş bir aralığa yayılmasından kaynaklanıyor.
   - low_01'de karanlık zeminde lekeli ve kumlu bir doku oluştu, yani gürültü büyüdü.
3. **HE, 6 görselde yüzleri karartı.** En çarpıcı örnek small_01: yüz parlaklığı 59 → **10**, kişiler siluete dönüştü. Görselin büyük kısmı parlak cam ve duvardan oluştuğu için global HE bu bölgeleri öne çıkarırken yüzlerin bulunduğu dar ton aralığını sıkıştırdı. Diğerleri: normal_04 (111 → 58), normal_02, normal_05, small_07.
   → Global HE "bütün görüntü" için en iyi dağılımı arar, yüzü gözetmez. Görsel olarak daha kontrastlı görünen sonuç, yüz için daha kötü olabilir. Bu, araştırma sorusu için güçlü bir aday örnek.
4. **CLAHE en dengeli yöntem oldu.** Düşük ışıkta yüzleri orta düzeyde aydınlattı (33 → 65), normal görsellerde doygunluk yaratmadı ve normal kategoride kontrastı en çok artıran yöntem oldu (48 → 64). Görünümü en doğal kalan yöntem.
5. small_04'te (ters ışık) hiçbir yöntem yüzleri belirgin şekilde aydınlatamadı (49 / 103 / 45 / 48). Yalnızca B/C yüzleri biraz açtı, o da gökyüzünü yaktı.

### 1.5 Dedektör adımında test edilecek beklentiler

Bunlar tahmin; dedektör sonuçlarıyla doğrulanacak ya da çürütülecek:
- Haar düşük ışıkta en çok HE ve CLAHE'den fayda görebilir, çünkü Haar özellikleri doğrudan kontrast farkına dayanıyor. HE'deki gürültü ise yanlış tespitleri (FP) artırabilir.
- small_01 HE'de iki dedektör de büyük ihtimalle başarısız olacak.
- B/C normal görsellerde Haar'ın başarısını düşürebilir (beyaza kesilen yüzler).
- YOLO ham görsellerde zaten iyi olabilir; iyileştirmenin ona etkisi daha küçük olabilir.

---

## Adım 2 – Ham görsellerde dedektörler

_(Doldurulacak)_
