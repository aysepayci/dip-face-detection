import os

# Test edilecek klasör koşulları
conditions = ["raw", "bc", "he", "clahe"]

print("Tüm koşullar için YOLO tespitleri başlatılıyor...")

for cond in conditions:
    print(f"\n{'='*50}\n---> {cond.upper()} koşulu işleniyor...\n{'='*50}")
    
    # Raw için orijinal klasör, diğerleri için enhanced klasörü
    if cond == "raw":
        source = "data/images"
    else:
        source = f"data/enhanced/{cond}"
        
    json_path = f"results/boxes/yolo_boxes_{cond}.json"
    vis_dir = f"results/vis/yolo_{cond}"
    
    # detect.py'yi terminal komutu gibi otomatik çalıştır
    cmd = f"python src/detect.py --source {source} --json-path {json_path} --vis-dir {vis_dir}"
    os.system(cmd)

print("\nTüm işlemler tamamlandı! Sonuçlar results/boxes/ klasöründe.")