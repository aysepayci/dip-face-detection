import json
from pathlib import Path

def calculate_iou(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    inter_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    return inter_area / float(box1_area + box2_area - inter_area)

def evaluate():
    gt_path = Path("data/gt_boxes.json")
    yolo_path = Path("results/boxes/yolo_boxes.json")

    if not gt_path.exists() or not yolo_path.exists():
        print("Hata: Karşılaştırılacak JSON dosyaları bulunamadı!")
        return

    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
        
    with open(yolo_path, "r", encoding="utf-8") as f:
        yolo_data = json.load(f)

    total_iou = 0
    total_faces = 0

    print("="*60)
    print("Akıllı IoU (Kesişim) Değerlendirmesi Başlıyor")
    print("="*60)

    for img_name, yolo_info in yolo_data.items():
        if img_name not in gt_data:
            continue
            
        yolo_boxes = [d["bbox_xyxy"] for d in yolo_info["detections"]]
        gt_boxes = [d["bbox_xyxy"] for d in gt_data[img_name]["detections"]]

        # Bir yüzün iki kere eşleşmesini önlemek için set kullanıyoruz
        matched_gt = set()

        for y_idx, y_box in enumerate(yolo_boxes):
            best_iou = 0.0
            best_gt_idx = -1

            # YOLO'nun bu tahmini için, senin çizdiğin en doğru kutuyu bul
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue  # Bu gerçek kutu zaten başka bir tahminle eşleşti
                
                iou = calculate_iou(y_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            # Eğer mantıklı bir eşleşme bulunduysa, o gerçek kutuyu "kullanıldı" işaretle
            if best_gt_idx != -1 and best_iou > 0:
                matched_gt.add(best_gt_idx)
            
            total_iou += best_iou
            total_faces += 1
            
            print(f"{img_name} -> YOLO Yüz {y_idx+1} IoU: %{best_iou*100:.2f}")

    if total_faces > 0:
        avg_iou = total_iou / total_faces
        print("="*60)
        print(f"Toplam Değerlendirilen Tespit Sayısı : {total_faces}")
        print(f"YOLOv11 GERÇEK ORTALAMA IoU SKORU    : %{avg_iou*100:.2f}")
        print("="*60)
    else:
        print("Eşleşen yüz bulunamadı.")

if __name__ == "__main__":
    evaluate()