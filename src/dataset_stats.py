"""Dataset statistics -> data/image_info.csv

Computes the numeric columns of image_info.csv from the images and the ground-truth boxes,
so that every number in the dataset table of the report can be reproduced:

  orig_w, orig_h        size of the original photo (data/raw_originals)
  w, h                  size of the experiment image (data/images, long side <= 1600 px)
  mean_brightness       mean grey level of the WHOLE image (0 = black, 255 = white)
  gt_face_count         number of ground-truth boxes in the image
  median_face_h_px      median height of the ground-truth boxes (pixels)
  mean_face_brightness  mean grey level INSIDE the ground-truth boxes: the mean of each box,
                        then the mean over the boxes of the image (each face weighs the same)

Grey level = OpenCV BGR2GRAY: Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601 luma).
The 'category' and 'notes' columns are written by hand and are kept from the existing file.

Usage (from the repository root):
  python src/dataset_stats.py          # prints the table and rewrites data/image_info.csv
  python src/dataset_stats.py --check  # prints and compares with the existing file, writes nothing
"""
import argparse
import csv
import statistics
from collections import defaultdict

import cv2

import config as C

COLUMNS = ["file", "category", "orig_w", "orig_h", "w", "h", "mean_brightness", "gt_face_count",
           "median_face_h_px", "mean_face_brightness", "notes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Compare with data/image_info.csv, do not write")
    args = ap.parse_args()

    boxes = defaultdict(list)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            boxes[r["image_name"]].append([int(r[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")])
    with open(C.IMAGE_INFO, encoding="utf-8-sig") as f:
        old = {r["file"]: r for r in csv.DictReader(f)}

    rows = []
    for path in C.list_images(C.IMAGES_DIR):
        img = cv2.imread(str(path))
        orig = cv2.imread(str(C.RAW_ORIGINALS_DIR / path.name))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bs = boxes[path.name]
        face_means = [gray[y:y + h, x:x + w].mean() for x, y, w, h in bs]
        rows.append({
            "file": path.name,
            "category": old.get(path.name, {}).get("category", path.name.split("_")[0]),
            "orig_w": orig.shape[1] if orig is not None else "", "orig_h": orig.shape[0] if orig is not None else "",
            "w": img.shape[1], "h": img.shape[0],
            "mean_brightness": round(float(gray.mean()), 1),
            "gt_face_count": len(bs),
            "median_face_h_px": statistics.median(h for *_, h in bs) if bs else "",
            "mean_face_brightness": round(float(statistics.mean(face_means)), 1) if bs else "",
            "notes": old.get(path.name, {}).get("notes", ""),
        })

    print(f"{'file':14s} {'cat':7s} {'w x h':>10s} {'img_bright':>10s} {'faces':>5s} {'med_h':>6s} {'face_bright':>11s}")
    for r in rows:
        flag = ""
        if args.check and r["file"] in old:
            o = old[r["file"]]
            diff = [k for k in ("mean_brightness", "gt_face_count", "median_face_h_px", "mean_face_brightness")
                    if abs(float(o[k]) - float(r[k])) > 0.1]
            flag = "  OK" if not diff else f"  DIFFERENT: {diff}"
        print(f"{r['file']:14s} {r['category']:7s} {r['w']:>4d}x{r['h']:<5d} {r['mean_brightness']:>10.1f} "
              f"{r['gt_face_count']:>5d} {r['median_face_h_px']:>6} {r['mean_face_brightness']:>11}{flag}")

    for cat in C.CATEGORIES:
        rs = [r for r in rows if r["category"] == cat]
        print(f"{cat:7s}: {len(rs)} images, {sum(r['gt_face_count'] for r in rs)} faces, "
              f"median face height {min(r['median_face_h_px'] for r in rs)}-{max(r['median_face_h_px'] for r in rs)} px, "
              f"face brightness {min(r['mean_face_brightness'] for r in rs)}-{max(r['mean_face_brightness'] for r in rs)}")

    if not args.check:
        with open(C.IMAGE_INFO, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"\nWritten: {C.IMAGE_INFO.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
