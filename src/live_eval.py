"""Evaluation of NEW images (live demo), shared by demo.py and app.py.

Same pipeline and same matching as the experiments:
  read -> resize (long side <= 1600 px) -> 4 conditions -> Haar + YOLO
  -> if ground-truth boxes are given: one-to-one IoU >= 0.50 matching (evaluate.match_image)
     -> TP / FP / FN, precision, recall, F1
  -> counting error |GT - predicted| and MAE (GT count = number of GT boxes, or --gt)
  -> detection time (definition: see detectors.py)

Ground-truth formats accepted (labels are scaled to the resized image automatically):
  * makesense.ai CSV export, same format as data/annotation.csv:
        label_name,bbox_x,bbox_y,bbox_width,bbox_height,image_name,image_width,image_height
  * a folder (or several files) of YOLO .txt files, one per image with the same file stem:
        class x_center y_center width height     (all normalised to 0-1)
"""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import config as C
from detectors import warmup
from enhance import enhance
from evaluate import match_image, prf
from preprocess import resize_max_side

GREEN, RED, BLUE = (0, 200, 0), (0, 0, 255), (255, 0, 0)


# ------------------------------------------------------------------
# Ground truth
# ------------------------------------------------------------------
def load_labels(paths):
    """Returns {image key: function(resized_w, resized_h, orig_w, orig_h) -> [[x1, y1, x2, y2], ...]}.

    image key = file name for CSV labels, file stem for YOLO txt labels (see gt_for()).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    if len(paths) == 1 and paths[0].is_dir():
        paths = sorted(paths[0].glob("*.txt"))
    csvs = [p for p in paths if p.suffix.lower() == ".csv"]
    txts = [p for p in paths if p.suffix.lower() == ".txt" and p.name.lower() not in ("labels.txt", "classes.txt")]
    if not csvs and not txts:
        raise SystemExit(f"No label file found in: {', '.join(map(str, paths))} (expected .csv or YOLO .txt)")

    labels = {}
    for path in csvs:
        rows = defaultdict(list)
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                x, y = float(r["bbox_x"]), float(r["bbox_y"])
                w, h = float(r["bbox_width"]), float(r["bbox_height"])
                size = (float(r["image_width"]), float(r["image_height"])) if r.get("image_width") else None
                rows[r["image_name"]].append(([x, y, x + w, y + h], size))
        for name, items in rows.items():
            labels[name] = _csv_scaler(items)
    for path in txts:
        boxes = []
        for line in path.read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) >= 5:
                xc, yc, w, h = map(float, parts[1:5])
                boxes.append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
        labels[path.stem] = _yolo_scaler(boxes)   # an empty .txt = image with 0 faces
    return labels


def _csv_scaler(items):
    def boxes(rw, rh, ow, oh):
        out = []
        for (x1, y1, x2, y2), size in items:
            # Pixel labels: scale from the size the image had when it was labelled
            lw, lh = size if size else (ow, oh)
            sx, sy = rw / lw, rh / lh
            out.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
        return out
    return boxes


def _yolo_scaler(norm_boxes):
    def boxes(rw, rh, ow, oh):
        return [[x1 * rw, y1 * rh, x2 * rw, y2 * rh] for x1, y1, x2, y2 in norm_boxes]
    return boxes


def gt_for(labels, path):
    if labels is None:
        return None
    return labels.get(Path(path).name) or labels.get(Path(path).stem)


# ------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------
def draw(bgr, dets, gt_boxes=None, labels=None, used=None):
    """With ground truth: TP green, FP red, missed GT (FN) blue. Without: every box green.
    Every predicted box gets a number (1, 2, 3 ...) so a person can point at it."""
    vis = bgr.copy()
    t = max(2, vis.shape[1] // 400)
    scale = max(0.6, vis.shape[1] / 1000)
    for i, d in enumerate(dets, 1):
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        color = GREEN if labels is None or labels[i - 1] == "TP" else RED
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, t)
        org = (x1, max(int(22 * scale), y1 - 6))
        cv2.putText(vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 3)
        cv2.putText(vis, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), t)
    if gt_boxes is not None and used is not None:
        for g, ok in zip(gt_boxes, used):
            if not ok:
                x1, y1, x2, y2 = map(int, g)
                cv2.rectangle(vis, (x1, y1), (x2, y2), BLUE, t)
    return vis


# ------------------------------------------------------------------
# Running
# ------------------------------------------------------------------
def evaluate_images(paths, detectors, labels=None, gt_count=None, conditions=None, on_tile=None):
    """Run every detector under every condition on every image.

    detectors: {"haar": HaarDetector, "yolo": YoloDetector}
    labels:    output of load_labels() or None
    gt_count:  one known face count used for every image when there are no labels (demo.py --gt)
    on_tile:   optional callback(path, run, vis_bgr, row) for each result (drawing / saving)

    Returns per_image rows and {run: summary}.
    """
    conditions = conditions or C.CONDITIONS
    per_image, skipped = [], []
    warmed = set()
    for path in paths:
        original = cv2.imread(str(path))
        if original is None:
            skipped.append(Path(path).name)
            continue
        img = resize_max_side(original)
        oh, ow = original.shape[:2]
        rh, rw = img.shape[:2]
        scaler = gt_for(labels, path)
        if labels is not None and scaler is None:
            print(f"  WARNING: no label for {Path(path).name} -> counted as an image with 0 faces")
        gt_boxes = scaler(rw, rh, ow, oh) if scaler else ([] if labels is not None else None)
        n_gt = len(gt_boxes) if gt_boxes is not None else gt_count

        for name, det in detectors.items():
            if name not in warmed:          # one untimed call per detector, as in the experiments
                warmup(det, img)
                warmed.add(name)
            for cond in conditions:
                im = enhance(img, cond)
                dets, ms, _ = det.detect(im)
                row = {"image": Path(path).name, "run": f"{name}_{cond}", "detector": name, "condition": cond,
                       "n_gt": "" if n_gt is None else n_gt, "n_pred": len(dets),
                       "abs_count_error": "" if n_gt is None else abs(n_gt - len(dets)),
                       "TP": "", "FP": "", "FN": "", "time_ms": round(ms, 1)}
                match_labels = used = None
                if gt_boxes is not None:
                    preds = [(d["bbox_xyxy"], float(d["confidence"])) for d in dets]
                    match_labels, used, _ = match_image(preds, gt_boxes)
                    tp = match_labels.count("TP")
                    row.update(TP=tp, FP=len(dets) - tp, FN=len(gt_boxes) - tp)
                per_image.append(row)
                if on_tile:
                    on_tile(path, row, draw(im, dets, gt_boxes, match_labels, used))
    return per_image, summarize(per_image), skipped


def summarize(per_image):
    runs = {}
    for row in per_image:
        runs.setdefault(row["run"], []).append(row)
    out = {}
    for run, rows in runs.items():
        s = {"detector": rows[0]["detector"], "condition": rows[0]["condition"], "images": len(rows),
             "faces_found": sum(r["n_pred"] for r in rows)}
        has_boxes = all(r["TP"] != "" for r in rows)
        if has_boxes:
            tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
            p, rc, f1 = prf(tp, fp, fn)
            s.update(TP=tp, FP=fp, FN=fn, precision=round(p, 3), recall=round(rc, 3), f1=round(f1, 3))
        else:
            s.update(TP="", FP="", FN="", precision="", recall="", f1="")
        errs = [r["abs_count_error"] for r in rows if r["abs_count_error"] != ""]
        s["mae"] = round(float(np.mean(errs)), 3) if errs else ""
        s["mean_time_ms"] = round(float(np.mean([r["time_ms"] for r in rows])), 1)
        out[run] = s
    return out


SUMMARY_COLUMNS = ["detector", "condition", "images", "faces_found", "TP", "FP", "FN",
                   "precision", "recall", "f1", "mae", "mean_time_ms"]
PER_IMAGE_COLUMNS = ["image", "detector", "condition", "n_gt", "n_pred", "abs_count_error",
                     "TP", "FP", "FN", "time_ms"]


def print_summary(summary):
    print(f"\n{'run':12s} {'imgs':>4s} {'found':>5s} {'TP':>3s} {'FP':>3s} {'FN':>3s} "
          f"{'Prec':>5s} {'Rec':>5s} {'F1':>5s} {'MAE':>5s} {'ms':>7s}")
    for run, s in summary.items():
        f = lambda v, w, d=2: f"{v:{w}.{d}f}" if isinstance(v, float) else f"{str(v):>{w}s}"
        print(f"{run:12s} {s['images']:4d} {s['faces_found']:5d} {f(s['TP'], 3)} {f(s['FP'], 3)} {f(s['FN'], 3)} "
              f"{f(s['precision'], 5)} {f(s['recall'], 5)} {f(s['f1'], 5)} {f(s['mae'], 5)} {f(s['mean_time_ms'], 7, 1)}")


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
