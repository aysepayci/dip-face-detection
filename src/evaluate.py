"""Step 3 - Evaluate all detection runs against the ground truth.

Every JSON in results/boxes/ (written by detect.py) is one "run" (detector x condition).
Haar and YOLO are evaluated with exactly the same code.

Matching (per image, one-to-one, greedy as in PASCAL VOC):
  - Predictions are sorted by confidence, highest first (Haar: all 1.0, original order kept).
  - Each prediction is matched to the still-unmatched ground-truth box with the highest IoU.
    If that IoU >= IOU_THRESHOLD (0.50) -> TP, otherwise -> FP.
  - Ground-truth boxes left unmatched -> FN.
  - A ground-truth box can be matched at most once (no double counting).

Metrics (per category and overall):
  Precision = TP / (TP + FP), Recall = TP / (TP + FN), F1 = 2PR / (P + R)
  Counting error per image = |GT count - predicted count|, MAE = mean over images
  mean_iou_tp = mean IoU of the TP matches (localisation quality)
  mean_time_ms = mean detection time per image (definition: see detectors.py)
  Overall results are given two ways:
    micro ("all"):   all faces pooled together
    macro ("macro"): plain mean of the three category values (each category weighs the same)

Outputs:
  results/tables/detection_per_image.csv   run x image
  results/tables/detection_summary.csv     run x category (+ all, macro)
  results/tables/detection_overview.csv    detector x condition, compact table for the report
  results/figures/detection_f1_comparison.png
  results/figures/detection_<run>.png
  results/vis/eval/<run>/<image>           green = TP, red = FP, blue = FN (missed GT)

Usage (from the repository root):
  python src/evaluate.py
  python src/evaluate.py --runs results/boxes/haar_raw.json results/boxes/yolo_raw.json
  python src/evaluate.py --no-vis          # skip the TP/FP/FN images (faster)
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C


# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------
def load_gt():
    """{image: [[x1, y1, x2, y2], ...]}; annotation.csv stores x, y, w, h."""
    gt = defaultdict(list)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            x, y = float(r["bbox_x"]), float(r["bbox_y"])
            w, h = float(r["bbox_width"]), float(r["bbox_height"])
            gt[r["image_name"]].append([x, y, x + w, y + h])
    return gt


def load_categories():
    with open(C.IMAGE_INFO, encoding="utf-8-sig") as f:
        return {r["file"]: r["category"] for r in csv.DictReader(f)}


def load_run(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("_meta", {})
    preds, times = {}, {}
    for name, info in data.items():
        if name.startswith("_"):
            continue
        preds[name] = [(d["bbox_xyxy"], float(d.get("confidence", 1.0))) for d in info["detections"]]
        if "time_ms" in info:
            times[name] = float(info["time_ms"])
    return meta, preds, times


# ------------------------------------------------------------------
# Matching
# ------------------------------------------------------------------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(preds, gts, thr=C.IOU_THRESHOLD):
    """Returns per-prediction labels ('TP'/'FP'), the matched GT flags and the TP IoUs."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][1])   # stable sort
    used = [False] * len(gts)
    labels, ious = [None] * len(preds), []
    for i in order:
        best, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(preds[i][0], g)
                if v > best:
                    best, best_j = v, j
        if best_j >= 0 and best >= thr:
            used[best_j] = True
            labels[i] = "TP"
            ious.append(best)
        else:
            labels[i] = "FP"
    return labels, used, ious


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def summarize(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
    p, r, f1 = prf(tp, fp, fn)
    ious = [v for row in rows for v in row["_ious"]]
    times = [row["time_ms"] for row in rows if row["time_ms"] != ""]
    return {
        "n_images": len(rows), "n_gt": sum(r["n_gt"] for r in rows), "n_pred": sum(r["n_pred"] for r in rows),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "mae": round(float(np.mean([r["abs_count_error"] for r in rows])), 4),
        "mean_iou_tp": round(float(np.mean(ious)), 4) if ious else "",
        "mean_time_ms": round(float(np.mean(times)), 2) if times else "",
    }


def macro(summary):
    cats = [summary[c] for c in C.CATEGORIES]
    m = {k: "" for k in summary["all"]}
    m.update({"n_images": sum(c["n_images"] for c in cats), "n_gt": sum(c["n_gt"] for c in cats),
              "n_pred": sum(c["n_pred"] for c in cats)})
    for k in ("precision", "recall", "f1", "mae"):
        m[k] = round(float(np.mean([c[k] for c in cats])), 4)
    return m


def evaluate_run(path, gt, cats):
    meta, preds, times = load_run(path)
    missing = sorted(set(gt) - set(preds))
    if missing:
        print(f"  WARNING: {path.name} has no result for {len(missing)} image(s), counted as 0 detections: "
              f"{', '.join(missing)}")
    rows, labels_per_image = [], {}
    for name in sorted(set(gt) | set(preds)):
        p, g = preds.get(name, []), gt.get(name, [])
        labels, used, ious = match_image(p, g)
        labels_per_image[name] = (labels, used)
        tp = labels.count("TP")
        rows.append({
            "file": name, "category": cats.get(name, "unknown"),
            "n_gt": len(g), "n_pred": len(p), "abs_count_error": abs(len(g) - len(p)),
            "TP": tp, "FP": len(p) - tp, "FN": len(g) - tp,
            "mean_iou_tp": round(float(np.mean(ious)), 4) if ious else "",
            "time_ms": times.get(name, ""), "_ious": ious,
        })
    summary = {c: summarize([r for r in rows if r["category"] == c]) for c in C.CATEGORIES}
    summary["all"] = summarize(rows)
    summary["macro"] = macro(summary)
    return meta, preds, rows, summary, labels_per_image


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------
def draw_errors(run, condition, preds, gt, labels_per_image):
    """TP green, FP red, FN (missed ground truth) blue."""
    out_dir = C.VIS_DIR / "eval" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    src = C.condition_dir(condition) if condition in C.CONDITIONS else C.IMAGES_DIR
    for name, (labels, used) in labels_per_image.items():
        img = cv2.imread(str(src / name))
        if img is None:
            continue
        t = max(2, img.shape[1] // 400)
        for (box, _), lab in zip(preds.get(name, []), labels):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0) if lab == "TP" else (0, 0, 255), t)
        for g, ok in zip(gt.get(name, []), used):
            if not ok:
                x1, y1, x2, y2 = map(int, g)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), t)
        tp = labels.count("TP")
        txt = f"{run}  TP {tp}  FP {len(labels) - tp}  FN {used.count(False)}"
        cv2.putText(img, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(str(out_dir / name), img)


def plot_run(run, summary, out_path):
    s = summary["all"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    vals = [s["TP"], s["FP"], s["FN"]]
    ax1.bar(["TP", "FP", "FN"], vals, color=["#2ca02c", "#d62728", "#1f77b4"])
    ax1.set_title("Total TP / FP / FN")
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.5, str(v), ha="center", fontweight="bold")
    mets = [s["precision"], s["recall"], s["f1"]]
    ax2.bar(["Precision", "Recall", "F1"], mets, color=["#1f77b4", "#17becf", "#9467bd"])
    ax2.set_title("Overall metrics (micro)")
    ax2.set_ylim(0, 1.1)
    for i, v in enumerate(mets):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
    x, w = np.arange(len(C.CATEGORIES)), 0.25
    for off, key, color in ((-w, "TP", "#2ca02c"), (0, "FP", "#d62728"), (w, "FN", "#1f77b4")):
        vs = [summary[c][key] for c in C.CATEGORIES]
        ax3.bar(x + off, vs, w, label=key, color=color)
        for xi, v in zip(x, vs):
            ax3.text(xi + off, v + 0.2, str(v), ha="center", fontsize=9)
    ax3.set_title("TP / FP / FN per category")
    ax3.set_xticks(x)
    ax3.set_xticklabels(C.CATEGORIES)
    ax3.legend()
    fig.suptitle(f"{run} - IoU >= {C.IOU_THRESHOLD:.2f}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(summaries, out_path):
    """One panel per detector: F1 per category for each condition."""
    dets = [d for d in C.DETECTORS if any(r.startswith(d + "_") for r in summaries)]
    groups = C.CATEGORIES + ["all", "macro"]
    fig, axes = plt.subplots(1, len(dets), figsize=(7 * len(dets), 4.8), sharey=True, squeeze=False)
    for ax, det in zip(axes[0], dets):
        conds = [c for c in C.CONDITIONS if f"{det}_{c}" in summaries]
        x, w = np.arange(len(groups)), 0.8 / max(1, len(conds))
        for i, cond in enumerate(conds):
            vs = [summaries[f"{det}_{cond}"][g]["f1"] for g in groups]
            ax.bar(x - 0.4 + w / 2 + i * w, vs, w, label=cond)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{det.upper()} - F1 (IoU >= {C.IOU_THRESHOLD:.2f})")
        ax.legend(ncol=4, loc="upper center")
    axes[0][0].set_ylabel("F1")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_sort_key(path):
    det, _, cond = path.stem.partition("_")
    return (C.DETECTORS.index(det) if det in C.DETECTORS else 99,
            C.CONDITIONS.index(cond) if cond in C.CONDITIONS else 99, path.stem)


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Evaluate detection results against the ground truth")
    ap.add_argument("--runs", nargs="*", type=Path, help="JSON files to evaluate (default: results/boxes/*.json)")
    ap.add_argument("--no-vis", action="store_true", help="Do not write the TP/FP/FN images")
    args = ap.parse_args()

    run_paths = sorted(args.runs or C.BOXES_DIR.glob("*.json"), key=run_sort_key)
    if not run_paths:
        raise SystemExit("No JSON in results/boxes/. Run src/detect.py first.")

    gt, cats = load_gt(), load_categories()
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Ground truth: {sum(len(v) for v in gt.values())} faces in {len(gt)} images | IoU threshold {C.IOU_THRESHOLD}")
    per_image, summaries, metas = [], {}, {}
    for path in run_paths:
        run = path.stem
        meta, preds, rows, summary, labels = evaluate_run(path, gt, cats)
        summaries[run], metas[run] = summary, meta
        per_image += [{"run": run, **{k: v for k, v in r.items() if k != "_ious"}} for r in rows]
        plot_run(run, summary, C.FIGURES_DIR / f"detection_{run}.png")
        if not args.no_vis:
            draw_errors(run, meta.get("condition", run.partition("_")[2]), preds, gt, labels)

    summary_rows = [{"run": run, "category": cat, **m} for run, s in summaries.items() for cat, m in s.items()]
    with open(C.TABLES_DIR / "detection_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    with open(C.TABLES_DIR / "detection_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0]))
        w.writeheader()
        w.writerows(per_image)

    # Compact table for the report: one row per run
    overview = []
    for run, s in summaries.items():
        det, _, cond = run.partition("_")
        a = s["all"]
        overview.append({"detector": det, "condition": cond, "TP": a["TP"], "FP": a["FP"], "FN": a["FN"],
                         "precision": a["precision"], "recall": a["recall"], "f1_micro": a["f1"],
                         "f1_macro": s["macro"]["f1"], "mae": a["mae"],
                         **{f"f1_{c}": s[c]["f1"] for c in C.CATEGORIES},
                         **{f"recall_{c}": s[c]["recall"] for c in C.CATEGORIES},
                         "mean_iou_tp": a["mean_iou_tp"], "mean_time_ms": a["mean_time_ms"]})
    with open(C.TABLES_DIR / "detection_overview.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(overview[0]))
        w.writeheader()
        w.writerows(overview)
    plot_comparison(summaries, C.FIGURES_DIR / "detection_f1_comparison.png")

    print(f"\n{'run':12s} {'TP':>3s} {'FP':>3s} {'FN':>3s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'F1mac':>6s} "
          f"{'MAE':>5s} {'F1 n/l/s':>17s} {'IoU':>5s} {'ms':>7s}")
    for o in overview:
        print(f"{o['detector'] + '_' + o['condition']:12s} {o['TP']:3d} {o['FP']:3d} {o['FN']:3d} "
              f"{o['precision']:6.3f} {o['recall']:6.3f} {o['f1_micro']:6.3f} {o['f1_macro']:6.3f} {o['mae']:5.2f} "
              f"{o['f1_normal']:5.2f}/{o['f1_low']:5.2f}/{o['f1_small']:5.2f} "
              f"{o['mean_iou_tp'] if o['mean_iou_tp'] == '' else round(o['mean_iou_tp'], 2):>5} {str(o['mean_time_ms']):>7s}")
    print(f"\nTables: {C.TABLES_DIR.relative_to(C.ROOT)} | Figures: {C.FIGURES_DIR.relative_to(C.ROOT)}"
          + ("" if args.no_vis else f" | TP/FP/FN images: {(C.VIS_DIR / 'eval').relative_to(C.ROOT)}"))


if __name__ == "__main__":
    main()
