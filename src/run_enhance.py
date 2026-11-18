"""Step 1 - Image enhancement.

What it does:
  1. Applies the 3 enhancement methods to each of the 19 images and saves them
     to data/enhanced/<condition>/.
  2. Measures face-region statistics for every image and condition
     -> results/tables/enhancement_per_image.csv
     -> results/tables/enhancement_summary.csv (category x condition)
  3. Compares our own histogram equalisation with cv2.equalizeHist
     -> results/tables/he_validation.csv
  4. Draws the 4 conditions + histograms for example images
     -> results/figures/

Run (from the repository root):  python src/run_enhance.py
"""
import csv
import time
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from enhance import enhance, equalize_hist_manual

LABELS = {"raw": "Raw", "bc": "Brightness/Contrast", "he": "Histogram equalisation (own)", "clahe": "CLAHE"}


def load_boxes():
    boxes = defaultdict(list)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            boxes[r["image_name"]].append(tuple(int(r[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")))
    return boxes


def load_categories():
    with open(C.IMAGE_INFO, encoding="utf-8-sig") as f:
        return {r["file"]: r["category"] for r in csv.DictReader(f)}


def face_stats(gray, boxes):
    """Brightness, contrast (std) and clipping ratios of the pixels inside the face boxes."""
    px = np.concatenate([gray[y:y + h, x:x + w].ravel() for x, y, w, h in boxes]).astype(np.float32)
    return {
        "face_brightness": px.mean(),
        "face_contrast_std": px.std(),
        "face_saturated_pct": (px >= 250).mean() * 100,   # clipped to white
        "face_crushed_pct": (px <= 5).mean() * 100,        # crushed to black
    }


def plot_conditions(name, images_by_cond, boxes, out_path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), gridspec_kw={"height_ratios": [3, 1]})
    for i, cond in enumerate(C.CONDITIONS):
        img = images_by_cond[cond]
        vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
        for x, y, w, h in boxes:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), max(2, img.shape[1] // 300))
        axes[0, i].imshow(vis)
        axes[0, i].set_title(LABELS[cond], fontsize=11)
        axes[0, i].axis("off")
        y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        axes[1, i].bar(np.arange(256), np.bincount(y.ravel(), minlength=256), width=1.0, color="#444")
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_yticks([])
        axes[1, i].set_xlabel("Brightness (Y)")
    fig.suptitle(f"{name}: enhancement methods and brightness histograms (green: ground-truth boxes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    boxes = load_boxes()
    cats = load_categories()
    files = sorted(p.name for p in C.IMAGES_DIR.glob("*.jpg"))
    for cond in C.CONDITIONS[1:]:
        (C.ENHANCED_DIR / cond).mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    per_image, he_rows = [], []
    for fname in files:
        bgr = cv2.imread(str(C.IMAGES_DIR / fname))
        outs = {}
        for cond in C.CONDITIONS:
            t0 = time.perf_counter()
            out = enhance(bgr, cond)
            ms = (time.perf_counter() - t0) * 1000
            outs[cond] = out
            if cond != "raw":
                cv2.imwrite(str(C.ENHANCED_DIR / cond / fname), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            row = {"file": fname, "category": cats[fname], "condition": cond,
                   "image_brightness": gray.mean(), "enhance_ms": ms}
            row.update(face_stats(gray, boxes[fname]))
            per_image.append(row)

        # Compare our HE with OpenCV's equalizeHist on the same Y channel
        y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        ours, ref = equalize_hist_manual(y).astype(int), cv2.equalizeHist(y).astype(int)
        diff = np.abs(ours - ref)
        he_rows.append({"file": fname, "mean_abs_diff": diff.mean(), "max_abs_diff": int(diff.max()),
                        "identical_pixels_pct": (diff == 0).mean() * 100})

        if fname in ("low_01.jpg", "normal_01.jpg", "small_04.jpg"):
            plot_conditions(fname, outs, boxes[fname],
                            C.RESULTS_DIR / "figures" / f"enhancement_{fname.replace('.jpg', '')}.png")

    # ---- Write the tables ----
    keys = ["file", "category", "condition", "image_brightness", "face_brightness",
            "face_contrast_std", "face_saturated_pct", "face_crushed_pct", "enhance_ms"]
    with open(C.RESULTS_DIR / "tables" / "enhancement_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in per_image:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

    summary = []
    for cat in ["normal", "low", "small"]:
        for cond in C.CONDITIONS:
            rs = [r for r in per_image if r["category"] == cat and r["condition"] == cond]
            fb = [r["face_brightness"] for r in rs]
            summary.append({
                "category": cat, "condition": cond, "n_images": len(rs),
                "face_brightness_mean": round(float(np.mean(fb)), 1),
                "face_brightness_min": round(float(np.min(fb)), 1),
                "face_brightness_max": round(float(np.max(fb)), 1),
                "face_contrast_std_mean": round(float(np.mean([r["face_contrast_std"] for r in rs])), 1),
                "face_saturated_pct_mean": round(float(np.mean([r["face_saturated_pct"] for r in rs])), 2),
                "face_crushed_pct_mean": round(float(np.mean([r["face_crushed_pct"] for r in rs])), 2),
                "enhance_ms_mean": round(float(np.mean([r["enhance_ms"] for r in rs])), 2),
            })
    with open(C.RESULTS_DIR / "tables" / "enhancement_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    with open(C.RESULTS_DIR / "tables" / "he_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(he_rows[0].keys()))
        w.writeheader()
        for r in he_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- Short summary on screen ----
    print(f"{len(files)} images processed -> {C.ENHANCED_DIR}")
    print("\nCategory x condition (face brightness mean [min-max] | contrast std | clipped % | crushed %)")
    for s in summary:
        print(f"  {s['category']:6s} {s['condition']:5s}: {s['face_brightness_mean']:6.1f} "
              f"[{s['face_brightness_min']:.0f}–{s['face_brightness_max']:.0f}] | std {s['face_contrast_std_mean']:5.1f} "
              f"| clipped {s['face_saturated_pct_mean']:5.2f} | crushed {s['face_crushed_pct_mean']:5.2f}")
    worst = max(he_rows, key=lambda r: r["mean_abs_diff"])
    print(f"\nHE validation: mean abs. difference <= {worst['mean_abs_diff']:.4f} on all images "
          f"(worst: {worst['file']}, max diff {worst['max_abs_diff']}), "
          f"identical pixels min {min(r['identical_pixels_pct'] for r in he_rows):.2f}%")


if __name__ == "__main__":
    main()
