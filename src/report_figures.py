"""Figures used in the Word report (run after evaluate.py).

  results/figures/report_dataset_examples.png      one example per category with ground-truth boxes
  results/figures/report_dataset_distribution.png  face height and face brightness per category
  results/figures/report_small01_he_crop.png       small_01: raw vs own HE (faces become silhouettes)
  results/figures/report_case_low01_haar.png       Haar on low_01: raw vs CLAHE
  results/figures/report_case_small01.png          small_01: Haar raw / Haar HE / YOLO HE
  results/figures/report_case_haar_fp.png          Haar false positives grow with HE / CLAHE (small_02)
  results/figures/report_case_yolo_bc.png          YOLO false positives on leaves after B/C (small_05)

The case figures reuse the TP/FP/FN images from results/vis/eval/ (green TP, red FP, blue FN).

Usage (from the repository root):  python src/report_figures.py
"""
import csv
from collections import defaultdict

import cv2
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from enhance import enhance

OUT = C.FIGURES_DIR
EVAL = C.VIS_DIR / "eval"
CAT_NAMES = {"normal": "Normal", "low": "Low light", "small": "Small face"}


def load_boxes():
    boxes = defaultdict(list)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            boxes[r["image_name"]].append([int(r[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")])
    return boxes


def load_info():
    with open(C.IMAGE_INFO, encoding="utf-8-sig") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_around(img, boxes, pad_ratio=1.2, min_pad=80):
    xs = [b[0] for b in boxes]; ys = [b[1] for b in boxes]
    x2 = [b[0] + b[2] for b in boxes]; y2 = [b[1] + b[3] for b in boxes]
    pad = max(min_pad, int(pad_ratio * np.median([b[3] for b in boxes])))
    H, W = img.shape[:2]
    return img[max(0, min(ys) - pad):min(H, max(y2) + pad), max(0, min(xs) - pad):min(W, max(x2) + pad)]


def panel(images, titles, out, suptitle=None, height=4.2):
    fig, axes = plt.subplots(1, len(images), figsize=(sum(i.shape[1] / i.shape[0] for i in images) * height + 0.4,
                                                       height + 0.6))
    for ax, im, t in zip(np.atleast_1d(axes), images, titles):
        ax.imshow(rgb(im))
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def eval_img(run, name):
    img = cv2.imread(str(EVAL / run / name))
    if img is None:
        raise SystemExit(f"Missing {EVAL / run / name}: run src/evaluate.py first")
    return img


def main():
    boxes, info = load_boxes(), load_info()

    # 1) Dataset examples
    ex = ["normal_03.jpg", "low_05.jpg", "small_06.jpg"]
    ims, titles = [], []
    for n in ex:
        im = cv2.imread(str(C.IMAGES_DIR / n))
        for x, y, w, h in boxes[n]:
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 4)
        ims.append(im)
        r = info[n]
        titles.append(f"{CAT_NAMES[r['category']]} ({n})\nmedian face height {float(r['median_face_h_px']):.0f} px, "
                      f"face brightness {float(r['mean_face_brightness']):.0f}")
    panel(ims, titles, OUT / "report_dataset_examples.png")

    # 2) Distribution of face height (every face) and face brightness (every image)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, cat in enumerate(C.CATEGORIES):
        files = [f for f, r in info.items() if r["category"] == cat]
        hs = [b[3] for f in files for b in boxes[f]]
        fb = [float(info[f]["mean_face_brightness"]) for f in files]
        jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(hs))
        a1.scatter(np.full(len(hs), i) + jit, hs, s=22, alpha=0.8)
        a1.boxplot(hs, positions=[i], widths=0.45, showfliers=False)
        jit = np.random.default_rng(1).uniform(-0.12, 0.12, len(fb))
        a2.scatter(np.full(len(fb), i) + jit, fb, s=28, alpha=0.8)
        a2.boxplot(fb, positions=[i], widths=0.45, showfliers=False)
    for a in (a1, a2):
        a.set_xticks(range(3))
        a.set_xticklabels([CAT_NAMES[c] for c in C.CATEGORIES])
        a.grid(axis="y", alpha=0.3)
    a1.set_yscale("log")
    a1.set_yticks([30, 50, 100, 200, 500])
    a1.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set_ylabel("Face box height (px, log scale)")
    a1.set_title("Face size (each point = one face)")
    a2.set_ylabel("Mean face brightness (0-255)")
    a2.set_title("Face brightness (each point = one image)")
    fig.tight_layout()
    fig.savefig(OUT / "report_dataset_distribution.png", dpi=150)
    plt.close(fig)

    # 3) small_01: raw vs own HE, cropped around the faces
    n = "small_01.jpg"
    raw = cv2.imread(str(C.IMAGES_DIR / n))
    he = enhance(raw, "he")
    panel([crop_around(raw, boxes[n], 3), crop_around(he, boxes[n], 3)],
          ["Raw (face brightness 59)", "Own histogram equalisation (face brightness 10)"],
          OUT / "report_small01_he_crop.png")

    # 4) Case figures from the TP/FP/FN images
    n = "low_01.jpg"
    panel([eval_img("haar_raw", n), eval_img("haar_clahe", n)],
          ["Haar - raw\n0 of 3 faces found", "Haar - CLAHE\n3 of 3 found, 1 FP"],
          OUT / "report_case_low01_haar.png", "green = TP, red = FP, blue = missed face (FN)")

    n = "small_01.jpg"
    panel([crop_around(eval_img(r, n), boxes[n], 3) for r in ("haar_raw", "haar_he", "yolo_he")],
          ["Haar - raw: 3 TP", "Haar - HE: 0 TP, 3 FN", "YOLO - HE: 3 TP"],
          OUT / "report_case_small01.png", "green = TP, red = FP, blue = missed face (FN)")

    n = "small_02.jpg"
    panel([eval_img("haar_raw", n), eval_img("haar_clahe", n)],
          ["Haar - raw\n2 TP, 1 FP", "Haar - CLAHE\n2 TP, 4 FP"],
          OUT / "report_case_haar_fp.png", "green = TP, red = FP")

    n = "small_05.jpg"
    full = eval_img("yolo_bc", n)
    # zoom into the red (FP) boxes
    red = cv2.inRange(full, (0, 0, 200), (60, 60, 255))
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    zooms = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:2]:
        x, y, w, h = cv2.boundingRect(c)
        cx, cy, s = x + w // 2, y + h // 2, 90
        z = full[max(0, cy - s):cy + s, max(0, cx - s):cx + s]
        zooms.append(cv2.resize(z, (full.shape[0] // 2, full.shape[0] // 2), interpolation=cv2.INTER_NEAREST))
    side = np.vstack(zooms) if len(zooms) == 2 else None
    images = [full] + ([side] if side is not None else [])
    panel(images, ["YOLO - B/C\n3 TP, 2 FP", "Zoom on the\ntwo FPs (leaves)"][:len(images)],
          OUT / "report_case_yolo_bc.png", "green = TP, red = FP")

    print(f"Report figures written to {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
