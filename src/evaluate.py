"""Adım 3 – Ortak değerlendirme (Haar + YOLO, tüm koşullar).

results/boxes/ klasöründeki her JSON dosyasını bir "koşu" (run) olarak alır ve
data/annotation.csv'deki referans kutularla karşılaştırır. Haar (detect_haar.py)
ve YOLO (detect.py) aynı JSON formatını yazdığı için aynı kodla değerlendirilir.

Eşleştirme (her görsel için, PASCAL VOC usulü):
  - Tahminler güven skoruna göre büyükten küçüğe sıralanır (Haar'da hepsi 1.0).
  - Her tahmin, henüz eşleşmemiş referans kutular içinde IoU'su en yüksek olanla
    eşleşir; bu IoU >= IOU_THRESHOLD (0.50) ise TP, değilse FP.
  - Eşleşmeyen referans kutular FN.
  - Bir referans kutu en fazla bir tahminle eşleşir (çift sayım yok).

Metrikler (kategori bazında ve toplam):
  Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1,
  MAE = görsel başına |referans yüz sayısı - tahmin sayısı| ortalaması,
  mean_iou_tp = doğru tespitlerin (TP) ortalama IoU'su (konum doğruluğu),
  mean_time_ms = görsel başına ortalama tespit süresi (JSON'da varsa).

Çıktılar:
  results/tables/detection_summary.csv     koşu x kategori metrikleri
  results/tables/detection_per_image.csv   koşu x görsel ayrıntısı
  results/figures/detection_<koşu>.png     TP/FP/FN, metrikler, kategori kırılımı
  results/figures/detection_f1_comparison.png  (birden fazla koşu varsa) F1 karşılaştırması

Kullanım (repo kök klasöründen):
  python src/evaluate.py                                    # results/boxes/*.json hepsi
  python src/evaluate.py --runs results/boxes/haar_raw.json # yalnızca seçilenler
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C

CATEGORIES = ["normal", "low", "small"]


# ------------------------------------------------------------------
# Veri okuma
# ------------------------------------------------------------------
def load_gt():
    """{görsel: [[x1, y1, x2, y2], ...]} — annotation.csv x,y,w,h formatındadır."""
    gt = defaultdict(list)
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            x, y = float(r["bbox_x"]), float(r["bbox_y"])
            w, h = float(r["bbox_width"]), float(r["bbox_height"])
            gt[r["image_name"]].append([x, y, x + w, y + h])
    return gt


def load_categories():
    cats = {}
    if C.IMAGE_INFO.exists():
        with open(C.IMAGE_INFO, encoding="utf-8-sig") as f:
            cats = {r["file"]: r["category"] for r in csv.DictReader(f)}
    return cats


def category_of(name, cats):
    if name in cats:
        return cats[name]
    prefix = name.split("_")[0].lower()           # yedek: dosya adı öneki
    return prefix if prefix in CATEGORIES else "normal"


def load_run(path):
    """Haar ve YOLO JSON'u: {görsel: {"detections": [{"bbox_xyxy", "confidence"}], "time_ms"?}}"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    preds, times = {}, {}
    for name, info in data.items():
        preds[name] = [(d["bbox_xyxy"], float(d.get("confidence", 1.0))) for d in info["detections"]]
        if "time_ms" in info:
            times[name] = float(info["time_ms"])
    return preds, times


# ------------------------------------------------------------------
# Eşleştirme
# ------------------------------------------------------------------
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(preds, gts, thr=C.IOU_THRESHOLD):
    """Döner: TP, FP, FN, TP'lerin IoU listesi."""
    preds = sorted(preds, key=lambda p: -p[1])     # güvene göre (stabil sıralama)
    used = [False] * len(gts)
    tp, fp, ious = 0, 0, []
    for box, _ in preds:
        best, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(box, g)
                if v > best:
                    best, best_j = v, j
        if best_j >= 0 and best >= thr:
            used[best_j] = True
            tp += 1
            ious.append(best)
        else:
            fp += 1
    return tp, fp, len(gts) - tp, ious


# ------------------------------------------------------------------
# Metrikler
# ------------------------------------------------------------------
def summarize(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    ious = [v for r in rows for v in r["_ious"]]
    times = [r["time_ms"] for r in rows if r["time_ms"] != ""]
    return {
        "n_images": len(rows), "n_gt": sum(r["n_gt"] for r in rows), "n_pred": sum(r["n_pred"] for r in rows),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1, 4),
        "mae": round(float(np.mean([abs(r["n_gt"] - r["n_pred"]) for r in rows])), 4) if rows else 0.0,
        "mean_iou_tp": round(float(np.mean(ious)), 4) if ious else "",
        "mean_time_ms": round(float(np.mean(times)), 2) if times else "",
    }


def evaluate_run(run_path, gt, cats):
    preds, times = load_run(run_path)
    missing = sorted(set(gt) - set(preds))
    if missing:
        print(f"  UYARI: {run_path.name} içinde {len(missing)} görsel yok, tahmin=0 sayıldı "
              f"(tüm yüzleri FN): {', '.join(missing)}")
    rows = []
    for name in sorted(set(gt) | set(preds)):
        tp, fp, fn, ious = match_image(preds.get(name, []), gt.get(name, []))
        rows.append({
            "file": name, "category": category_of(name, cats),
            "n_gt": len(gt.get(name, [])), "n_pred": len(preds.get(name, [])),
            "TP": tp, "FP": fp, "FN": fn,
            "mean_iou_tp": round(float(np.mean(ious)), 4) if ious else "",
            "time_ms": times.get(name, ""), "_ious": ious,
        })
    summary = {cat: summarize([r for r in rows if r["category"] == cat]) for cat in CATEGORIES}
    summary["all"] = summarize(rows)
    return rows, summary


# ------------------------------------------------------------------
# Grafikler
# ------------------------------------------------------------------
def plot_run(run, summary, out_path):
    s = summary["all"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    vals = [s["TP"], s["FP"], s["FN"]]
    ax1.bar(["TP", "FP", "FN"], vals, color=["#2ca02c", "#d62728", "#ff7f0e"])
    ax1.set_title("Toplam tespit sayıları (TP, FP, FN)")
    for i, v in enumerate(vals):
        ax1.text(i, v + 0.5, str(v), ha="center", fontweight="bold")

    mets = [s["precision"], s["recall"], s["f1"]]
    ax2.bar(["Precision", "Recall", "F1"], mets, color=["#1f77b4", "#17becf", "#9467bd"])
    ax2.set_title("Genel metrikler")
    ax2.set_ylim(0, 1.1)
    for i, v in enumerate(mets):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")

    x, w = np.arange(len(CATEGORIES)), 0.25
    for off, key, color in ((-w, "TP", "#2ca02c"), (0, "FP", "#d62728"), (w, "FN", "#ff7f0e")):
        vs = [summary[c][key] for c in CATEGORIES]
        ax3.bar(x + off, vs, w, label=key, color=color)
        for xi, v in zip(x, vs):
            ax3.text(xi + off, v + 0.2, str(v), ha="center", fontsize=9)
    ax3.set_title("Kategori bazında TP / FP / FN")
    ax3.set_xticks(x)
    ax3.set_xticklabels([c.upper() for c in CATEGORIES])
    ax3.legend()

    fig.suptitle(f"{run} – IoU ≥ {C.IOU_THRESHOLD:.2f}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_comparison(summaries, out_path):
    runs = list(summaries)
    groups = CATEGORIES + ["all"]
    x, w = np.arange(len(groups)), 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(max(8, 2 * len(groups) + len(runs)), 5))
    for i, run in enumerate(runs):
        vs = [summaries[run][g]["f1"] for g in groups]
        ax.bar(x - 0.4 + w / 2 + i * w, vs, w, label=run)
    ax.set_xticks(x)
    ax.set_xticklabels([g.upper() for g in groups])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("F1")
    ax.set_title(f"F1 karşılaştırması (IoU ≥ {C.IOU_THRESHOLD:.2f})")
    ax.legend(loc="upper center", ncol=min(len(runs), 4))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Tespit sonuçlarını referans kutularla değerlendir")
    ap.add_argument("--runs", nargs="*", type=Path,
                    help="Değerlendirilecek JSON dosyaları (varsayılan: results/boxes/*.json)")
    args = ap.parse_args()

    run_paths = args.runs or sorted((C.RESULTS_DIR / "boxes").glob("*.json"))
    if not run_paths:
        raise SystemExit("results/boxes/ içinde JSON yok. Önce detect_haar.py ve/veya detect.py çalıştırın.")

    gt, cats = load_gt(), load_categories()
    (C.RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    print(f"Referans: {sum(len(v) for v in gt.values())} yüz, {len(gt)} görsel | IoU eşiği {C.IOU_THRESHOLD}")
    all_rows, summaries = [], {}
    for path in run_paths:
        run = path.stem
        rows, summary = evaluate_run(path, gt, cats)
        summaries[run] = summary
        all_rows += [{"run": run, **{k: v for k, v in r.items() if k != "_ious"}} for r in rows]
        plot_run(run, summary, C.RESULTS_DIR / "figures" / f"detection_{run}.png")

    # ---- Tablolar ----
    summary_rows = [{"run": run, "category": cat, **m}
                    for run, s in summaries.items() for cat, m in s.items()]
    with open(C.RESULTS_DIR / "tables" / "detection_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    with open(C.RESULTS_DIR / "tables" / "detection_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    if len(summaries) > 1:
        plot_comparison(summaries, C.RESULTS_DIR / "figures" / "detection_f1_comparison.png")

    # ---- Ekrana özet ----
    print(f"\n{'koşu':16s} {'kategori':8s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'Prec':>7s} {'Rec':>7s} "
          f"{'F1':>7s} {'MAE':>6s} {'IoU(TP)':>8s} {'ms':>8s}")
    for r in summary_rows:
        print(f"{r['run']:16s} {r['category']:8s} {r['TP']:4d} {r['FP']:4d} {r['FN']:4d} "
              f"{r['precision']:7.4f} {r['recall']:7.4f} {r['f1']:7.4f} {r['mae']:6.3f} "
              f"{str(r['mean_iou_tp']):>8s} {str(r['mean_time_ms']):>8s}")
    print(f"\nTablolar: {C.RESULTS_DIR / 'tables'} | Grafikler: {C.RESULTS_DIR / 'figures'}")


if __name__ == "__main__":
    main()
