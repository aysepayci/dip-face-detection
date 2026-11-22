"""Live demo - run the full pipeline on a NEW image (e.g. one given by the instructor).

Pipeline (exactly the same code and settings as the experiments):
  read -> resize (long side <= 1600 px) -> 4 conditions (raw, bc, he, clahe)
       -> Haar + YOLO on each -> face count + time -> 2 x 4 result grid

Without ground truth only counts and times are reported. Two ways to add ground truth:
  --gt N          the real number of faces (one image) -> counting error |GT - predicted|
  --labels FILE   ground-truth boxes (makesense CSV like data/annotation.csv, or a folder of
                  YOLO .txt files) -> full evaluation with IoU >= 0.50 matching, exactly as in
                  the experiments: TP / FP / FN, precision, recall, F1, MAE, mean time.
                  Boxes are drawn green = TP, red = FP, blue = missed face (FN).
With several images a summary table (one row per detector x condition) is printed at the end.

Usage (from the repository root):
  python src/demo.py path/to/image.jpg
  python src/demo.py path/to/image.jpg --gt 4
  python src/demo.py path/to/folder                    # every image in the folder
  python src/demo.py path/to/folder --labels labels.csv  # with ground-truth boxes
  python src/demo.py image.jpg --yolo-conf 0.5         # change a parameter for this run only
  python src/demo.py image.jpg --haar-min-neighbors 3 --haar-min-size 40 40
  python src/demo.py image.jpg --no-show               # only save, do not open a window

Outputs: results/demo/<image>_grid.jpg, results/demo/<image>_results.csv,
         results/demo/summary.csv and results/demo/per_image.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from detectors import make_detector
from live_eval import (PER_IMAGE_COLUMNS, SUMMARY_COLUMNS, evaluate_images, load_labels, print_summary,
                       summarize, write_csv)

OUT_DIR = C.RESULTS_DIR / "demo"
TILE_H = 520


def parse_args():
    ap = argparse.ArgumentParser(description="Run Haar + YOLO on a new image under all 4 conditions")
    ap.add_argument("source", type=Path, help="Image file or folder of images")
    ap.add_argument("--gt", type=int, help="Real number of faces (optional, for the counting error)")
    ap.add_argument("--labels", nargs="+", type=Path,
                    help="Ground-truth boxes: makesense CSV, or a folder / files of YOLO .txt labels")
    ap.add_argument("--detector", nargs="+", default=C.DETECTORS, choices=C.DETECTORS)
    ap.add_argument("--condition", nargs="+", default=C.CONDITIONS, choices=C.CONDITIONS)
    ap.add_argument("--no-show", action="store_true", help="Do not open a window")
    # Parameter overrides for the live demo (default: values in config.py)
    ap.add_argument("--haar-scale-factor", type=float)
    ap.add_argument("--haar-min-neighbors", type=int)
    ap.add_argument("--haar-min-size", type=int, nargs=2, metavar=("W", "H"))
    ap.add_argument("--yolo-conf", type=float)
    ap.add_argument("--yolo-imgsz", type=int)
    return ap.parse_args()


def overrides(args):
    o = {"haar": {}, "yolo": {}}
    if args.haar_scale_factor is not None: o["haar"]["scale_factor"] = args.haar_scale_factor
    if args.haar_min_neighbors is not None: o["haar"]["min_neighbors"] = args.haar_min_neighbors
    if args.haar_min_size is not None: o["haar"]["min_size"] = tuple(args.haar_min_size)
    if args.yolo_conf is not None: o["yolo"]["conf"] = args.yolo_conf
    if args.yolo_imgsz is not None: o["yolo"]["imgsz"] = args.yolo_imgsz
    return o


def tile(bgr, dets, title, lines):
    vis = bgr.copy()
    t = max(2, vis.shape[1] // 400)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), t)
    s = TILE_H / vis.shape[0]
    vis = cv2.resize(vis, (round(vis.shape[1] * s), TILE_H), interpolation=cv2.INTER_AREA)
    bar = np.full((28 + 24 * len(lines), vis.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, 46 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 180), 2)
    return np.vstack([bar, vis])


def main():
    args = parse_args()
    files = C.list_images(args.source) if args.source.is_dir() else [args.source]
    if not files:
        raise SystemExit(f"No image found: {args.source}")
    labels = load_labels(args.labels) if args.labels else None
    if labels is not None and args.gt is not None:
        print("Note: --labels given, --gt is ignored (GT count = number of label boxes).")
    ov = overrides(args)
    detectors = {name: make_detector(name, **ov[name]) for name in args.detector}
    for name, det in detectors.items():
        changed = f"  <-- CHANGED: {ov[name]}" if ov[name] else ""
        print(f"{name}: {det.params()}{changed}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt_count = None if labels is not None else args.gt

    all_rows = []
    for path in files:
        tiles = {}

        def on_tile(p, row, vis):
            n_gt = row["n_gt"]
            first = f"faces: {row['n_pred']}" + (f"  (GT {n_gt}, err {row['abs_count_error']})" if n_gt != "" else "")
            lines = [first]
            if row["TP"] != "":
                lines.append(f"TP {row['TP']}  FP {row['FP']}  FN {row['FN']}")
            lines.append(f"time: {row['time_ms']:.0f} ms")
            tiles.setdefault(row["detector"], []).append(
                tile(vis, [], f"{row['detector'].upper()} - {row['condition']}", lines))
            extra = f" | TP {row['TP']} FP {row['FP']} FN {row['FN']}" if row["TP"] != "" else ""
            err = f" | error {row['abs_count_error']}" if row["abs_count_error"] != "" else ""
            print(f"  {row['detector']:5s} {row['condition']:6s} faces {row['n_pred']:2d}{err}{extra}"
                  f" | {row['time_ms']:6.1f} ms")

        print(f"\n=== {path.name}")
        rows, _, skipped = evaluate_images([path], detectors, labels, gt_count, args.condition, on_tile)
        if skipped:
            print(f"Could not read {path}, skipped")
            continue
        all_rows += rows
        grid = np.vstack([np.hstack(t) for t in tiles.values()])
        out_img = OUT_DIR / f"{path.stem}_grid.jpg"
        cv2.imwrite(str(out_img), grid)
        write_csv(OUT_DIR / f"{path.stem}_results.csv", rows, PER_IMAGE_COLUMNS)
        print(f"  -> {out_img.relative_to(C.ROOT)}")

        if not args.no_show:
            win = f"demo - {path.name} (any key: next, q: quit)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, min(1600, grid.shape[1]), min(900, grid.shape[0]))
            cv2.imshow(win, grid)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == ord("q"):
                break

    if not all_rows:
        return
    summary = summarize(all_rows)
    n_img = len({r["image"] for r in all_rows})
    title = "with ground-truth boxes, IoU >= %.2f" % C.IOU_THRESHOLD if labels is not None else (
        "counts only" + (" + GT count" if gt_count is not None else ""))
    print(f"\nSUMMARY over {n_img} image(s) ({title})")
    print_summary(summary)
    write_csv(OUT_DIR / "summary.csv", list(summary.values()), SUMMARY_COLUMNS)
    write_csv(OUT_DIR / "per_image.csv", all_rows, PER_IMAGE_COLUMNS)
    print(f"  -> {(OUT_DIR / 'summary.csv').relative_to(C.ROOT)}, {(OUT_DIR / 'per_image.csv').relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
