"""Live demo - run the full pipeline on a NEW image (e.g. one given by the instructor).

Pipeline (exactly the same code and settings as the experiments):
  read -> resize (long side <= 1600 px) -> 4 conditions (raw, bc, he, clahe)
       -> Haar + YOLO on each -> face count + time -> 2 x 4 result grid

The new image has no ground-truth boxes, so only counts are reported. If you know the
real number of faces, pass it with --gt to also get the counting error |GT - predicted|.

Usage (from the repository root):
  python src/demo.py path/to/image.jpg
  python src/demo.py path/to/image.jpg --gt 4
  python src/demo.py path/to/folder                    # every image in the folder
  python src/demo.py image.jpg --yolo-conf 0.5         # change a parameter for this run only
  python src/demo.py image.jpg --haar-min-neighbors 3 --haar-min-size 40 40
  python src/demo.py image.jpg --no-show               # only save, do not open a window

Outputs: results/demo/<image>_grid.jpg  and  results/demo/<image>_results.csv
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import config as C
from detectors import make_detector, warmup
from enhance import enhance
from preprocess import resize_max_side

OUT_DIR = C.RESULTS_DIR / "demo"
TILE_H = 520


def parse_args():
    ap = argparse.ArgumentParser(description="Run Haar + YOLO on a new image under all 4 conditions")
    ap.add_argument("source", type=Path, help="Image file or folder of images")
    ap.add_argument("--gt", type=int, help="Real number of faces (optional, for the counting error)")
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
    ov = overrides(args)
    detectors = {name: make_detector(name, **ov[name]) for name in args.detector}
    for name, det in detectors.items():
        changed = f"  <-- CHANGED: {ov[name]}" if ov[name] else ""
        print(f"{name}: {det.params()}{changed}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in files:
        original = cv2.imread(str(path))
        if original is None:
            print(f"Could not read {path}, skipped")
            continue
        img = resize_max_side(original)
        print(f"\n=== {path.name} | original {original.shape[1]}x{original.shape[0]} -> "
              f"{img.shape[1]}x{img.shape[0]} | GT: {args.gt if args.gt is not None else 'unknown'}")
        for det in detectors.values():
            warmup(det, img)

        rows, grid = [], []
        for name, det in detectors.items():
            tiles = []
            for cond in args.condition:
                im = enhance(img, cond)
                dets, ms, _ = det.detect(im)
                err = abs(args.gt - len(dets)) if args.gt is not None else ""
                rows.append({"image": path.name, "detector": name, "condition": cond,
                             "faces": len(dets), "abs_count_error": err, "time_ms": round(ms, 1)})
                lines = [f"faces: {len(dets)}" + (f"  (GT {args.gt}, err {err})" if args.gt is not None else ""),
                         f"time: {ms:.0f} ms"]
                tiles.append(tile(im, dets, f"{name.upper()} - {cond}", lines))
                print(f"  {name:5s} {cond:6s} faces {len(dets):2d}" + (f" | error {err}" if err != "" else "")
                      + f" | {ms:6.1f} ms")
            grid.append(np.hstack(tiles))
        grid = np.vstack(grid)

        out_img = OUT_DIR / f"{path.stem}_grid.jpg"
        cv2.imwrite(str(out_img), grid)
        with open(OUT_DIR / f"{path.stem}_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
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


if __name__ == "__main__":
    main()
