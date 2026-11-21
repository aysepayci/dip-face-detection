"""Step 2 - Run the face detectors on the dataset.

For every (detector, condition) pair it:
  - runs the detector on all images of that condition with the fixed settings in config.py
  - saves boxes, face counts and per-image time  -> results/boxes/<detector>_<condition>.json
  - saves images with the boxes drawn             -> results/vis/<detector>/<condition>/

Usage (from the repository root):
  python src/detect.py                                  # both detectors x all 4 conditions
  python src/detect.py --detector haar --condition raw  # a single run
  python src/detect.py --detector yolo --condition he clahe
  python src/detect.py --detector haar --save-crops     # also save cropped faces
  python src/detect.py --detector haar --condition raw --show   # show each image in a window (q: quit)
"""
import argparse
import csv
import json
from collections import Counter

import cv2

import config as C
from detectors import machine_info, make_detector, warmup


def parse_args():
    ap = argparse.ArgumentParser(description="Run Haar and/or YOLO face detection on the dataset")
    ap.add_argument("--detector", nargs="+", default=C.DETECTORS, choices=C.DETECTORS)
    ap.add_argument("--condition", nargs="+", default=C.CONDITIONS, choices=C.CONDITIONS)
    ap.add_argument("--save-crops", action="store_true",
                    help="Save detected faces to results/cropped_faces/<detector>_<condition>/")
    ap.add_argument("--show", action="store_true", help="Show each result in a window (any key: next, q: quit)")
    return ap.parse_args()


def gt_counts():
    """Number of ground-truth faces per image (only used for the text on the images)."""
    with open(C.ANNOTATIONS, encoding="utf-8-sig") as f:
        return Counter(r["image_name"] for r in csv.DictReader(f))


def draw(bgr, dets, n_gt=None):
    vis = bgr.copy()
    thick = max(2, vis.shape[1] // 400)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), thick)
        if d["confidence"] < 1.0:   # YOLO: write the score
            cv2.putText(vis, f"{d['confidence']:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(vis, f"Detected faces: {len(dets)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
    if n_gt is not None:
        cv2.putText(vis, f"Ground truth: {n_gt}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
    return vis


def run(detector, condition, n_gt, args):
    files = C.list_images(C.condition_dir(condition))
    if not files:
        raise SystemExit(f"No images in {C.condition_dir(condition)} (run src/run_enhance.py first)")
    run_name = f"{detector.name}_{condition}"
    vis_dir = C.VIS_DIR / detector.name / condition
    crop_dir = C.RESULTS_DIR / "cropped_faces" / run_name
    vis_dir.mkdir(parents=True, exist_ok=True)
    C.BOXES_DIR.mkdir(parents=True, exist_ok=True)
    if args.save_crops:
        crop_dir.mkdir(parents=True, exist_ok=True)

    warmup(detector, cv2.imread(str(files[0])))   # untimed

    out = {"_meta": {"detector": detector.name, "condition": condition, "params": detector.params(),
                     "machine": machine_info(), "warmup_runs": C.WARMUP_RUNS,
                     "time_definition": "BGR image in memory -> final boxes (no disk I/O, no drawing)"}}
    print(f"\n=== {run_name} | {len(files)} images | {detector.params()}")
    for path in files:
        bgr = cv2.imread(str(path))
        dets, ms, speed = detector.detect(bgr)
        out[path.name] = {"image_path": str(path.relative_to(C.ROOT)), "num_faces": len(dets),
                          "time_ms": round(ms, 2), "detections": dets}
        if speed:
            out[path.name]["yolo_speed_ms"] = speed
        vis = draw(bgr, dets, n_gt.get(path.name))
        cv2.imwrite(str(vis_dir / path.name), vis)
        if args.save_crops:
            for k, d in enumerate(dets, 1):
                x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
                cv2.imwrite(str(crop_dir / f"{path.stem}_face_{k}.jpg"), bgr[y1:y2, x1:x2])
        print(f"  {path.name:14s} detected {len(dets):2d} | GT {n_gt.get(path.name, '?')} | {ms:7.1f} ms")
        if args.show:
            cv2.namedWindow(run_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(run_name, 900, 700)
            cv2.imshow(run_name, vis)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                raise SystemExit("Stopped with q. The JSON of this run was NOT written.")
    if args.show:
        cv2.destroyAllWindows()

    json_path = C.BOXES_DIR / f"{run_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    times = [v["time_ms"] for k, v in out.items() if not k.startswith("_")]
    print(f"  -> {json_path.relative_to(C.ROOT)} | total faces {sum(v['num_faces'] for k, v in out.items() if not k.startswith('_'))}"
          f" | mean time {sum(times) / len(times):.1f} ms/image")


def main():
    args = parse_args()
    n_gt = gt_counts()
    for name in args.detector:
        detector = make_detector(name)          # the model is loaded once per detector
        for condition in args.condition:
            run(detector, condition, n_gt, args)
    print("\nDone. Next: python src/evaluate.py")


if __name__ == "__main__":
    main()
