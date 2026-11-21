"""Run the whole pipeline and check that the results are reproduced.

Steps: prepare_data --check -> dataset_stats --check -> run_enhance -> detect -> evaluate -> report_figures
At the end the TP / FP / FN of every run are compared with the reference results in the report.
TP/FP/FN must be identical on every computer (the pipeline has no randomness);
run times will differ because they depend on the CPU.

Usage (from the repository root):
  python src/run_all.py
  python src/run_all.py --detector haar      # only Haar (e.g. if ultralytics is not installed)
"""
import argparse
import csv
import subprocess
import sys
import time

import config as C

# Reference results (report, Table 11): run -> (TP, FP, FN)
EXPECTED = {
    "haar_raw": (43, 14, 9), "haar_bc": (42, 12, 10), "haar_he": (44, 26, 8), "haar_clahe": (47, 27, 5),
    "yolo_raw": (52, 2, 0), "yolo_bc": (52, 5, 0), "yolo_he": (52, 1, 0), "yolo_clahe": (52, 0, 0),
}


def step(title, args):
    print(f"\n{'=' * 70}\n{title}\n$ python {' '.join(args)}\n{'=' * 70}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, *args], cwd=C.ROOT)
    if r.returncode != 0:
        raise SystemExit(f"\nFAILED: {title} (exit code {r.returncode}). Fix the error above and run again.")
    print(f"-> done in {time.perf_counter() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", nargs="+", default=C.DETECTORS, choices=C.DETECTORS)
    args = ap.parse_args()

    missing = [p for p in (C.RAW_ORIGINALS_DIR, C.IMAGES_DIR, C.ANNOTATIONS, C.IMAGE_INFO) if not p.exists()]
    if missing:
        raise SystemExit("Missing data (the photos are not in git, copy the data/ folder from the group):\n  "
                         + "\n  ".join(str(p.relative_to(C.ROOT)) for p in missing))

    step("Step 0a - check the 1600 px images against the originals", ["src/prepare_data.py", "--check"])
    step("Step 0b - reproduce the image statistics", ["src/dataset_stats.py", "--check"])
    step("Step 1 - image enhancement (B/C, own HE, CLAHE)", ["src/run_enhance.py"])
    step("Step 2 - detection (detectors x 4 conditions)", ["src/detect.py", "--detector", *args.detector])
    runs = [str(C.BOXES_DIR / f"{d}_{c}.json") for d in args.detector for c in C.CONDITIONS]
    step("Step 3 - evaluation", ["src/evaluate.py", "--runs", *runs])
    if set(args.detector) == set(C.DETECTORS):
        step("Step 4 - report figures", ["src/report_figures.py"])

    # ---- compare with the reference ----
    with open(C.TABLES_DIR / "detection_overview.csv", encoding="utf-8") as f:
        got = {f"{r['detector']}_{r['condition']}": (int(r["TP"]), int(r["FP"]), int(r["FN"]), r["mean_time_ms"])
               for r in csv.DictReader(f)}
    print(f"\n{'=' * 70}\nREPRODUCIBILITY CHECK (TP / FP / FN must match; time depends on the CPU)\n{'=' * 70}")
    ok = True
    for run, exp in EXPECTED.items():
        if run not in got:
            continue
        g = got[run]
        same = g[:3] == exp
        ok &= same
        print(f"  {run:11s} got {g[0]:2d}/{g[1]:2d}/{g[2]:2d}  expected {exp[0]:2d}/{exp[1]:2d}/{exp[2]:2d}  "
              f"{'OK' if same else 'DIFFERENT'}   ({g[3]} ms/image)")
    print("\nALL RESULTS REPRODUCED." if ok else
          "\nSOME RESULTS DIFFER: check the library versions (pip install -r requirements.txt) and the data/ folder.")


if __name__ == "__main__":
    main()
