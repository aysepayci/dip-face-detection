# Face Detection under Challenging Imaging Conditions: Haar Cascade vs YOLO

Digital Image Processing course project (Düzce University). A classical face detector
(Haar Cascade / Viola–Jones) and a YOLO model trained for faces are compared on our own
photos under normal light, low light and small faces, on raw images and after three
enhancement methods (brightness/contrast, histogram equalisation, CLAHE).

Report: `docs/DIP_Face_Detection_Report.docx`

## Group members

| Student number | Name Surname |
| :--- | :--- |
| `221015023` | Dilara Köseoğlu |
| `221015045` | Sevdenur Sadıç |
| `221015051` | Ayşe Paycı |


## Folder structure

```
data/
  raw_originals/     original photos (unchanged)
  images/            experiment images, long side 1600 px (prepare_data.py)
  enhanced/          bc/, he/, clahe/ (run_enhance.py)
  annotation.csv     ground-truth boxes (makesense.ai export, pixels: x, y, width, height)
  image_info.csv     per-image info: category, size, brightness, face count, ... (dataset_stats.py)
models/
  haarcascade_frontalface_default.xml
  yolov11n-face.pt
src/
  config.py          ALL fixed settings (paths, enhancement and detector parameters, IoU threshold)
  preprocess.py      resize to long side 1600 px
  enhance.py         B/C, own histogram equalisation, CLAHE (on the Y channel)
  detectors.py       Haar and YOLO behind one interface (+ time measurement)
  prepare_data.py    step 0: raw_originals -> images
  dataset_stats.py   step 0: image_info.csv statistics
  run_enhance.py     step 1: enhancement + face-region measurements
  detect.py          step 2: 2 detectors x 4 conditions
  evaluate.py        step 3: IoU matching, P/R/F1, MAE, tables and figures
  report_figures.py  step 4: figures used in the report
  demo.py            live demo on new image(s), terminal
  app.py             live demo, simple web interface (Gradio, runs locally)
  live_eval.py       shared code of demo.py and app.py (labels, IoU matching, summary)
results/
  boxes/             detections per run (JSON, incl. parameters, versions, machine in "_meta")
  tables/            metric tables (CSV)
  figures/           figures
  vis/               images with boxes; vis/eval/<run>/ = TP green, FP red, FN blue
  demo/              live demo outputs (not in git)
docs/                Word report
```

## Dataset

19 images, 52 faces, 3 categories:

| Category | Images | Faces | Median face height (px) | Face brightness (0–255) |
|---|---|---|---|---|
| normal | 7 | 22 | 188–509 | 110–140 |
| low (low light) | 5 | 12 | 104–463 | 16–47 |
| small (small faces) | 7 | 18 | 33–65 | 52–146 |

- **Preprocessing:** downscaled (aspect ratio kept) so that the long side is 1600 px (`cv2.INTER_AREA`, JPEG quality 95).
- **Annotation:** makesense.ai, single class `face`. Rule: box from the start of the forehead (headscarf line) to the chin, cheek/ear to cheek/ear; a face counts if both eyes or at least half of it is visible; mirror reflections count.
- **Statistics:** grey level = OpenCV BGR2GRAY (0.299 R + 0.587 G + 0.114 B). `mean_brightness` = whole image, `mean_face_brightness` = inside the boxes, `median_face_h_px` = median box height. Reproduce with `python src/dataset_stats.py --check`.
- **Ethics:** informed consent from everyone in the photos, no children, no face recognition. The repository is private and the images must not be published.

## Pre-trained models

| Component | Name / version | Source | Licence / training data |
|---|---|---|---|
| Classical detector | `haarcascade_frontalface_default.xml` (OpenCV 4.10.0) | https://github.com/opencv/opencv/tree/4.x/data/haarcascades | OpenCV licence; Viola & Jones (2001) |
| YOLO face detector | `yolov11n-face.pt` (release 1.0.0) | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt | GPL-3.0; trained on WIDER FACE |
| Framework | `ultralytics` 8.4.215 | https://github.com/ultralytics/ultralytics | AGPL-3.0 |

The model files are included in `models/`. SHA-256:
- `haarcascade_frontalface_default.xml`: `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`
- `yolov11n-face.pt`: `9420a9d4933940d2202f511d45df1750e3c1546dd9efc7a3985caae3bbbf7ed2`

## Fixed settings (`src/config.py`)

Chosen before the experiments and never tuned on the results.

| Step | Parameter | Value |
|---|---|---|
| Preprocessing | long side | 1600 px |
| Brightness/contrast | α, β | 1.3, 40 |
| Histogram equalisation | own implementation | no parameters |
| CLAHE | clipLimit, tileGridSize | 2.0, (8, 8) |
| Haar | scaleFactor, minNeighbors, minSize | 1.1, 5, (24, 24) |
| YOLO | conf, NMS IoU, imgsz, device | 0.25, 0.7, 1280, cpu |
| Evaluation | IoU threshold | 0.50 |

**Time measurement:** time from the BGR image in memory to the final boxes (Haar: grey conversion + `detectMultiScale`; YOLO: `predict` = letterbox + inference + NMS). File reading, drawing and saving are excluded; one untimed warm-up call per run.

## Installation

```bash
python -m venv venv
# Windows (PowerShell): Set-ExecutionPolicy -Scope Process Bypass; venv\Scripts\activate
# macOS/Linux:          source venv/bin/activate
pip install -r requirements.txt
```

Do not use OpenCV 5.x: the Haar cascade classifier and its XML files were moved to the contrib modules.

## Running

All commands are run from the repository root.

| Step | Command | What it does |
|---|---|---|
| 0 | `python src/prepare_data.py --check` | checks `data/images` against `data/raw_originals` (without `--check`: recreates `data/images`) |
| 0 | `python src/dataset_stats.py --check` | recomputes the statistics of `image_info.csv` (without `--check`: rewrites it) |
| 1 | `python src/run_enhance.py` | B/C, HE, CLAHE -> `data/enhanced/`, face-region measurements -> `results/tables/` |
| 2 | `python src/detect.py` | Haar + YOLO on the 4 conditions -> `results/boxes/<detector>_<condition>.json`, `results/vis/` |
| 3 | `python src/evaluate.py` | IoU ≥ 0.50 matching, TP/FP/FN, precision, recall, F1 (micro + macro), MAE, IoU, time -> `results/tables/`, `results/figures/`, `results/vis/eval/` |
| 4 | `python src/report_figures.py` | figures of the report |

Single runs: `python src/detect.py --detector haar --condition raw he`

## Live demo (new image)

```bash
python src/demo.py path/to/image.jpg                 # 2 x 4 grid: Haar/YOLO x raw/bc/he/clahe
python src/demo.py path/to/image.jpg --gt 4          # with the real face count -> counting error
python src/demo.py path/to/folder                    # every image in a folder
python src/demo.py image.jpg --yolo-conf 0.5 --haar-min-neighbors 3 --haar-min-size 40 40
python src/demo.py path/to/folder --labels labels.csv  # with ground-truth boxes -> TP/FP/FN, P/R/F1, MAE
python src/app.py                                    # same, in the browser (http://127.0.0.1:7860)
```

The image goes through exactly the same pipeline as the dataset (resize -> enhancement -> detectors with the
settings of `config.py`). Parameter options change the value only for that run. Outputs: `results/demo/`.

Ground truth for new images (`--labels`, or the "Multiple images" tab of `app.py`): a makesense.ai CSV in the
same format as `data/annotation.csv`, or YOLO `.txt` files (one per image). Boxes are scaled to the resized
image automatically and matched with IoU >= 0.50 exactly as in `evaluate.py`; with several images a summary
table (one row per detector x condition: TP, FP, FN, precision, recall, F1, MAE, mean time) is printed and
saved to `results/demo/summary.csv`. Without labels only counts and times are reported; in the "Single image"
tab of `app.py` the numbered boxes can be checked by eye (manual verification, not IoU-based).

## Main results

| Run | TP | FP | FN | Precision | Recall | F1 | MAE | ms/image |
|---|---|---|---|---|---|---|---|---|
| Haar raw | 43 | 14 | 9 | 0.75 | 0.83 | 0.79 | 0.89 | 119 |
| Haar B/C | 42 | 12 | 10 | 0.78 | 0.81 | 0.79 | 0.84 | 115 |
| Haar HE | 44 | 26 | 8 | 0.63 | 0.85 | 0.72 | 1.47 | 158 |
| Haar CLAHE | 47 | 27 | 5 | 0.64 | 0.90 | 0.75 | 1.16 | 142 |
| YOLO raw | 52 | 2 | 0 | 0.96 | 1.00 | 0.98 | 0.11 | 101 |
| YOLO B/C | 52 | 5 | 0 | 0.91 | 1.00 | 0.95 | 0.26 | 103 |
| YOLO HE | 52 | 1 | 0 | 0.98 | 1.00 | 0.99 | 0.05 | 102 |
| YOLO CLAHE | 52 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.00 | 101 |

Research question — does a visually better image always give better detection? **No.** HE/CLAHE recover all
low-light faces for Haar (recall 0.67 -> 1.00) but almost double its false positives; B/C, the brightest result,
is YOLO's worst condition. Details: report, Section 5.

## Use of AI

In this project, the AI assistants Claude (Anthropic) and Gemini were used to support reviewing candidate photos and identifying unsuitable ones, drafting and refining image-processing and evaluation code templates, and writing the report. Capturing the photos and compiling them into the dataset, researching model and tool choices, annotating faces, implementing and verifying the image-processing algorithms, running all experiments on our own computers, and checking the results were carried out by the group members. 
