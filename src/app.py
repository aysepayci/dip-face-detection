"""Simple web interface for the live demo (Gradio).

It runs exactly the same pipeline as demo.py (shared code in live_eval.py), in the browser:
  image(s) -> resize (long side <= 1600 px) -> 4 conditions (raw, bc, he, clahe)
           -> Haar + YOLO on each -> face count, counting error, time (+ TP/FP/FN with labels)

Two tabs:
  Single image     - optional GT face count; manual verification: boxes are numbered, type how
                     many are real faces in "correct_boxes" and press "Compute metrics"
                     (TP = correct, FP = found - correct, FN = GT - correct). This is a visual
                     check by a person, NOT the IoU >= 0.50 matching used for the dataset.
  Multiple images  - several images + optional ground-truth boxes (makesense CSV like
                     data/annotation.csv, or YOLO .txt files) -> IoU >= 0.50 matching exactly as
                     in the experiments: TP/FP/FN, precision, recall, F1, MAE, mean time.

The sliders start at the fixed experiment values in config.py. Moving a slider changes the
parameter for that run only; config.py is never modified ("Reset" goes back to it).
Everything runs locally (127.0.0.1); images are not uploaded anywhere.

Usage (from the repository root):
  python src/app.py
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr

import config as C
from demo import tile
from detectors import make_detector
from evaluate import prf
from live_eval import PER_IMAGE_COLUMNS, SUMMARY_COLUMNS, evaluate_images, load_labels

# Load both models once at start-up (loading YOLO takes a few seconds)
DETECTORS = {"haar": make_detector("haar"), "yolo": make_detector("yolo")}

DEFAULTS = {
    "haar_scale": C.HAAR_SCALE_FACTOR,
    "haar_neighbors": C.HAAR_MIN_NEIGHBORS,
    "haar_min_size": C.HAAR_MIN_SIZE[0],
    "yolo_conf": C.YOLO_CONF,
    "yolo_imgsz": C.YOLO_IMGSZ,
}
LABELS = {
    "haar_scale": "Haar scaleFactor",
    "haar_neighbors": "Haar minNeighbors",
    "haar_min_size": "Haar minSize",
    "yolo_conf": "YOLO conf",
    "yolo_imgsz": "YOLO imgsz",
}
SINGLE_HEADERS = ["detector", "condition", "faces", "abs_count_error", "time_ms", "correct_boxes"]
METRIC_HEADERS = ["detector", "condition", "faces", "TP", "FP", "FN", "precision", "recall", "F1"]


def apply_params(haar_scale, haar_neighbors, haar_min_size, yolo_conf, yolo_imgsz):
    """Set the parameters for this run only (config.py is not changed). Returns a note."""
    haar, yolo = DETECTORS["haar"], DETECTORS["yolo"]
    haar.scale_factor, haar.min_neighbors = float(haar_scale), int(haar_neighbors)
    haar.min_size = (int(haar_min_size), int(haar_min_size))
    yolo.conf, yolo.imgsz = float(yolo_conf), int(yolo_imgsz)
    values = {"haar_scale": haar_scale, "haar_neighbors": haar_neighbors,
              "haar_min_size": haar_min_size, "yolo_conf": yolo_conf, "yolo_imgsz": yolo_imgsz}
    changed = [f"**{LABELS[k]}**: {DEFAULTS[k]} → {v}"
               for k, v in values.items() if float(v) != float(DEFAULTS[k])]
    if changed:
        return "⚠ Changed for this run only (config.py is unchanged): " + ", ".join(changed)
    return "Fixed experiment settings from `config.py` (nothing changed)."


def tile_lines(row):
    n_gt = row["n_gt"]
    lines = [f"faces: {row['n_pred']}" + (f"  (GT {n_gt}, err {row['abs_count_error']})" if n_gt != "" else "")]
    if row["TP"] != "":
        lines.append(f"TP {row['TP']}  FP {row['FP']}  FN {row['FN']}")
    lines.append(f"time: {row['time_ms']:.0f} ms")
    return lines


def collect_tiles(gallery):
    def on_tile(path, row, vis):
        t = tile(vis, [], f"{row['detector'].upper()} - {row['condition']}", tile_lines(row))
        cap = f"{row['image']} · {row['detector']} · {row['condition']} · {row['n_pred']} faces"
        if row["TP"] != "":
            cap += f" · TP {row['TP']} FP {row['FP']} FN {row['FN']}"
        gallery.append((cv2.cvtColor(t, cv2.COLOR_BGR2RGB), cap))
    return on_tile


def _to_int(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        f = float(s)
    except ValueError:
        raise gr.Error(f"'{s}' is not a number. Type how many boxes are real faces.")
    if f != int(f):
        raise gr.Error(f"'{s}' is not a whole number.")
    return int(f)


# ------------------------------------------------------------------
# Tab 1: single image
# ------------------------------------------------------------------
def run_single(image_path, gt, *params):
    if not image_path:
        raise gr.Error("Upload an image first.")
    note = apply_params(*params)
    gt = _to_int(gt)
    gallery = []
    rows, _, skipped = evaluate_images([image_path], DETECTORS, gt_count=gt, on_tile=collect_tiles(gallery))
    if skipped:
        raise gr.Error("Could not read this file as an image.")
    table = [[r["detector"], r["condition"], r["n_pred"], r["abs_count_error"], r["time_ms"], ""] for r in rows]
    state = {"gt": gt, "faces": [r["n_pred"] for r in rows]}
    info = f"GT: {gt if gt is not None else 'unknown'} · boxes are numbered 1, 2, 3 …"
    return gallery, table, f"{info}\n\n{note}", state, None


def compute(table, state):
    if not state:
        raise gr.Error("Press Run first.")
    gt = state["gt"]
    if gt is None:
        raise gr.Error("Enter the ground truth face count and press Run again.")
    out = []
    for row, faces in zip(table, state["faces"]):
        name, cond = row[0], row[1]
        correct = _to_int(row[5]) if len(row) > 5 else None
        if correct is None:
            continue
        if not 0 <= correct <= faces:
            raise gr.Error(f"{name} {cond}: correct boxes must be between 0 and {faces} (boxes found).")
        if correct > gt:
            raise gr.Error(f"{name} {cond}: correct boxes ({correct}) cannot be more than GT ({gt}).")
        tp, fp, fn = correct, faces - correct, gt - correct
        p, r, f1 = prf(tp, fp, fn)
        out.append([name, cond, faces, tp, fp, fn, round(p, 2), round(r, 2), round(f1, 2)])
    if not out:
        raise gr.Error("Type a number in the correct_boxes column for at least one row.")
    return out


# ------------------------------------------------------------------
# Tab 2: multiple images
# ------------------------------------------------------------------
def run_batch(image_files, label_files, *params):
    if not image_files:
        raise gr.Error("Upload at least one image.")
    note = apply_params(*params)
    labels = None
    if label_files:
        try:
            labels = load_labels([str(p) for p in label_files])
        except (SystemExit, KeyError, ValueError) as e:
            raise gr.Error(f"Could not read the label file(s): {e}. "
                           "Expected a makesense CSV (like data/annotation.csv) or YOLO .txt files.")
    paths = sorted(str(p) for p in image_files)
    gallery = []
    rows, summary, skipped = evaluate_images(paths, DETECTORS, labels, on_tile=collect_tiles(gallery))
    if not rows:
        raise gr.Error("None of the files could be read as an image.")

    names = sorted({r["image"] for r in rows})
    if labels is not None:
        missing = [n for n in names if n not in labels and n.rsplit(".", 1)[0] not in labels]
        mode = f"Ground-truth boxes given → IoU ≥ {C.IOU_THRESHOLD:.2f} one-to-one matching, as in the experiments."
        if missing:
            mode += f"\n\n⚠ No label for: {', '.join(missing)} (counted as images with 0 faces)."
    else:
        mode = ("No labels → only face counts and times. Upload a makesense CSV or YOLO .txt labels "
                "for TP / FP / FN, precision, recall, F1 and MAE.")
    if skipped:
        mode += f"\n\n⚠ Could not read: {', '.join(skipped)}"
    info = f"{len(names)} image(s) · {mode}"
    summary_table = [[s[c] for c in SUMMARY_COLUMNS] for s in summary.values()]
    per_image_table = [[r[c] for c in PER_IMAGE_COLUMNS] for r in rows]
    return gallery, summary_table, per_image_table, f"{info}\n\n{note}"


def reset():
    return tuple(DEFAULTS.values())


def example_images():
    try:
        from ultralytics.utils import ASSETS
        return [[str(ASSETS / "bus.jpg")], [str(ASSETS / "zidane.jpg")]]
    except Exception:
        return []


with gr.Blocks(title="DIP Face Detection Demo", analytics_enabled=False) as app:
    gr.Markdown("### Digital Image Processing · Project\n"
                "## Face detection under challenging conditions: Haar Cascade vs YOLO")
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            gr.Markdown("**Haar Cascade**")
            haar_scale = gr.Slider(1.01, 1.50, value=DEFAULTS["haar_scale"], step=0.01, label="scaleFactor")
            haar_neighbors = gr.Slider(1, 15, value=DEFAULTS["haar_neighbors"], step=1, label="minNeighbors")
            haar_min_size = gr.Slider(10, 100, value=DEFAULTS["haar_min_size"], step=1, label="minSize (px)")
            gr.Markdown("**YOLOv11n-face**")
            yolo_conf = gr.Slider(0.05, 0.95, value=DEFAULTS["yolo_conf"], step=0.05, label="conf")
            yolo_imgsz = gr.Dropdown([640, 960, 1280, 1600], value=DEFAULTS["yolo_imgsz"], label="imgsz")
            reset_btn = gr.Button("Reset to config.py")
            gr.Markdown("Green = TP, red = FP, blue = missed face (FN; only with labels).")

        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("Single image"):
                    with gr.Row():
                        image = gr.Image(label="Image", type="filepath", sources=["upload", "clipboard"], height=260)
                        with gr.Column():
                            gt = gr.Number(label="Ground truth faces (optional)", precision=0, value=None)
                            run_btn = gr.Button("Run", variant="primary")
                            examples = example_images()
                            if examples:
                                gr.Examples(examples, inputs=[image], label="Test images (Ultralytics assets)")
                    note = gr.Markdown("Upload an image and press **Run**.")
                    gallery = gr.Gallery(label="Rows: Haar, YOLO · Columns: raw, B/C, HE, CLAHE",
                                         columns=4, object_fit="contain", height="auto")
                    table = gr.Dataframe(headers=SINGLE_HEADERS, label="Results (type in correct_boxes to verify)",
                                         interactive=True, type="array")
                    gr.Markdown("**Manual verification:** count how many numbered boxes are real faces, type it "
                                "in `correct_boxes`, then press *Compute metrics*. This is a visual check, "
                                "not the IoU ≥ 0.50 matching used for the dataset.")
                    compute_btn = gr.Button("Compute metrics")
                    metrics = gr.Dataframe(headers=METRIC_HEADERS, label="Verified metrics", interactive=False)
                    state = gr.State(None)

                with gr.Tab("Multiple images"):
                    with gr.Row():
                        image_files = gr.File(label="Images", file_count="multiple", file_types=["image"])
                        label_files = gr.File(label="Ground-truth labels (optional): makesense CSV or YOLO .txt",
                                              file_count="multiple", file_types=[".csv", ".txt"])
                    batch_btn = gr.Button("Run on all images", variant="primary")
                    batch_note = gr.Markdown("Upload images (and labels, if you have them), then press **Run**.")
                    summary_df = gr.Dataframe(headers=SUMMARY_COLUMNS, label="Summary (one row per detector × condition)",
                                              interactive=False)
                    batch_gallery = gr.Gallery(label="Results per image", columns=4, object_fit="contain",
                                               height="auto")
                    per_image_df = gr.Dataframe(headers=PER_IMAGE_COLUMNS, label="Per image", interactive=False)

    params = [haar_scale, haar_neighbors, haar_min_size, yolo_conf, yolo_imgsz]
    run_btn.click(run_single, inputs=[image, gt, *params], outputs=[gallery, table, note, state, metrics],
                  concurrency_limit=1)
    compute_btn.click(compute, inputs=[table, state], outputs=metrics)
    batch_btn.click(run_batch, inputs=[image_files, label_files, *params],
                    outputs=[batch_gallery, summary_df, per_image_df, batch_note], concurrency_limit=1)
    reset_btn.click(reset, outputs=params)


if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", inbrowser=True)
