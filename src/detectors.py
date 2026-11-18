"""The two face detectors behind one common interface.

Both detectors take a BGR image (numpy array, already in memory) and return
    detections: list of {"bbox_xyxy": [x1, y1, x2, y2], "confidence": float}
    time_ms:    detection time for this image

What is timed (same definition for both detectors):
    from the BGR image in memory to the final boxes.
      Haar: BGR->gray conversion + detectMultiScale
      YOLO: model.predict = preprocessing (letterbox resize) + network inference + NMS
    NOT included: reading the file from disk, drawing boxes, saving files.
    WARMUP_RUNS untimed calls are made before the first measured image.
"""
import platform
import time

import cv2

import config as C


class HaarDetector:
    name = "haar"

    def __init__(self, scale_factor=C.HAAR_SCALE_FACTOR, min_neighbors=C.HAAR_MIN_NEIGHBORS,
                 min_size=C.HAAR_MIN_SIZE, xml=C.HAAR_XML):
        self.scale_factor, self.min_neighbors, self.min_size = scale_factor, min_neighbors, tuple(min_size)
        self.cascade = cv2.CascadeClassifier(str(xml))
        if self.cascade.empty():
            raise SystemExit(f"Could not load Haar model: {xml} (make sure you use OpenCV 4.x, not 5.x)")
        self.xml = xml

    def params(self):
        return {"model": self.xml.name, "scaleFactor": self.scale_factor,
                "minNeighbors": self.min_neighbors, "minSize": list(self.min_size),
                "opencv": cv2.__version__}

    def detect(self, bgr):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=self.scale_factor,
                                              minNeighbors=self.min_neighbors, minSize=self.min_size)
        ms = (time.perf_counter() - t0) * 1000
        # Haar does not produce a confidence score -> 1.0 for every detection
        dets = [{"bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)], "confidence": 1.0}
                for (x, y, w, h) in faces]
        return dets, ms, {}


class YoloDetector:
    name = "yolo"

    def __init__(self, conf=C.YOLO_CONF, imgsz=C.YOLO_IMGSZ, device=C.YOLO_DEVICE,
                 nms_iou=C.YOLO_NMS_IOU, weights=C.YOLO_WEIGHTS):
        from ultralytics import YOLO   # imported here so Haar-only runs do not need ultralytics
        if not weights.exists():
            raise SystemExit(f"YOLO weights not found: {weights}")
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device, self.nms_iou = conf, imgsz, device, nms_iou
        self.weights = weights

    def params(self):
        import ultralytics
        import torch
        return {"model": self.weights.name, "conf": self.conf, "nms_iou": self.nms_iou,
                "imgsz": self.imgsz, "device": self.device,
                "ultralytics": ultralytics.__version__, "torch": torch.__version__}

    def detect(self, bgr):
        t0 = time.perf_counter()
        res = self.model.predict(source=bgr, conf=self.conf, iou=self.nms_iou, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        dets = [{"bbox_xyxy": [round(v, 2) for v in b.xyxy[0].tolist()], "confidence": round(float(b.conf[0]), 4)}
                for b in res.boxes]
        # Ultralytics' own breakdown (ms): preprocess / inference / postprocess
        speed = {k: round(v, 2) for k, v in res.speed.items()}
        return dets, ms, speed


def make_detector(name, **overrides):
    if name == "haar":
        return HaarDetector(**overrides)
    if name == "yolo":
        return YoloDetector(**overrides)
    raise ValueError(f"Unknown detector: {name}")


def warmup(detector, bgr, runs=C.WARMUP_RUNS):
    for _ in range(runs):
        detector.detect(bgr)


def machine_info():
    return {"platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version()}
