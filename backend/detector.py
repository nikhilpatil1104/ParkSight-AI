"""
detector.py
YOLO-based parking space occupancy detector.
Loads a trained model and runs inference on a single image.
Falls back to a brightness heuristic if no model is available.
"""

import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Class names that mean "this spot is empty" and must NOT count as a vehicle
EMPTY_CLASS_NAMES = {"free", "empty", "vacant", "space-empty", "empty-parking-space"}


class ParkingDetector:
    """Wraps YOLO inference and maps raw detections to parking-space states."""

    def __init__(self, model_path: str | None = None, conf_threshold: float = 0.5):
        self.conf_threshold = conf_threshold
        self.model = None

        if YOLO_AVAILABLE and model_path and Path(model_path).exists():
            self.model = YOLO(model_path)

    def detect(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        if self.model is not None:
            return self._detect_yolo(image, spaces)
        return self._detect_mock(image, spaces)

    # ------------------------------------------------------------------
    # YOLO path
    # ------------------------------------------------------------------

    def _detect_yolo(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        results = self.model(image, conf=self.conf_threshold, verbose=False)[0]
        names = self.model.names  # {class_id: class_name}

        vehicle_boxes = []
        for box in results.boxes:
            cls_name = str(names.get(int(box.cls[0]), "")).lower()
            if cls_name in EMPTY_CLASS_NAMES:
                continue  # skip "free" / "empty" detections
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            vehicle_boxes.append((x1, y1, x2, y2, float(box.conf[0])))

        return _assign_status(spaces, vehicle_boxes)

    # ------------------------------------------------------------------
    # Heuristic fallback
    # ------------------------------------------------------------------

    def _detect_mock(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        bg_brightness = float(np.median(gray))

        updated = []
        for space in spaces:
            sp = dict(space)
            x1, y1, x2, y2 = _clip_bbox(sp["bbox"], w, h)
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                sp["status"] = "vacant"
                sp["confidence"] = 0.0
                updated.append(sp)
                continue

            diff = bg_brightness - float(np.mean(roi))
            sp["status"] = "occupied" if diff > 20 else "vacant"
            sp["confidence"] = min(1.0, abs(diff) / 60.0)
            updated.append(sp)

        return updated


def _clip_bbox(bbox, w, h):
    x1, y1, x2, y2 = bbox
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _assign_status(spaces, vehicle_boxes, iou_threshold=0.3):
    updated = []
    for space in spaces:
        sp = dict(space)
        best_conf, matched = 0.0, False
        for x1, y1, x2, y2, conf in vehicle_boxes:
            if _iou(sp["bbox"], (x1, y1, x2, y2)) >= iou_threshold:
                matched = True
                best_conf = max(best_conf, conf)
        sp["status"] = "occupied" if matched else "vacant"
        sp["confidence"] = best_conf if matched else 0.90
        updated.append(sp)
    return updated
