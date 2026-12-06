"""
detector.py
YOLO-based parking space occupancy detector.
Loads a model (YOLOv8 by default) and runs inference on a single image.
Falls back to a mock detector if ultralytics is not installed.
"""

import cv2
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
ZONE_COLOURS = {
    "standard":  (34, 197, 94),   # green
    "reserved":  (234, 179,  8),  # yellow
    "fire_lane": (239, 68,  68),  # red
    "handicap":  (59, 130, 246),  # blue
}

STATUS_COLOURS = {
    "vacant":    (34, 197, 94),
    "occupied":  (239, 68,  68),
    "violation": (249, 115, 22),
}


class ParkingDetector:
    """Wraps YOLO inference and maps raw detections to parking-space states."""

    def __init__(self, model_path: str | None = None, conf_threshold: float = 0.5):
        self.conf_threshold = conf_threshold
        self.model = None

        if YOLO_AVAILABLE and model_path and Path(model_path).exists():
            self.model = YOLO(model_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        """
        Run occupancy detection.

        Parameters
        ----------
        image  : BGR numpy array (the parking lot frame)
        spaces : list of space dicts from lot_config (each has bbox, zone, id)

        Returns
        -------
        list of space dicts with 'status' field added/updated
        """
        if self.model is not None:
            return self._detect_yolo(image, spaces)
        return self._detect_mock(image, spaces)

    # ------------------------------------------------------------------
    # YOLO path
    # ------------------------------------------------------------------

    def _detect_yolo(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        results = self.model(image, conf=self.conf_threshold, verbose=False)[0]
        vehicle_boxes = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            vehicle_boxes.append((x1, y1, x2, y2))

        return self._assign_status(spaces, vehicle_boxes)

    # ------------------------------------------------------------------
    # Mock / heuristic path (no model needed for demo)
    # ------------------------------------------------------------------

    def _detect_mock(self, image: np.ndarray, spaces: list[dict]) -> list[dict]:
        """
        Simple colour / brightness heuristic so the app works without a model.
        A space is 'occupied' if its ROI is significantly darker than the
        lot background (a parked car blocks the ground colour).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Estimate background brightness from the full frame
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

            roi_mean = float(np.mean(roi))
            # Darker-than-background → likely a vehicle
            diff = bg_brightness - roi_mean
            occupied = diff > 20
            sp["status"] = "occupied" if occupied else "vacant"
            sp["confidence"] = min(1.0, abs(diff) / 60.0)
            updated.append(sp)

        return updated


def _clip_bbox(bbox: list[int], w: int, h: int):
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
        matched = any(_iou(sp["bbox"], vb) >= iou_threshold for vb in vehicle_boxes)
        sp["status"] = "occupied" if matched else "vacant"
        sp["confidence"] = 0.85 if matched else 0.90
        updated.append(sp)
    return updated
