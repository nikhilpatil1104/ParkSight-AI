"""
batch_processor.py
Processes a list of images through the full pipeline:
  detect → apply rules → annotate
Returns per-frame results and an aggregated batch summary.
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

from detector    import ParkingDetector
from lot_config  import get_layout, scale_layout
from rule_engine import apply_rules
from annotator   import annotate, draw_legend


def run_batch(
    images: list[np.ndarray],
    frame_labels: list[str] | None = None,
    model_path: str | None = None,
    conf_threshold: float = 0.5,
    custom_layout: list[dict] | None = None,
) -> dict:
    """
    Parameters
    ----------
    images        : list of BGR numpy arrays
    frame_labels  : optional list of string labels (timestamps, filenames…)
    model_path    : path to YOLO weights; None → mock detector
    conf_threshold: YOLO confidence cutoff
    custom_layout : override the default lot layout

    Returns
    -------
    {
        "frames": [
            {
                "label":       str,
                "annotated":   np.ndarray (BGR),
                "spaces":      list[dict],
                "summary":     dict,
            },
            ...
        ],
        "aggregate": {
            "avg_occupancy_pct": float,
            "peak_occupancy_pct": float,
            "total_violations": int,
            "persistent_violations": int,
            "lot_full_frames": int,
        }
    }
    """
    detector = ParkingDetector(model_path=model_path, conf_threshold=conf_threshold)
    labels = frame_labels or [f"Frame {i+1}" for i in range(len(images))]

    apply_rules([], reset_history=True)   # clear persistence counter

    frames = []
    occ_pcts = []
    total_violations = 0
    persistent_violations = 0
    lot_full_count = 0

    for img, label in zip(images, labels):
        h, w = img.shape[:2]
        spaces = scale_layout(get_layout(custom_layout), w, h)
        spaces = detector.detect(img, spaces)
        spaces, summary = apply_rules(spaces, frame_id=label)

        ann = draw_legend(annotate(img, spaces))

        occ_pcts.append(summary["occupancy_pct"])
        total_violations    += len(summary["violations"])
        persistent_violations += sum(1 for v in summary["violations"] if v["persistent"])
        if summary["lot_full"]:
            lot_full_count += 1

        frames.append({
            "label":     label,
            "annotated": ann,
            "spaces":    spaces,
            "summary":   summary,
        })

    aggregate = {
        "avg_occupancy_pct":     round(sum(occ_pcts) / len(occ_pcts), 1) if occ_pcts else 0,
        "peak_occupancy_pct":    round(max(occ_pcts), 1) if occ_pcts else 0,
        "total_violations":      total_violations,
        "persistent_violations": persistent_violations,
        "lot_full_frames":       lot_full_count,
    }

    return {"frames": frames, "aggregate": aggregate}


def process_single(
    image: np.ndarray,
    model_path: str | None = None,
    conf_threshold: float = 0.5,
    custom_layout: list[dict] | None = None,
) -> tuple[np.ndarray, list[dict], dict]:
    """
    Convenience wrapper for a single-image analysis.
    Returns (annotated_image, enriched_spaces, summary).
    """
    result = run_batch(
        [image],
        model_path=model_path,
        conf_threshold=conf_threshold,
        custom_layout=custom_layout,
    )
    f = result["frames"][0]
    return f["annotated"], f["spaces"], f["summary"]
