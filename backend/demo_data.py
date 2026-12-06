"""
demo_data.py
Generates a synthetic top-down parking lot image for demo purposes.
No real camera feed or external dataset needed.
"""

from __future__ import annotations
import random
import numpy as np
import cv2

from lot_config import DEFAULT_LAYOUT, REF_W, REF_H


def generate_demo_image(
    occupied_ids: list[str] | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """
    Render a synthetic 1280×720 parking lot image.

    Parameters
    ----------
    occupied_ids : list of space IDs to mark as occupied; None → random ~50%
    seed         : random seed for reproducibility

    Returns
    -------
    BGR numpy array
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Asphalt background with subtle noise
    img = np.full((REF_H, REF_W, 3), 70, dtype=np.uint8)
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 40, 100).astype(np.uint8)

    # Parking lane markings
    for sp in DEFAULT_LAYOUT:
        x1, y1, x2, y2 = sp["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 1)

    # Zone colour tints
    zone_tints = {
        "reserved":  (0, 60, 60),
        "fire_lane": (0,  0, 60),
        "handicap":  (60, 20, 0),
    }
    for sp in DEFAULT_LAYOUT:
        tint = zone_tints.get(sp["zone"])
        if tint:
            x1, y1, x2, y2 = sp["bbox"]
            overlay = img.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)
            cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)

    # Choose which spaces get a "vehicle"
    if occupied_ids is None:
        all_ids = [sp["id"] for sp in DEFAULT_LAYOUT]
        occupied_ids = random.sample(all_ids, k=random.randint(8, 16))

    occupied_set = set(occupied_ids)

    # Draw vehicles
    for sp in DEFAULT_LAYOUT:
        if sp["id"] not in occupied_set:
            continue
        x1, y1, x2, y2 = sp["bbox"]
        # Randomised dark vehicle body
        car_colour = tuple(int(c) for c in np.random.randint(20, 80, 3).tolist())
        pad = 6
        cv2.rectangle(img, (x1+pad, y1+pad), (x2-pad, y2-pad), car_colour, -1)
        # Windshield glint
        gx1, gy1 = x1 + pad + 6, y1 + pad + 4
        gx2, gy2 = x2 - pad - 6, y1 + pad + 12
        cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (140, 140, 160), -1)

    return img


def make_timelapse(n_frames: int = 5, seed: int = 42) -> list[np.ndarray]:
    """Generate n_frames of progressively filling lot for batch demo."""
    random.seed(seed)
    all_ids = [sp["id"] for sp in DEFAULT_LAYOUT]
    frames = []
    n_occ = max(2, len(all_ids) // n_frames)
    for i in range(n_frames):
        k = min(len(all_ids), (i + 1) * n_occ)
        occupied = all_ids[:k]
        frames.append(generate_demo_image(occupied_ids=occupied, seed=seed + i))
    return frames
