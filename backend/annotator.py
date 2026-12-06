"""
annotator.py
Draws annotated overlays on the parking lot image.
Returns a BGR numpy array ready for cv2.imwrite or PIL display.
"""

import cv2
import numpy as np

# BGR colours
COLOURS = {
    "vacant":    (34,  197,  94),   # green
    "occupied":  (60,   60, 220),   # red-ish (BGR)
    "violation": (30,  115, 249),   # orange (BGR)
}

ZONE_BORDER = {
    "standard":  (180, 180, 180),
    "reserved":  (20,  200, 220),
    "fire_lane": (20,   20, 220),
    "handicap":  (220, 100,  40),
}

ALPHA = 0.35   # fill transparency


def annotate(image: np.ndarray, spaces: list[dict]) -> np.ndarray:
    """
    Draw colour-coded space overlays and labels on `image`.
    Returns a new annotated image (original is not modified).
    """
    out = image.copy()
    overlay = out.copy()

    for sp in spaces:
        x1, y1, x2, y2 = sp["bbox"]
        status = sp.get("status", "vacant")
        zone   = sp.get("zone", "standard")

        fill   = COLOURS.get(status, COLOURS["vacant"])
        border = ZONE_BORDER.get(zone, (180, 180, 180))

        # Semi-transparent fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), fill, -1)

        # Solid border (zone colour)
        cv2.rectangle(out, (x1, y1), (x2, y2), border, 2)

        # Space ID label
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        label = sp["id"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.45, 1)
        cv2.putText(
            out, label,
            (cx - tw // 2, cy + th // 2),
            font, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Violation marker
        if status == "violation":
            persistent = sp.get("persistent_violation", False)
            marker = "!!" if persistent else "!"
            cv2.putText(
                out, marker,
                (x1 + 4, y1 + 14),
                font, 0.55, (0, 0, 255), 2, cv2.LINE_AA,
            )

    # Blend overlay
    cv2.addWeighted(overlay, ALPHA, out, 1 - ALPHA, 0, out)

    # Re-draw borders on top (blend can soften them)
    for sp in spaces:
        x1, y1, x2, y2 = sp["bbox"]
        zone   = sp.get("zone", "standard")
        border = ZONE_BORDER.get(zone, (180, 180, 180))
        cv2.rectangle(out, (x1, y1), (x2, y2), border, 2)

    return out


def draw_legend(image: np.ndarray) -> np.ndarray:
    """Append a small colour legend at the bottom of the image."""
    out = image.copy()
    h, w = out.shape[:2]
    bar_h = 36
    bar = np.full((bar_h, w, 3), 30, dtype=np.uint8)

    items = [
        ("Vacant",    COLOURS["vacant"]),
        ("Occupied",  COLOURS["occupied"]),
        ("Violation", COLOURS["violation"]),
        ("Reserved",  ZONE_BORDER["reserved"]),
        ("Fire Lane", ZONE_BORDER["fire_lane"]),
        ("Handicap",  ZONE_BORDER["handicap"]),
    ]

    x = 10
    for label, colour in items:
        cv2.rectangle(bar, (x, 10), (x + 18, 26), colour, -1)
        cv2.putText(bar, label, (x + 22, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (220, 220, 220), 1, cv2.LINE_AA)
        x += len(label) * 8 + 40

    return np.vstack([out, bar])
