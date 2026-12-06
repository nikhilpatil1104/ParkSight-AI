"""
lot_config.py
Defines the parking lot layout as a list of annotated space dictionaries.
Each space has:
  id       – unique string identifier (e.g. "A1")
  bbox     – [x1, y1, x2, y2] in pixels relative to a 1280×720 reference frame
  zone     – "standard" | "reserved" | "fire_lane" | "handicap"
  row      – display row label
  status   – set at runtime by the rule engine ("vacant"|"occupied"|"violation")

The reference resolution is 1280×720. Bboxes are scaled at runtime.
"""

from __future__ import annotations

# Reference image resolution used when the bboxes below were drawn
REF_W, REF_H = 1280, 720

# ---------------------------------------------------------------------------
# Default lot layout (Row A–E, 20 spaces total)
# ---------------------------------------------------------------------------

DEFAULT_LAYOUT: list[dict] = [
    # --- Row A (standard, top-left cluster) ---
    {"id": "A1", "bbox": [30,  60, 130, 160], "zone": "standard",  "row": "A"},
    {"id": "A2", "bbox": [140, 60, 240, 160], "zone": "standard",  "row": "A"},
    {"id": "A3", "bbox": [250, 60, 350, 160], "zone": "standard",  "row": "A"},
    {"id": "A4", "bbox": [360, 60, 460, 160], "zone": "standard",  "row": "A"},

    # --- Row B (reserved, mid-left) ---
    {"id": "B1", "bbox": [30,  200, 130, 300], "zone": "reserved",  "row": "B"},
    {"id": "B2", "bbox": [140, 200, 240, 300], "zone": "reserved",  "row": "B"},
    {"id": "B3", "bbox": [250, 200, 350, 300], "zone": "standard",  "row": "B"},
    {"id": "B4", "bbox": [360, 200, 460, 300], "zone": "standard",  "row": "B"},

    # --- Row C (handicap, centre) ---
    {"id": "C1", "bbox": [480, 60,  580, 160], "zone": "handicap",  "row": "C"},
    {"id": "C2", "bbox": [590, 60,  690, 160], "zone": "handicap",  "row": "C"},
    {"id": "C3", "bbox": [700, 60,  800, 160], "zone": "standard",  "row": "C"},
    {"id": "C4", "bbox": [810, 60,  910, 160], "zone": "standard",  "row": "C"},

    # --- Row D (fire lane area, centre-right) ---
    {"id": "D1", "bbox": [480, 200, 580, 300], "zone": "fire_lane", "row": "D"},
    {"id": "D2", "bbox": [590, 200, 690, 300], "zone": "standard",  "row": "D"},
    {"id": "D3", "bbox": [700, 200, 800, 300], "zone": "standard",  "row": "D"},
    {"id": "D4", "bbox": [810, 200, 910, 300], "zone": "standard",  "row": "D"},

    # --- Row E (standard, right cluster) ---
    {"id": "E1", "bbox": [930, 60,  1030, 160], "zone": "standard", "row": "E"},
    {"id": "E2", "bbox": [1040, 60, 1140, 160], "zone": "standard", "row": "E"},
    {"id": "E3", "bbox": [930, 200, 1030, 300], "zone": "standard", "row": "E"},
    {"id": "E4", "bbox": [1040, 200, 1140, 300], "zone": "standard", "row": "E"},
]


RESTRICTED_ZONES = {"reserved", "fire_lane", "handicap"}


def get_layout(custom: list[dict] | None = None) -> list[dict]:
    """Return a fresh copy of the lot layout (optionally override with custom)."""
    import copy
    base = custom if custom else DEFAULT_LAYOUT
    return copy.deepcopy(base)


def scale_layout(spaces: list[dict], img_w: int, img_h: int) -> list[dict]:
    """Scale bboxes from the reference resolution to actual image dimensions."""
    sx, sy = img_w / REF_W, img_h / REF_H
    scaled = []
    for sp in spaces:
        s = dict(sp)
        x1, y1, x2, y2 = s["bbox"]
        s["bbox"] = [int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]
        scaled.append(s)
    return scaled
