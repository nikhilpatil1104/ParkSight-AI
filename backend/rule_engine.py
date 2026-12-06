"""
rule_engine.py
Applies business rules to raw detector output and returns enriched space states
plus a summary dict suitable for the Streamlit dashboard.

Rules implemented (matches proposal):
  R1 – Occupied space → mark occupied in layout grid.
  R2 – Restricted zone (fire_lane, handicap, reserved) + occupied → Violation.
  R3 – Lot occupancy > 90% → lot_full alert.
  R4 – Same space flagged across N consecutive frames → Persistent Violation.
"""

from __future__ import annotations
from collections import defaultdict
from datetime import datetime

from lot_config import RESTRICTED_ZONES

# How many consecutive frames before a violation becomes "persistent"
PERSISTENCE_THRESHOLD = 3

# ---------------------------------------------------------------------------
# In-memory frame history for persistence tracking
# ---------------------------------------------------------------------------
_frame_history: dict[str, list[str]] = defaultdict(list)   # space_id → [status, ...]


def apply_rules(
    spaces: list[dict],
    frame_id: str | None = None,
    reset_history: bool = False,
) -> tuple[list[dict], dict]:
    """
    Parameters
    ----------
    spaces        : detected spaces with 'status' already set by detector
    frame_id      : optional label for the current frame (used in violation log)
    reset_history : clear the persistence history (call this between batches)

    Returns
    -------
    (enriched_spaces, summary)
    """
    global _frame_history
    if reset_history:
        _frame_history.clear()

    ts = frame_id or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    violations = []
    total = len(spaces)
    occupied_count = 0

    enriched = []
    for sp in spaces:
        s = dict(sp)
        raw_status = s.get("status", "vacant")

        # R1
        if raw_status == "occupied":
            occupied_count += 1

        # R2 – restricted zone violation
        if raw_status == "occupied" and s["zone"] in RESTRICTED_ZONES:
            s["status"] = "violation"
            violations.append({
                "space_id":   s["id"],
                "zone":       s["zone"],
                "timestamp":  ts,
                "type":       "Unauthorized Parking",
                "persistent": False,
            })

        # R4 – persistence tracking
        _frame_history[s["id"]].append(s["status"])
        recent = _frame_history[s["id"]][-PERSISTENCE_THRESHOLD:]
        if len(recent) == PERSISTENCE_THRESHOLD and all(r == "violation" for r in recent):
            s["persistent_violation"] = True
            # Update existing violation entry
            for v in violations:
                if v["space_id"] == s["id"]:
                    v["persistent"] = True
        else:
            s.setdefault("persistent_violation", False)

        enriched.append(s)

    # R3 – lot full
    occupancy_pct = (occupied_count / total * 100) if total > 0 else 0.0
    lot_full = occupancy_pct >= 90.0

    summary = {
        "total":         total,
        "occupied":      occupied_count,
        "vacant":        total - occupied_count,
        "violations":    violations,
        "occupancy_pct": round(occupancy_pct, 1),
        "lot_full":      lot_full,
        "timestamp":     ts,
    }

    return enriched, summary
